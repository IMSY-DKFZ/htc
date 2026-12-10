# SPDX-FileCopyrightText: 2022 Division of Intelligent Medical Systems, DKFZ
# SPDX-License-Identifier: MIT

"""
Script originated from https://git.dkfz.de/imsy/common/challenger-pydocker
"""

import io
import multiprocessing
import os
import re
import tarfile
import time
from pathlib import Path
from typing import Self

from htc.utils.import_extra import requires_extra

try:
    import docker
    from docker.errors import DockerException, ImageNotFound

    _missing_library = ""
except ImportError:
    _missing_library = "docker"
import pandas as pd
import psutil
from docker.errors import DockerException, ImageNotFound

from htc.settings import settings

"""
Script to run the docker container
"""
_DOCKERFILE = """
FROM r-base

RUN apt update && apt install -y curl libcurl4-openssl-dev pandoc r-cran-devtools

# Install challengeR
RUN Rscript -e 'if (!requireNamespace("devtools", quietly = TRUE)) install.packages("devtools")' \\
 && Rscript -e 'if (!requireNamespace("BiocManager", quietly = TRUE)) install.packages("BiocManager")' \\
 && Rscript -e 'BiocManager::install("Rgraphviz", dependencies = TRUE)' \\
 && Rscript -e 'devtools::install_github("wiesenfa/challengeR", dependencies = TRUE)'

RUN mkdir /data
WORKDIR /data

# Keep the container running in the background per default
CMD tail -f /dev/null
"""


class ChallengeR:
    CONTAINER_PREFIX = "challenger-python"

    @requires_extra(_missing_library)
    def __init__(self, image_name: str = "milania/challenger-python:0.1"):
        """
        This class is a wrapper around the challengeR toolkit (https://github.com/wiesenfa/challengeR).

        You can provide the data via pandas dataframes and specify all the options in Python. In the background, a Docker container is running which executes the original R code. This also means that Docker must be installed and available on your system (cf. https://docs.docker.com/get-docker/).

        This class should always be used in a context manager to ensure proper cleanup of the Docker container:
        ```python
        df = pd.DataFrame({
            "algorithm": ["a1", "a1", "a2", "a2"],
            "case_id": ["c1", "c2", "c1", "c2"],
            "metric_value": [0.1, 0.2, 0.3, 0.4],
        })
        with ChallengeR() as c:
            c.add_data_matrix(df)
            c.create_challenge(algorithm="algorithm", case="case_id", value="metric_value", smallBetter=True)
            c.generate_report(target_file=Path("challengeR_validation_ranking.html"), title="Validation Data")
        ```

        Args:
            image_name: Name of the Docker image to use. challengeR must be installed in the image (like it is the case for the default image). If the image cannot be found locally, it will be pulled and if this is not possible, it will be built locally.
        """
        self.image_name = image_name
        self.container = None
        # We append the pid to the container name so that multiple processes can use this class at the same time
        self.container_name = f"challenger-python-{os.getpid()}"
        self.client = docker.from_env()

        self._ensure_image()
        self._remove_orphaned_containers()

    def __enter__(self) -> Self:
        self.container = self.client.containers.run(image=self.image_name, name=self.container_name, detach=True)
        return self

    def __exit__(self, *args, **kwargs) -> None:
        self.container.stop(timeout=0)
        self.container.remove()
        self.container = None

    def run_r(self, command: str, check_error: bool = False) -> str:
        """
        Run arbitrary R code inside the container in the current session. New or modified state (e.g. new variable) is available for future commands.

        ```python
        with ChallengeR() as c:
            c.run_r("number <- 1")
            assert c.run_r("number") == "1"
        ```

        Args:
            command: The R command to execute.
            check_error: If True, asserts that the command returned with a zero exit code.

        Returns: The result of the command as string.
        """
        # We need to explicitly load challengeR as default package as for some reason executing 'library(challengeR)' does not persist across R sessions
        # However, this means that some default packages may be missing and we need to manually add them here: https://stackoverflow.com/questions/29626672/rscript-and-packages-how-and-when-to-determine-what-packages-are-loaded
        command = command.replace('"', '\\"')  # " needs to be escaped since we pass the command via bash
        settings.log.debug(f"challengeR command: {command}")

        # A separate tty is tremendously important as otherwise there might be conflicts between multiple processes (maybe the stdout is shared between them?). When allocating a tty per process, no conflicts happen
        res = self.container.exec_run(
            f'Rscript --save --restore --default-packages=stats,utils,methods,graphics,challengeR -e "{command}"',
            tty=True,
        )
        if check_error:
            assert res.exit_code == 0, res.output.decode("utf-8")

        # We strip the output (everything until the DOI) as it contains a lot of additional stuff which we are not interested in
        output = re.sub(r"^.*s41598-021-82017-6\s*", "", res.output.decode("utf-8"), flags=re.DOTALL)
        output = re.sub(r"\s*$", "", output)  # Remove whitespace at the end
        output = re.sub(r"^\[\d+\]\s+", "", output)  # Remove numbers
        settings.log.debug(f"challengeR output: {output}")

        return output

    def r_variable_exists(self, variable: str) -> bool:
        """
        Checks whether a variable exists in the R session.

        Args:
            variable: Name of the R variable.

        Returns: True if the variable exists, False otherwise.
        """
        output = self.run_r(f"exists('{variable}')", check_error=True)

        if output == "TRUE":
            return True
        elif output == "FALSE":
            return False
        else:
            raise ValueError(
                "The R exists() command should only return TRUE or FALSE, but it returned"
                f" {output} (container_name={self.container_name})"
            )

    def add_data_matrix(self, df: pd.DataFrame) -> None:
        """
        Add a pandas dataframe to the R session (see __init__ for an example). In R, the table gets assigned to the variable `data_matrix`.

        Args:
            df: Pandas dataframe to add.
        """
        self._put_file("data_matrix.csv", df.to_csv(index=False).encode("utf-8"))
        self.run_r("data_matrix <- read.csv('/data/data_matrix.csv')", check_error=True)

    def create_challenge(
        self,
        algorithm: str,
        case: str,
        value: str,
        task: str = None,
        smallBetter: bool = False,
        rank_method: str = "aggregateThenRank",
        rank_agg_fct: str = "mean",
        rank_missing_data: str = "0",
        rank_ties_method: str = "min",
        rank_adjust_method: str = "none",
        rank_alpha: float = 0.05,
        parallel: bool = False,
    ) -> None:
        """
        Runs the challengeR computation in R. This creates the R variables `challenge`, `ranking`, `rankingBootstrapped` and `meanRanks` (only if `task` is set).

        See __init__ for an example and please refer to the documentation of the challengeR toolkit for a documentation of the different options.
        """
        assert rank_method in [
            "aggregateThenRank",
            "rankThenAggregate",
            "testThenRank",
        ], "An unknown ranking method was selected."
        assert 0 <= rank_alpha <= 1, "Invalid value for rank_alpha."

        df = self.get_df("data_matrix")
        for c in [algorithm, case, value, task]:
            if c is not None:
                assert c in df.columns, (
                    f"Could not find the column {c} in the data matrix (available columns = {df.columns})"
                )

        # Remove results from a previous challenge in the same session (e.g. a consensus ranking which is not created again if no task is used)
        self.run_r("rm(list=intersect(ls(), c('challenge', 'ranking', 'meanRanks', 'rankingBootstrapped')))")

        # Create the challenge
        task_argument = f"by='{task}'," if task is not None else ""
        self.run_r(
            f"challenge <- as.challenge(data_matrix, {task_argument} algorithm='{algorithm}', case='{case}',"
            f" value='{value}', smallBetter={'TRUE' if smallBetter else 'FALSE'})",
            check_error=True,
        )

        # Create the ranking
        if rank_method == "aggregateThenRank":
            rank_call_str = (
                f"{rank_method}(FUN={rank_agg_fct}, na.treat={rank_missing_data}, ties.method='{rank_ties_method}')"
            )
        elif rank_method == "rankThenAggregate":
            rank_call_str = f"{rank_method}(FUN={rank_agg_fct}, ties.method='{rank_ties_method}')"
        elif rank_method == "testThenRank":
            rank_call_str = (
                f"{rank_method}(alpha={rank_alpha}, p.adjust.method='{rank_adjust_method}',"
                f" na.treat={rank_missing_data}, ties.method='{rank_ties_method}')"
            )
        self.run_r(f"ranking <- challenge%>%{rank_call_str}", check_error=True)

        # Optionally, create a consensus ranking across tasks
        if task is not None:
            self.run_r("meanRanks <- ranking%>%consensus(method='euclidean')", check_error=True)

        # Bootstrap the ranking
        if parallel:
            self.run_r(
                f"""
                library(doParallel)
                registerDoParallel(cores={multiprocessing.cpu_count()})
                set.seed(1)
                rankingBootstrapped <- ranking%>%bootstrap(nboot=1000, parallel=TRUE, progress="none")
                stopImplicitCluster()
                """,
                check_error=True,
            )
        else:
            self.run_r("set.seed(1); rankingBootstrapped <- ranking%>%bootstrap(nboot=1000)", check_error=True)

    def generate_report(self, target_file: str | Path, title: str) -> None:
        """
        Generates the report of the challenge. Only the HTML format is supported.

        Args:
            target_file: Path to the location to store the report (the file must have the .html extension).
            title: Title of the report.
        """
        target_file = Path(target_file)
        assert target_file.suffix == ".html", "Only html reports are supported"
        assert self.r_variable_exists("rankingBootstrapped"), (
            "Could not find a bootstrap ranking. Maybe you forgot to call create_challenge?"
        )

        consensus_argument = "consensus=meanRanks, " if self.r_variable_exists("meanRanks") else ""
        self.run_r(
            f"rankingBootstrapped%>%report({consensus_argument}title='{title}', file='/data/report.html',"
            " format='HTML', clean=TRUE)",
            check_error=True,
        )

        target_file.write_bytes(self._get_file("/data/report.html"))

    def get_df(self, variable: str) -> pd.DataFrame:
        """
        Copy an R table back to Python.

        ```python
        df = pd.DataFrame({"a": [1, 2, 3], "b": [10, 20, 30]})
        with ChallengeR() as c:
            c.add_data_matrix(df)
            df_back = c.get_df("data_matrix")
        #    rowname  a   b
        # 0        1  1  10
        # 1        2  2  20
        # 2        3  3  30
        ```

        Args:
            variable: Name of the table in R.

        Returns: The R table as pandas dataframe (the R row names are stored in the column `rowname`).
        """
        # utils::write.csv2 also writes row names (https://github.com/fstpackage/fst/issues/159)
        self.run_r(f"utils::write.csv2({variable}, '/data/df.csv')", check_error=True)
        data = self._get_file("/data/df.csv")

        return pd.read_csv(io.BytesIO(data), sep=";").rename(columns={"Unnamed: 0": "rowname"})

    def save_figure(self, fig_command: str, target_file: str | Path) -> None:
        """
        Create a figure in R and copy it back to the local file system.

        Args:
            fig_command: The command to create the figure in R.
            target_file: Path on the local file system to store the figure (PDF format).
        """
        self.run_r(fig_command, check_error=True)
        Path(target_file).write_bytes(self._get_file("/data/Rplots.pdf"))

    def _put_file(self, name: str, data: bytes) -> None:
        # The Docker API expects a tar archive when copying files into the container
        tar_stream = io.BytesIO()
        with tarfile.TarFile(fileobj=tar_stream, mode="w") as tar:
            tarinfo = tarfile.TarInfo(name=name)
            tarinfo.size = len(data)
            tarinfo.mtime = time.time()
            tar.addfile(tarinfo, io.BytesIO(data))
        tar_stream.seek(0)

        assert self.container.put_archive("/data", tar_stream), f"Could not add the file {name} to the Docker container"

    def _get_file(self, path: str) -> bytes:
        # The Docker API returns a tar archive when copying files from the container
        stream, stat = self.container.get_archive(path)
        tar_stream = io.BytesIO()
        for chunk in stream:
            tar_stream.write(chunk)
        tar_stream.seek(0)

        with tarfile.open(fileobj=tar_stream, mode="r") as tar:
            return tar.extractfile(stat["name"]).read()

    def _ensure_image(self) -> None:
        if len(self.client.images.list(self.image_name)) > 0:
            return

        try:
            settings.log.info(
                f"Could not find the image {self.image_name} locally. Trying to pull it from an online repository..."
            )
            for chunk in self.client.api.pull(self.image_name, stream=True, decode=True):
                settings.log.debug(chunk.get("status", repr(chunk)))
        except ImageNotFound:
            settings.log.info(
                f"Could not find the image {self.image_name} online. Building a new image with this name instead (may"
                " take a while)..."
            )

            # Use the proxy also during build (if available)
            buildargs = {key: os.environ[key] for key in ["http_proxy", "https_proxy"] if key in os.environ}

            for chunk in self.client.api.build(
                fileobj=io.BytesIO(_DOCKERFILE.encode("utf-8")),
                tag=self.image_name,
                decode=True,
                network_mode="host",
                buildargs=buildargs if len(buildargs) > 0 else None,
            ):
                settings.log.debug(chunk.get("stream", chunk.get("status", repr(chunk))).rstrip())

    def _remove_orphaned_containers(self) -> None:
        existing_containers = self.client.containers.list(
            all=True, ignore_removed=True, filters={"name": "challenger-python"}
        )
        assert not any(c.name == self.container_name for c in existing_containers), (
            f"A container with the name {self.container_name} already exists"
        )

        for container in existing_containers:
            match = re.search(r"challenger-python-(\d+)", container.name)
            if match is None:
                continue

            pid = int(match.group(1))
            if not psutil.pid_exists(pid):
                try:
                    settings.log.info(
                        f"Stopping existing container {container.name} (the pid {pid} does not exist anymore)..."
                    )
                    container.stop(timeout=0)
                    container.remove()
                except DockerException as e:
                    settings.log.error(
                        f"Could not stop and remove the orphaned container {container.name} (you may need to remove it"
                        f" manually):\n{e}"
                    )
