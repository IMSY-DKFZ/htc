# SPDX-FileCopyrightText: 2022 Division of Intelligent Medical Systems, DKFZ
# SPDX-License-Identifier: MIT

import hashlib
from pathlib import Path

import numpy as np
import torch

from htc.models.common.torch_helpers import tensor_mapping
from htc.utils.general import automatic_numpy_conversion, safe_copy, sha256_file


def test_sha256_file(tmp_path: Path) -> None:
    content = "test string"
    hash_str = hashlib.sha256(content.encode()).hexdigest()

    tmp_file = tmp_path / "file.txt"
    tmp_file.write_text(content)

    assert sha256_file(tmp_file) == hash_str == "d5579c46dfcc7f18207013e65b44e4cb4e2c2298f4ac457ba8f82743f31e930b"


def test_save_copy(tmp_path: Path) -> None:
    content = "test string 1"
    hash_str1 = hashlib.sha256(content.encode()).hexdigest()
    tmp_file1 = tmp_path / "file1.txt"
    tmp_file1.write_text(content)

    content = "test string 2"
    hash_str2 = hashlib.sha256(content.encode()).hexdigest()
    tmp_dir2 = tmp_path / "subfolder" / "subsubfolder"
    tmp_dir2.mkdir(parents=True)
    tmp_file2 = tmp_dir2 / "file2.txt"
    tmp_file2.write_text(content)

    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir(parents=True)

    # test save copy for single file
    tmp_dir3 = tmp_path / "subfolder2"
    tmp_dir3.mkdir(parents=True)
    tmp_file3 = tmp_dir3 / "file3.txt"
    safe_copy(tmp_file1, tmp_file3)
    assert sha256_file(tmp_file1) == sha256_file(tmp_file3)

    # test save copy for entire folder
    new_dir = tmp_path / "new_dir"
    safe_copy(tmp_path, new_dir)
    assert sha256_file(tmp_file1) == sha256_file(new_dir / "file1.txt") == hash_str1
    assert sha256_file(tmp_file2) == sha256_file(new_dir / "subfolder" / "subsubfolder" / "file2.txt") == hash_str2
    assert sha256_file(tmp_file3) == sha256_file(new_dir / "subfolder2" / "file3.txt")
    empty_dir_copied = new_dir / "empty_dir"
    assert empty_dir_copied.exists()


def test_automatic_numpy_conversion() -> None:
    arr_np = np.array([1, 2, 3])
    mapping = {1: 10}
    arr_mapped_np = tensor_mapping(arr_np, mapping)

    assert type(arr_mapped_np) == np.ndarray
    assert np.all(arr_mapped_np == np.array([10, 2, 3]))

    arr_torch = torch.from_numpy(arr_np)
    arr_mapped_torch = tensor_mapping(arr_torch, mapping=mapping)
    arr_mapped_torch2 = tensor_mapping(tensor=arr_torch, mapping=mapping)
    assert torch.all(arr_mapped_torch == arr_mapped_torch2)

    assert type(arr_mapped_torch) == torch.Tensor
    assert torch.all(arr_mapped_torch == torch.Tensor([10, 2, 3]))


def test_automatic_numpy_conversion_nested() -> None:
    @automatic_numpy_conversion
    def nested(x: torch.Tensor) -> tuple:
        return x + 1, [x * 2, {"sum": x.sum(), "meta": {"n": len(x), "name": "x"}}]

    res_np = nested(np.array([1, 2]))
    assert type(res_np[0]) == np.ndarray and np.all(res_np[0] == np.array([2, 3]))
    assert type(res_np[1][0]) == np.ndarray and np.all(res_np[1][0] == np.array([2, 4]))
    assert type(res_np[1][1]["sum"]) == np.ndarray and res_np[1][1]["sum"] == 3
    assert res_np[1][1]["meta"] == {"n": 2, "name": "x"}

    res_torch = nested(torch.tensor([1, 2]))
    assert type(res_torch[0]) == torch.Tensor
    assert type(res_torch[1][1]["sum"]) == torch.Tensor

    # Non-tensor return values are passed through
    @automatic_numpy_conversion
    def to_int(x: torch.Tensor) -> int:
        return int(x.sum())

    assert to_int(np.array([1, 2])) == 3
