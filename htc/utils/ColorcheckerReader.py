# SPDX-FileCopyrightText: 2022 Division of Intelligent Medical Systems, DKFZ
# SPDX-License-Identifier: MIT

from types import MappingProxyType

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from htc.tivita.DataPath import DataPath
from htc.utils.general import automatic_numpy_conversion
from htc.utils.import_extra import requires_extra
from htc.utils.LabelMapping import LabelMapping

try:
    from deskew import determine_skew
    from skimage.color import rgb2gray
    from skimage.transform import rotate

    _missing_library = ""
except ImportError:
    _missing_library = "deskew and skimage"


_DELTA_MAX = 2
"""
Maximal deviation (in pixels) from the given square distances which is considered during the automatic chip search
"""


def _colorchecker_search_space(
    img_height: int,
    img_width: int,
    cc_board: str,
    square_size_expanded: int,
    square_dist_vertical: int,
    square_dist_horizontal: int,
) -> tuple[list[tuple[int, int, int]], int, int]:
    """
    Computes the search space for the automatic colorchecker detection.

    Returns: Tuple with a list of board parts which are searched independently (each part as (offset_left_min, offset_left_max, offset_top_max), inclusive bounds) and the number of chip rows and columns per part.
    """
    if cc_board == "cc_passport":
        # The passport colorchecker contains one part on the left and one part on the right image side which are optimized separately
        offset_top_max = img_height - 6 * square_size_expanded - 5 * (square_dist_vertical + _DELTA_MAX)
        parts = [
            (start, stop - 4 * square_size_expanded - 3 * (square_dist_horizontal + _DELTA_MAX), offset_top_max)
            for start, stop in [(0, img_width // 2), (img_width // 2, img_width)]
        ]
        n_rows, n_cols = 6, 4
    else:
        # The offsets iterate over the complete image dimensions minus the colorchecker mask region
        parts = [
            (
                0,
                img_width - 6 * square_size_expanded - 5 * (square_dist_horizontal + _DELTA_MAX),
                img_height - 4 * square_size_expanded - 3 * (square_dist_vertical + _DELTA_MAX),
            )
        ]
        n_rows, n_cols = 4, 6

    for offset_left_min, offset_left_max, offset_top_max in parts:
        assert offset_left_min < offset_left_max and 0 < offset_top_max, (
            "The image is too small for the given colorchecker parameters"
        )

    return parts, n_rows, n_cols


@automatic_numpy_conversion
def colorchecker_automask(
    rot_image: torch.Tensor,
    cc_board: str,
    square_size: int,
    safety_margin: int,
    square_dist_vertical: int,
    square_dist_horizontal: int,
) -> dict[str, dict[str, int]]:
    """
    Automatically detect colorchecker chips. See the ColorcheckerReader class for usage of this function.

    All possible chip grids (combinations of the board offset and small deviations of the square distances) are evaluated and the grid where the sum of the chip variances is minimal is selected (the variance of a chip is the maximum across channels to emphasize consistency across the worst channel).

    Args:
        rot_image: The (rotated) image of shape (height, width, channels).
        cc_board: The colorchecker board type (cc_passport or cc_classic).
        square_size: Size of a chip mask.
        safety_margin: Margin which is added around each chip during the search.
        square_dist_vertical: Vertical distance between chips (without the safety margin).
        square_dist_horizontal: Horizontal distance between chips (without the safety margin).

    Returns: Mask parameters per board part (mask_0 and for the passport board also mask_1).
    """
    assert rot_image.ndim == 3, "The image must be three-dimensional"
    assert rot_image.dtype == torch.float32, "The image must be of type torch.float32"

    square_size_expanded = square_size + safety_margin
    parts, n_rows, n_cols = _colorchecker_search_space(
        rot_image.size(0),
        rot_image.size(1),
        cc_board,
        square_size_expanded,
        square_dist_vertical,
        square_dist_horizontal,
    )

    # Variance of every possible chip position (max over channels). The means of all windows are computed via an integral image
    x = rot_image.to(torch.float64)
    means = []
    for v in (x, x * x):
        integral = F.pad(v.cumsum(dim=0).cumsum(dim=1), (0, 0, 1, 0, 1, 0))
        s = square_size_expanded
        window_sums = integral[s:, s:] - integral[:-s, s:] - integral[s:, :-s] + integral[:-s, :-s]
        means.append(window_sums / (s * s))
    variance = (means[1] - means[0].pow(2)).max(dim=2).values.to(torch.float32)

    deltas = range(-_DELTA_MAX, _DELTA_MAX + 1)
    masks = {}
    for i, (offset_left_min, offset_left_max, offset_top_max) in enumerate(parts):
        n_left = offset_left_max - offset_left_min + 1
        n_top = offset_top_max + 1

        # scores[delta_h, delta_v, offset_left, offset_top] = sum of the chip variances
        # For fixed deltas, each chip corresponds to a shifted window of the variance image
        scores = torch.zeros(len(deltas), len(deltas), n_top, n_left)
        for a, delta_h in enumerate(deltas):
            for b, delta_v in enumerate(deltas):
                for row in range(n_rows):
                    for col in range(n_cols):
                        top = row * (square_size_expanded + square_dist_vertical + delta_v)
                        left = offset_left_min + col * (square_size_expanded + square_dist_horizontal + delta_h)
                        scores[a, b] += variance[top : top + n_top, left : left + n_left]

        # The first minimum in the order (delta_h, delta_v, offset_left, offset_top)
        scores = scores.transpose(2, 3)
        a, b, offset_left, offset_top = np.unravel_index(scores.flatten().argmin().item(), scores.shape)
        masks[f"mask_{i}"] = {
            "offset_left": offset_left_min + int(offset_left) + safety_margin // 2,
            "offset_top": int(offset_top) + safety_margin // 2,
            "square_size": square_size,
            "square_dist_horizontal": square_dist_horizontal + safety_margin + deltas[a],
            "square_dist_vertical": square_dist_vertical + safety_margin + deltas[b],
        }

    return masks


@automatic_numpy_conversion
def colorchecker_automask_search_area(
    rot_image: torch.Tensor,
    cc_board: str,
    square_size: int,
    safety_margin: int,
    square_dist_vertical: int,
    square_dist_horizontal: int,
) -> torch.Tensor:
    """
    Visualize the search area of the automatic colorchecker detection algorithm. See the ColorcheckerReader class for usage of this function.

    Args:
        rot_image: The (rotated) image of shape (height, width, channels).
        cc_board: The colorchecker board type (cc_passport or cc_classic).
        square_size: Size of a chip mask.
        safety_margin: Margin which is added around each chip during the search.
        square_dist_vertical: Vertical distance between chips (without the safety margin).
        square_dist_horizontal: Horizontal distance between chips (without the safety margin).

    Returns: Count map (height, width) denoting the number of times each pixel was considered as the origin (top left corner) of a chip.
    """
    assert rot_image.ndim == 3, "The image must be three-dimensional"
    assert rot_image.dtype == torch.float32, "The image must be of type torch.float32"

    img_height, img_width = rot_image.shape[:2]
    square_size_expanded = square_size + safety_margin
    parts, n_rows, n_cols = _colorchecker_search_space(
        img_height, img_width, cc_board, square_size_expanded, square_dist_vertical, square_dist_horizontal
    )

    diff = torch.zeros(img_height + 1, img_width + 1, dtype=torch.int32)
    deltas = torch.arange(-_DELTA_MAX, _DELTA_MAX + 1)
    n_deltas = len(deltas)
    rows = torch.arange(n_rows).repeat_interleave(n_cols)[None, None, :]
    cols = torch.arange(n_cols).repeat(n_rows)[None, None, :]
    delta_h, delta_v = deltas[:, None, None], deltas[None, :, None]
    tops = (rows * (square_size_expanded + square_dist_vertical + delta_v)).expand(n_deltas, n_deltas, -1).flatten()
    lefts = (cols * (square_size_expanded + square_dist_horizontal + delta_h)).expand(n_deltas, n_deltas, -1).flatten()
    ones = torch.ones_like(tops, dtype=torch.int32)

    for offset_left_min, offset_left_max, offset_top_max in parts:
        top, bottom = tops, tops + offset_top_max + 1
        left, right = lefts + offset_left_min, lefts + offset_left_max + 1
        diff.index_put_((top, left), ones, accumulate=True)
        diff.index_put_((top, right), -ones, accumulate=True)
        diff.index_put_((bottom, left), -ones, accumulate=True)
        diff.index_put_((bottom, right), ones, accumulate=True)

    return diff.cumsum(dim=0).cumsum(dim=1)[:img_height, :img_width].to(torch.int32)


class ColorcheckerReader:
    label_colors_classic = MappingProxyType({
        "dark_skin": "#735244",
        "light_skin": "#c29682",
        "blue_sky": "#627a9d",
        "foliage": "#576c43",
        "blue_flower": "#8580b1",
        "bluish_green": "#67bdaa",
        "orange": "#d67e2c",
        "purplish_blue": "#505ba6",
        "moderate_red": "#c15a63",
        "purple": "#5e3c6c",
        "yellow_green": "#9dbc40",
        "orange_yellow": "#e0a32e",
        "blue": "#383d96",
        "green": "#469449",
        "red": "#af363c",
        "yellow": "#e7c71f",
        "magenta": "#bb5695",
        "cyan": "#0885a1",
        "white": "#f3f3f2",
        "neutral_8": "#c8c8c8",
        "neutral_65": "#a0a0a0",
        "neutral_5": "#7a7a7a",
        "neutral_35": "#555555",
        "black": "#343434",
    })
    label_colors_video = MappingProxyType({
        "confetti": "#ece85c",
        "froly": "#f18171",
        "lavender_magenta": "#f08eed",
        "cornflower_blue": "#747df1",
        "blizzard_blue": "#9eebed",
        "pastel_green": "#90e168",
        "tobacco_brown": "#6d5840",
        "antique_brass": "#c59064",
        "gold_sand": "#e8c49a",
        "tumbleweed": "#deb282",
        "pancho": "#ecccab",
        "desert_sand": "#edceb0",
        "merlin": "#45433e",
        "chicago": "#605f5a",
        "lemon_grass": "#98968b",
        "dawn": "#aba89c",
        "ash": "#c4c0b5",
        "westar": "#dfdbd1",
        "iridium": "#3b3a35",
        "dune": "#363531",
        "davy_grey": "#575853",
        "moon_mist": "#dcd8cc",
        "timberwolf": "#e0dcd0",
        "white_rock": "#eee8dd",
    })
    label_colors_passport = MappingProxyType(label_colors_classic | label_colors_video)

    label_mapping_classic = MappingProxyType({
        "background": 0,
        "dark_skin": 1,
        "light_skin": 2,
        "blue_sky": 3,
        "foliage": 4,
        "blue_flower": 5,
        "bluish_green": 6,
        "orange": 7,
        "purplish_blue": 8,
        "moderate_red": 9,
        "purple": 10,
        "yellow_green": 11,
        "orange_yellow": 12,
        "blue": 13,
        "green": 14,
        "red": 15,
        "yellow": 16,
        "magenta": 17,
        "cyan": 18,
        "white": 19,
        "neutral_8": 20,
        "neutral_65": 21,
        "neutral_5": 22,
        "neutral_35": 23,
        "black": 24,
    })
    label_mapping_passport = MappingProxyType(
        label_mapping_classic
        | {
            "confetti": 25,
            "froly": 26,
            "lavender_magenta": 27,
            "cornflower_blue": 28,
            "blizzard_blue": 29,
            "pastel_green": 30,
            "tobacco_brown": 31,
            "antique_brass": 32,
            "gold_sand": 33,
            "tumbleweed": 34,
            "pancho": 35,
            "desert_sand": 36,
            "merlin": 37,
            "chicago": 38,
            "lemon_grass": 39,
            "dawn": 40,
            "ash": 41,
            "westar": 42,
            "iridium": 43,
            "dune": 44,
            "davy_grey": 45,
            "moon_mist": 46,
            "timberwolf": 47,
            "white_rock": 48,
        }
    )
    label_mapping_classic = LabelMapping(
        label_mapping_classic,
        zero_is_invalid=True,
        label_colors=label_colors_classic,
    )
    label_mapping_passport = LabelMapping(
        label_mapping_passport,
        zero_is_invalid=True,
        label_colors=label_colors_passport,
    )

    @requires_extra(_missing_library)
    def __init__(
        self,
        img_dir: DataPath,
        cc_board: str,
        scaling_factor: float = 1.0,
        flipped: bool = False,
        rot_angle: float = None,
        square_size: int = None,
        safety_margin: int = None,
        square_dist_horizontal: int = None,
        square_dist_vertical: int = None,
    ):
        """
        The purpose of this class is to generate annotation masks for hyperspectral colorchecker images.

        There is two annotation options:
        - `ColorcheckerReader.create_automask()`: Automatically generates an annotation mask.
        - `ColorcheckerReader.create_mask()`: Generates a custom annotation mask.

        >>> from htc.settings import settings
        >>> from htc.utils.ColorcheckerReader import ColorcheckerReader
        >>> from htc.tivita.DataPath import DataPath
        >>> cc_board = "cc_classic"
        >>> img_dir = settings.data_dirs.studies / "2022_12_25_colorchecker_MIC1_TivitaHalogen/2022_12_25_20_45_29"
        >>> img_dir.exists()
        True
        >>> img_dir = DataPath(img_dir)
        >>> cc_reader = ColorcheckerReader(img_dir, cc_board)
        >>> automask = cc_reader.create_automask()
        >>> custom_mask_params = dict(
        ...     square_size=70, square_dist_horizontal=34, square_dist_vertical=30, offset_top=60, offset_left=24
        ... )
        >>> custom_mask = cc_reader.create_mask({"mask_0": custom_mask_params})

        Args:
            img_dir: DataPath to the image directory (timestamp folder).
            cc_board: String describing the type of colorchecker board which is either the[colorchecker classic](https://www.xrite.com/de/categories/calibration-profiling/colorchecker-classic), referred to as "cc_classic" or a combination of the [colorchecker classic mini](https://www.xrite.com/categories/calibration-profiling/colorchecker-classic-family/colorchecker-classic-mini) and the video color chips of the [colorchecker passport video](https://www.xrite.com/categories/calibration-profiling/colorchecker-passport-video), referred to as "cc_passport".
            scaling_factor: For the Tivita Halogen camera, the lens can be exchanged, leading to a different field of view (FOV). The scaling factor compensates for this by down- or upscaling the colorchecker mask accordingly. The default value of 1.0 is ideal for the Tivita Surgery camera. A value of about 0.88 works well for the Tivita Halogen camera with the 25 mm lens.
            rot_angle: The rotation of the colorchecker board is corrected. The rotation angle is automatically determined by default, but if the determined rotation angle is not satisfying, a custom rotation angle rot_angle (in degrees) can be input.
            flipped: If the colorchecker board is upside-down, set flipped to True. The orientation of the mask will then be corrected.
            square_size: The size of the squares of the colorchecker mask. Provide a custom value if the default is not satisfying.
            safety_margin: The safety margin is the number of pixels added to the square size. TProvide a custom value if the default is not satisfying.
            square_dist_horizontal: The horizontal distance between the squares of the colorchecker mask. Provide a custom value if the default is not satisfying.
            square_dist_vertical: The vertical distance between the squares of the colorchecker mask. Provide a custom value if the default is not satisfying.
        """
        self.img_dir = img_dir
        rgb_img = self.img_dir.read_rgb_reconstructed()

        if rot_angle is None:
            self.rot_angle = determine_skew(rgb2gray(rgb_img))
        else:
            self.rot_angle = rot_angle

        assert self.rot_angle is not None, (
            "Rotation angle could not be determined as None was returned, doublechecking of the HSI cube is needed!"
        )
        assert -30 <= self.rot_angle <= 30, (
            f"Rotation angle of {self.rot_angle} is not applied, doublechecking is needed!"
        )

        if flipped:
            self.rot_angle = 180 + self.rot_angle

        self.rot_rgb = torch.from_numpy(rotate(rgb_img, self.rot_angle, resize=False, mode="reflect")).float()
        self.img_height, self.img_width = self.rot_rgb.shape[0:2]

        assert cc_board in [
            "cc_passport",
            "cc_classic",
        ], f"cc_board should be either cc_passport or cc_classic, but {cc_board} was given"
        self.cc_board = cc_board

        if self.cc_board == "cc_passport":
            self.square_size = int(26 * scaling_factor) if square_size is None else square_size
            self.safety_margin = int(12 * scaling_factor) if safety_margin is None else safety_margin
            self.square_dist_horizontal = (
                int(36 * scaling_factor) if square_dist_horizontal is None else square_dist_horizontal
            )
            self.square_dist_vertical = (
                int(35 * scaling_factor) if square_dist_vertical is None else square_dist_vertical
            )

        if self.cc_board == "cc_classic":
            self.square_size = int(64 * scaling_factor) if square_size is None else square_size
            self.safety_margin = int(15 * scaling_factor) if safety_margin is None else safety_margin
            self.square_dist_horizontal = (
                int(40 * scaling_factor) if square_dist_horizontal is None else square_dist_horizontal
            )
            self.square_dist_vertical = (
                int(36 * scaling_factor) if square_dist_vertical is None else square_dist_vertical
            )

        # The safety margin ensures that a solution more close to the center of the color chips is found
        self.square_dist_horizontal -= self.safety_margin
        self.square_dist_vertical -= self.safety_margin

        self.mask_params = {}

    def create_mask(
        self,
        mask_params: dict[str, dict[str, int]],
    ) -> torch.Tensor:
        """
        Generates an annotation mask from a given set of mask parameters. This is for example stored in `self.mas_params` after running `create_automask()`.

        Args:
            mask_params: Specifies the 5 mask parameters `offset_left` and `offset_top` (x- and y-coordinate of the origin of the colorchecker mask),  `square_size` (edge length of the square annotation for an individual color chip), `square_dist_horizontal` and`square_dist_vertical` (distance between neighboring square annotations along the x- and y-axis) (cf. htc/utils/colorchecker_mask_sketch.svg) for each mask, e.g. `{"mask_0": {"offset_left": 1}}`. There should be only "mask_0" for the colorchecker classic and "mask_0" and "mask_1" for the colorchecker passport.

        Returns: The custom annotation mask of the image.
        """

        def mask_from_params(params: dict[str, int]) -> torch.Tensor:
            mask = torch.zeros(self.img_height, self.img_width, dtype=torch.int32)

            if self.cc_board == "cc_passport":
                for row in range(4):
                    for col in range(6):
                        idx = row * 6 + (5 - col) + 1
                        left_min = params["offset_left"] + row * (
                            params["square_size"] + params["square_dist_horizontal"]
                        )
                        top_min = params["offset_top"] + col * (params["square_size"] + params["square_dist_vertical"])
                        mask[top_min : top_min + params["square_size"], left_min : left_min + params["square_size"]] = (
                            idx
                        )

            else:
                for row in range(4):
                    for col in range(6):
                        idx = row * 6 + col + 1
                        top_min = params["offset_top"] + row * (params["square_size"] + params["square_dist_vertical"])
                        left_min = params["offset_left"] + col * (
                            params["square_size"] + params["square_dist_horizontal"]
                        )

                        mask[top_min : top_min + params["square_size"], left_min : left_min + params["square_size"]] = (
                            idx
                        )

            if self.rot_angle is not None:
                mask = rotate(mask.numpy(), -self.rot_angle, resize=False, mode="constant", cval=0, order=0)
                mask = torch.from_numpy(mask)

            return mask

        if self.cc_board == "cc_passport":
            assert len(mask_params) == 2, f"Two masks are supported for cc_passport, but {len(mask_params)} were given"
            left_mask = mask_from_params(mask_params["mask_0"])
            right_mask = mask_from_params(mask_params["mask_1"])
            right_mask[right_mask > 0] = right_mask[right_mask > 0] + 24

            return left_mask + right_mask
        else:
            assert len(mask_params) == 1, (
                f"Only one mask is supported for cc_classic, but {len(mask_params)} were given"
            )
            return mask_from_params(mask_params["mask_0"])

    def create_automask(self) -> torch.Tensor:
        """
        Automatically create an annotation mask for the colorchecker image. Only works for "regular" images without distortions (viewed from the top) and only if all colorchecker chips are visible.

        Returns: Annotation mask of the image which is optimal according to the deviation score. The estimated paramters are stored in this class in the `self.mas_params` attribute.
        """
        self.mask_params = colorchecker_automask(
            self.rot_rgb,
            cc_board=self.cc_board,
            square_size=self.square_size,
            safety_margin=self.safety_margin,
            square_dist_horizontal=self.square_dist_horizontal,
            square_dist_vertical=self.square_dist_vertical,
        )
        return self.create_mask(self.mask_params)

    def automask_search_area(self) -> torch.Tensor:
        """
        Returns the search area for the automatic mask generation. This is the area where squares for the color chips are placed during optimization.

        Returns: A count map denoting the number of times each pixel was selected as the origin (top left corner) of a color chip area.
        """
        return colorchecker_automask_search_area(
            self.rot_rgb,
            cc_board=self.cc_board,
            square_size=self.square_size,
            safety_margin=self.safety_margin,
            square_dist_horizontal=self.square_dist_horizontal,
            square_dist_vertical=self.square_dist_vertical,
        )

    def save_mask(self, mask: torch.Tensor) -> None:
        """
        Saves a given annotation mask.

        Args:
            mask: Annotation mask which was generated either automatically or custom.
        """
        savepath = self.img_dir() / "annotations" / f"{self.img_dir.timestamp}#squares#automask#{self.cc_board}.png"
        savepath.parent.mkdir(exist_ok=True, parents=True)
        Image.fromarray(mask.numpy()).save(savepath, optimize=True)
