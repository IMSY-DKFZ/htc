# SPDX-FileCopyrightText: 2022 Division of Intelligent Medical Systems, DKFZ
# SPDX-License-Identifier: MIT

import numpy as np
import torch

from htc.evaluation.evaluate_images import evaluate_images
from htc.settings_seg import settings_seg
from htc.utils.general import automatic_numpy_conversion


@automatic_numpy_conversion
def spxs_label_assignment(
    spxs: torch.Tensor | np.ndarray,
    labels: torch.Tensor | np.ndarray,
    mask: torch.Tensor | np.ndarray,
    n_classes: int | None = None,
) -> tuple[torch.Tensor | np.ndarray, torch.Tensor | np.ndarray]:
    """
    Calculates the label of a superpixel by taking the mode of all labels inside the superpixel and then assigning this label to each pixel in the superpixel.

    >>> spxs = torch.tensor([[0, 0, 1], [0, 1, 1]])
    >>> labels = torch.tensor([[2, 2, 1], [0, 0, 1]])
    >>> mask = torch.tensor([[True, True, True], [True, False, True]])
    >>> assignments, counts = spxs_label_assignment(spxs, labels, mask, n_classes=3)
    >>> assignments
    tensor([[2, 2, 1],
            [2, 1, 1]])
    >>> counts
    tensor([[1, 0, 2],
            [0, 2, 0]], dtype=torch.int32)

    Args:
        spxs: Image with the superpixel ids. Shape: (Height x Width) of Image
        labels: Image with the labels. Shape: (Height x Width) of Image
        mask: Mask image denoting which pixels should be considered (True = pixel will be used). Shape: (Height x Width) of Image
        n_classes: The number of classes which determines the output shape (defaults to the number of labels in the segmentation task).

    Returns: Tuple with the assignments (same shape as image) and a counts matrix (shape = (n_superpixels, n_classes)) which lists in detail the number of pixels per class which occurred in each superpixel. Superpixels without any valid pixel are assigned to the first class.
    """
    if n_classes is None:
        n_classes = len(settings_seg.labels)

    assert spxs.shape == labels.shape and spxs.shape == mask.shape, "All input tensors must have the same shape"
    assert len(spxs.shape) == 2, "Only 2D images are allowed"

    spxs = spxs.to(torch.int64)
    labels = labels.to(torch.int64)
    mask = mask.to(torch.bool)
    assert torch.all((labels[mask] >= 0) & (labels[mask] < n_classes)), f"All valid labels must be in [0, {n_classes})"

    # Count for each superpixel which labels the corresponding (valid) pixels have
    n_spxs = spxs.max().item() + 1
    spx_label_counts = torch.bincount(spxs[mask] * n_classes + labels[mask], minlength=n_spxs * n_classes)
    spx_label_counts = spx_label_counts.reshape(n_spxs, n_classes).to(torch.int32)

    # The label of the superpixel is the mode of the labels (superpixels without valid pixels are assigned to class 0)
    assignments = spx_label_counts.argmax(dim=1)[spxs]
    assert assignments.shape == spxs.shape, "Assigned image has the wrong shape"
    assert spx_label_counts.shape == (n_spxs, n_classes), "Invalid shape for the counts matrix"

    return assignments, spx_label_counts


class EvaluateSuperpixelImage:
    def evaluate(self, sample: dict) -> dict:
        # Assign each pixel the label of the superpixel, i.e. the mode of the reference annotation
        assignments, spx_label_counts = spxs_label_assignment(sample["spxs"], sample["labels"], sample["valid_pixels"])

        return {
            "evaluation": self._evaluate(assignments, sample),
            "assignments": assignments,
            "label_counts": spx_label_counts,
        }

    def _evaluate(self, predictions: torch.Tensor, sample: dict) -> dict:
        predictions = predictions.unsqueeze(dim=0)
        labels = sample["labels"].unsqueeze(dim=0)
        mask = sample["valid_pixels"].unsqueeze(dim=0)
        result = evaluate_images(predictions, labels, mask)[0]

        return result
