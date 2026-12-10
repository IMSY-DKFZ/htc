# SPDX-FileCopyrightText: 2022 Division of Intelligent Medical Systems, DKFZ
# SPDX-License-Identifier: MIT

import pytest
import torch

from htc.evaluation.evaluate_superpixels import EvaluateSuperpixelImage, spxs_label_assignment
from htc.models.image.DatasetImage import DatasetImage
from htc.settings import settings
from htc.settings_seg import settings_seg
from htc.utils.Config import Config


def spxs_label_assignment_reference(
    spxs: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # Simple (but slow) reference implementation which iterates over all superpixels
    predictions = torch.ones(labels.shape, dtype=torch.int64) * len(settings_seg.labels)
    spx_indices = spxs.unique()
    spx_label_counts = torch.zeros(len(spx_indices), len(settings_seg.labels), dtype=torch.int32)

    for s in spx_indices:
        spx_labels = labels[spxs == s]
        spx_mask = mask[spxs == s]

        spx_labels = spx_labels[spx_mask]
        assert torch.all(spx_labels < settings.label_index_thresh), "Invalid label"

        if spx_labels.numel() == 0:
            # Superpixel contains only invalid pixels --> assign background
            label = 0
        else:
            l, c = spx_labels.unique(return_counts=True)
            spx_label_counts[s, l] = c.to(torch.int32)

            label = spx_label_counts[s].argmax().item()
            assert label == spx_labels.mode().values.item(), "Wrong superpixel label"

        predictions[spxs == s] = label

    assert torch.all(predictions != len(settings_seg.labels)), "All pixels must get a label assigned"

    return predictions, spx_label_counts


@pytest.mark.filterwarnings(
    r"ignore:(ground truth|prediction) is all 0, this may result in nan/inf distance\.:UserWarning"
)
class TestEvaluateSuperpixelImage:
    def test_reference_implementation(self) -> None:
        config = Config({
            "label_mapping": settings_seg.label_mapping,
            "input/normalization": "L1",
            "input/superpixels/n_segments": 1000,
            "input/superpixels/compactness": 10,
        })

        dataset = DatasetImage.example_dataset(config)
        sample = dataset[0]
        assert sample["spxs"].max() < config["input/superpixels/n_segments"]

        assignments_ref, counts_ref = spxs_label_assignment_reference(
            sample["spxs"], sample["labels"], sample["valid_pixels"]
        )
        predictions, counts = spxs_label_assignment(sample["spxs"], sample["labels"], sample["valid_pixels"])
        assert torch.all(predictions == assignments_ref)
        assert torch.all(counts == counts_ref)

        result = EvaluateSuperpixelImage().evaluate(sample)
        assert torch.all(result["assignments"] == assignments_ref)
        assert result["assignments"].shape == sample["labels"].shape
        assert torch.all(result["label_counts"] == counts_ref)
        assert "dice_metric_image" in result["evaluation"]

    def test_numpy(self) -> None:
        spxs = torch.tensor([[0, 0, 1], [0, 1, 1]])
        labels = torch.tensor([[2, 2, 1], [0, 0, 1]])
        mask = torch.tensor([[True, True, True], [True, False, True]])

        predictions, counts = spxs_label_assignment(spxs, labels, mask, n_classes=3)
        predictions_np, counts_np = spxs_label_assignment(spxs.numpy(), labels.numpy(), mask.numpy(), n_classes=3)
        assert torch.all(predictions == torch.from_numpy(predictions_np))
        assert torch.all(counts == torch.from_numpy(counts_np))
