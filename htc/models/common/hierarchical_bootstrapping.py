# SPDX-FileCopyrightText: 2022 Division of Intelligent Medical Systems, DKFZ
# SPDX-License-Identifier: MIT

import random

import torch


def _random_seed() -> int:
    # We are generating a random number which will be used as seed during bootstrapping
    # This produces different bootstraps when the user calls this function multiple times while still allowing to set a seed (e.g., via seed_everything())
    return torch.randint(0, torch.iinfo(torch.int32).max, (1,), dtype=torch.int32).item()


def hierarchical_bootstrapping(
    mapping: dict[int, dict[int, list[int]]], n_subjects: int, n_images: int, n_bootstraps: int = 5000
) -> torch.Tensor:
    """
    Creates bootstrap samples based on a three-level hierarchy (domain_name, subject_name, image_name) while always selecting all domains in every bootstrap and the specified number of subjects and images (both with resampling).

    Note: This function is not deterministic but you can set a seed.

    >>> from lightning import seed_everything
    >>> seed_everything(1)  # doctest: +ELLIPSIS
    [...]
    >>> mapping = {
    ...     0: {0: [10]},  # First camera, one subject with one image
    ...     1: {1: [20, 30], 2: [40]},  # Second camera, two subjects with two and one image each
    ... }
    >>> hierarchical_bootstrapping(mapping, n_subjects=2, n_images=1, n_bootstraps=4)
    tensor([[10, 10, 20, 20],
            [10, 10, 20, 30],
            [10, 10, 30, 30],
            [10, 10, 40, 30]])

    Args:
        mapping: Domain to subjects to images mapping.
        n_subjects: Number of subjects to draw with replacement.
        n_images: Number of images to draw with replacement.
        n_bootstraps: Total number of bootstraps.

    Returns: Matrix of shape (n_bootstraps, n_domains * n_subjects * n_images) with the bootstraps. It contains the values provided for the images (final layer in the mapping).
    """
    rng = random.Random(_random_seed())
    domains = [list(subjects.values()) for subjects in mapping.values()]

    # Per domain, select random subjects and per subject random images (both with replacement)
    bootstraps = [
        [
            img
            for subjects in domains
            for images in rng.choices(subjects, k=n_subjects)
            for img in rng.choices(images, k=n_images)
        ]
        for _ in range(n_bootstraps)
    ]

    return torch.tensor(bootstraps, dtype=torch.int64).reshape(n_bootstraps, len(mapping) * n_subjects * n_images)


def hierarchical_bootstrapping_labels(
    domain_subjects_images_mapping: dict[int, dict[int, list[int]]],
    label_images_mapping: dict[int, list[int]],
    n_labels: int,
    n_bootstraps: int = 5000,
    oversampling: bool = False,
) -> torch.Tensor:
    """
    Creates bootstrap samples based on a three-level hierarchy (domain_name, subject_name, image_name) while always selecting all domains equally often in every bootstrap. Compared to `hierarchical_bootstrapping()`, this function takes the labels into account and always selects images with the same label for each domain tuple. For each domain and label, one subject and one image is selected, i.e. selection of different subjects is preferred over selecting many images per subject.

    Using this function, a batch with a size of 4 may look like this:
    | domain | subject | image | label |
    |---|---|---|---|
    | D1 | S1 | I1 | liver |
    | D2 | S2 | I2 | liver |
    | D1 | S1 | I3 | colon |
    | D2 | S3 | I4 | colon |

    Note: This function is not deterministic but you can set a seed.

    >>> from lightning import seed_everything
    >>> seed_everything(0)  # doctest: +ELLIPSIS
    [...]
    >>> domain_mapping = {
    ...     0: {0: [10, 11]},  # First camera, one subject with two images
    ...     1: {1: [20, 30], 2: [40]},  # Second camera, two subjects with two and one image each
    ... }
    >>> label_images_mapping = {
    ...     100: [10, 11, 20],  # Images 10, 11 and 20 have label 100
    ...     200: [10, 30, 40],  # Images 10, 30 and 40 have label 200
    ... }
    >>> hierarchical_bootstrapping_labels(domain_mapping, label_images_mapping, n_labels=2, n_bootstraps=4)
    tensor([[11, 20, 10, 40],
            [11, 20, 11, 20],
            [10, 30, 10, 20],
            [10, 40, 10, 30]])

    Args:
        domain_subjects_images_mapping: Domain to subjects to images mapping.
        label_images_mapping: Label to images mapping. Every image must occur in the domain_subjects_images_mapping exactly once.
        n_labels: Number of labels to draw with replacement per domain. For example, with 3 domains and 2 labels, 6 images will be selected per bootstrap sample.
        n_bootstraps: Total number of bootstraps.
        oversampling: If True, instead selecting the labels randomly, the least currently chosen label is selected first. This is achieved by keeping an account for the already selected labels (including every label for each image) which is updated whenever selecting an image. This may still not yield a perfect balance across labels because some labels appear on nearly all images (e.g., background) but underrepresented classes are at least selected as often as possible.

    Returns: Matrix of shape (n_bootstraps, n_domains * n_labels) with the bootstraps. It contains the values provided for the images (final layer in the mappings).
    """
    assert len(label_images_mapping) > 0, "The mapping from labels to images is empty"

    # The same subject may occur in multiple domains, so we identify subjects by (domain, subject)
    image2subject = {
        img: (d, s)
        for d, subjects in domain_subjects_images_mapping.items()
        for s, images in subjects.items()
        for img in images
    }

    # choices[label][domain] = image lists of all subjects of this domain which have images with this label
    choices = []
    for label, images in label_images_mapping.items():
        subject_images = {}
        for img in images:
            subject_images.setdefault(image2subject[img], []).append(img)

        domains = [
            [imgs for (d, _), imgs in subject_images.items() if d == domain]
            for domain in domain_subjects_images_mapping
        ]
        assert all(domains), f"Label {label} is not present in all domains (only the images {images} have this label)"
        choices.append(domains)

    # For oversampling: indices of all labels which appear in each image and how often each label was selected so far
    image_labels = {}
    for i, images in enumerate(label_images_mapping.values()):
        for img in images:
            image_labels.setdefault(img, []).append(i)
    label_counts = [0] * len(choices)

    rng = random.Random(_random_seed())
    bootstraps = []
    for _ in range(n_bootstraps * n_labels):
        if oversampling:
            # From the labels with the lowest count so far, select one randomly
            min_count = min(label_counts)
            label = rng.choice([i for i, c in enumerate(label_counts) if c == min_count])
        else:
            label = rng.randrange(len(choices))

        # Per domain, select a random subject (which has this label) and a random image of this subject
        for subjects in choices[label]:
            img = rng.choice(rng.choice(subjects))
            bootstraps.append(img)
            for i in image_labels[img]:
                label_counts[i] += 1

    return torch.tensor(bootstraps, dtype=torch.int64).reshape(n_bootstraps, -1)
