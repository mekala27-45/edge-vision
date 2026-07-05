from __future__ import annotations

import numpy as np

from edgevision.benchmark import top1_agreement, topk_agreement


def test_top1_agreement_half() -> None:
    a = np.array([[0.1, 0.9, 0.0], [0.8, 0.1, 0.1]])
    b = np.array([[0.2, 0.7, 0.1], [0.1, 0.2, 0.7]])  # sample 0 agrees, sample 1 doesn't
    assert top1_agreement(a, b) == 0.5


def test_topk_agreement_full_overlap() -> None:
    a = np.array([[3.0, 2.0, 1.0, 0.0]])
    b = np.array([[2.9, 2.1, 1.1, 0.1]])  # same top-2 set {0,1}
    assert topk_agreement(a, b, 2) == 1.0


def test_topk_agreement_partial_overlap() -> None:
    a = np.array([[3.0, 2.0, 1.0, 0.0]])  # top-2 = {0, 1}
    b = np.array([[3.0, 0.0, 1.0, 2.0]])  # top-2 = {0, 3}
    assert topk_agreement(a, b, 2) == 0.5  # overlap {0} / 2
