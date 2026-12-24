"""Assignment 4, Section 2: resolve overlapping detections with non-maximum suppression (TODO 2.3)."""
from __future__ import annotations

import numpy as np

from boxes import iou


def nms(boxes, scores, threshold):
    """Greedy non-maximum suppression on the detections of one class in one image (Lecture 17, p35 and p42).

    Parameters
    ----------
    boxes : (N, 4) array
        The boxes as corners (x1, y1, x2, y2).
    scores : (N,) array
        Their scores.
    threshold : float
        The overlap above which a lower-scoring box is removed, for example 0.5.

    Returns
    -------
    keep : (K,) int array
        The indices of the boxes kept, in decreasing score.

    The rule
    --------
    Take the boxes in decreasing score. Equal scores keep the order they were given in (a stable sort).
    Keep the first box still in the list, then remove from the list every other box whose IoU with it is
    above `threshold`. Repeat until the list is empty. An empty input gives an empty array.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    keep = []
    # STUDENT BEGIN 2.3
    order = np.argsort(-scores, kind="stable")

    while order.size > 0:
        current = order[0]
        keep.append(current)
        remaining = order[1:]

        overlaps = iou(boxes[current], boxes[remaining])
        order = remaining[overlaps <= threshold]
    #raise NotImplementedError("TODO 2.3: implement nms. See its docstring and the handout.")
    # STUDENT END 2.3
    return np.asarray(keep, dtype=int)
