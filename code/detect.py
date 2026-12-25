"""Assignment 4, Section 1: run a pretrained detector (TODO 1.1)."""
from __future__ import annotations

import time

import torch
from PIL import Image


def run_detector(model, preprocess, images):
    """Run a detector on images and return its raw detections in COCO's format.

    Parameters
    ----------
    model : torchvision detection model
        Already built with its pinned weights and settings, in evaluation mode (`code/run.py` builds it).
    preprocess : function
        The weights' own transform: it turns a PIL image into the tensor the model expects.
    images : list of (image_id, path)
        The images to run, in order.

    Returns
    -------
    detections : list of dict
        One dict per box: {"image_id": int, "category_id": int, "bbox": [x, y, w, h], "score": float}.
        The model returns each box as corners (x1, y1, x2, y2): store it as the top-left corner, then the width
        and the height. Its labels are already COCO category ids: store them as they are.
    seconds : list of float
        For each image, the time of the model call alone, measured with `time.perf_counter()`.

    Open each image with `Image.open(path).convert("RGB")`, apply `preprocess`, and call the model on a list of
    one tensor: `model([x])[0]` is a dict with "boxes", "scores" and "labels". Run inside `torch.no_grad()`.
    """
    detections, seconds = [], []
    # STUDENT BEGIN 1.1
    # Use the device the model is on (CPU, or GPU with --device cuda).
    param = next(iter(model.parameters()), None) if hasattr(model, "parameters") else None
    device = param.device if param is not None else torch.device("cpu")

    with torch.no_grad():
        for image_id, path in images:
            # Prepare the image before starting the timer.
            with Image.open(path) as image:
                input_tensor = preprocess(image.convert("RGB")).to(device)

            # GPU work is asynchronous: wait for it so the time is accurate.
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            outputs = model([input_tensor])
            if device.type == "cuda":
                torch.cuda.synchronize()
            seconds.append(time.perf_counter() - start)

            prediction = outputs[0]
            boxes = prediction["boxes"].tolist()
            scores = prediction["scores"].tolist()
            labels = prediction["labels"].tolist()

            for (x1, y1, x2, y2), score, label in zip(
                boxes, scores, labels
            ):
                detections.append({
                    "image_id": int(image_id),
                    "category_id": int(label),
                    "bbox": [
                        float(x1),
                        float(y1),
                        float(x2 - x1),
                        float(y2 - y1),
                    ],
                    "score": float(score),
                })
    #raise NotImplementedError("TODO 1.1: implement run_detector. See its docstring and the handout.")
    # STUDENT END 1.1
    return detections, seconds