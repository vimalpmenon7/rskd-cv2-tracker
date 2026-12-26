"""Find people in one frame with YOLOX-tiny on ONNX Runtime (CPU)."""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

PERSON = 0              # class index in COCO
MIN_SCORE = 0.1         # low on purpose: the tracker's second pass needs the weak boxes
NMS_IOU = 0.65          # boxes overlapping more than this are the same person


class PersonDetector:
    def __init__(self, model_path: Path):
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.size = model_input.shape[2]  # square input, 416 pixels
        self.grid, self.stride = self._make_grid()

    def _make_grid(self) -> tuple[np.ndarray, np.ndarray]:
        """The model predicts relative to grid cells of 8, 16 and 32 pixels."""
        grids, strides = [], []
        for stride in (8, 16, 32):
            n = self.size // stride
            ys, xs = np.mgrid[:n, :n]
            grids.append(np.stack([xs, ys], axis=-1).reshape(-1, 2))
            strides.append(np.full((n * n, 1), stride))
        return np.concatenate(grids), np.concatenate(strides)

    def __call__(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """BGR image -> (N x 4 boxes as x1 y1 x2 y2 in image pixels, N scores)."""
        height, width = image.shape[:2]
        scale = min(self.size / width, self.size / height)
        resized = cv2.resize(image, (round(width * scale), round(height * scale)))
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)  # keep shape, pad with grey
        canvas[: resized.shape[0], : resized.shape[1]] = resized
        blob = canvas.transpose(2, 0, 1)[None].astype(np.float32)

        out = self.session.run(None, {self.input_name: blob})[0][0]
        scores = out[:, 4] * out[:, 5 + PERSON]  # "is an object" x "is a person"
        keep = scores >= MIN_SCORE
        out, scores = out[keep], scores[keep]
        centers = (out[:, :2] + self.grid[keep]) * self.stride[keep]
        sizes = np.exp(out[:, 2:4]) * self.stride[keep]
        boxes = np.hstack([centers - sizes / 2, centers + sizes / 2]) / scale

        xywh = np.hstack([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]])
        chosen = np.array(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), MIN_SCORE, NMS_IOU), dtype=int).reshape(-1)
        boxes = np.clip(boxes[chosen], 0, [width, height, width, height])
        return boxes, scores[chosen]
