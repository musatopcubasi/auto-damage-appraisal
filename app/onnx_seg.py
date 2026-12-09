"""Pure ONNX Runtime YOLO-Seg inference engine (zero PyTorch / Ultralytics dependency).

Implements full end-to-end segmentation:
  1. Aspect-preserving letterbox preprocessing (BGR -> RGB NCHW float32)
  2. ONNX Runtime CPUExecutionProvider forward pass
  3. Confidence thresholding & OpenCV C++ class-aware NMS
  4. Prototype mask decoding (coeffs @ protos -> sigmoid -> unpad -> resize -> bbox crop)
  5. Lightweight OpenCV mask + label visualization
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort


# Distinct BGR palette for damage/part overlay visualization
_PALETTE_BGR: list[tuple[int, int, int]] = [
    (56, 56, 255),    # red
    (49, 151, 255),   # orange
    (31, 178, 255),   # amber
    (29, 178, 52),    # green
    (255, 114, 72),   # blue
    (203, 56, 255),   # magenta
]


@dataclass
class SegPrediction:
    boxes_xyxy: np.ndarray      # shape (K, 4) float32 in original image coords
    scores: np.ndarray          # shape (K,) float32
    class_ids: np.ndarray       # shape (K,) int32
    masks: list[np.ndarray]     # K boolean masks of shape (orig_h, orig_w)
    names: dict[int, str]


def _parse_names_metadata(meta_map: dict[str, str], num_classes: int) -> dict[int, str]:
    raw = meta_map.get("names", "")
    if raw:
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, dict):
                return {int(k): str(v) for k, v in parsed.items()}
            if isinstance(parsed, list):
                return {i: str(v) for i, v in enumerate(parsed)}
        except Exception:
            pass
    return {i: str(i) for i in range(num_classes)}


def _letterbox(img_bgr: np.ndarray, target_size: int) -> tuple[np.ndarray, float, int, int]:
    """Resize with aspect ratio preserved and pad to (target_size, target_size)."""
    h, w = img_bgr.shape[:2]
    scale = min(target_size / h, target_size / w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = (target_size - new_w) / 2.0
    pad_h = (target_size - new_h) / 2.0
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return padded, scale, left, top


class OnnxYoloSegmenter:
    """Self-contained ONNX Runtime YOLO-seg predictor (Preprocess + Inference + NMS + Masks)."""

    def __init__(
        self,
        weights_path: str | Path,
        imgsz: int | None = None,
        intra_op_threads: int | None = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"ONNX weights not found: {self.weights_path}")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.inter_op_num_threads = 1
        if intra_op_threads is not None:
            opts.intra_op_num_threads = int(intra_op_threads)
        else:
            env_threads = os.getenv("ONNX_INTRA_OP_THREADS", "").strip()
            if env_threads.isdigit() and int(env_threads) > 0:
                opts.intra_op_num_threads = int(env_threads)
            else:
                # Default to half of logical cores (≈ physical cores) capped to [1, 16]
                logical = os.cpu_count() or 2
                opts.intra_op_num_threads = max(1, min(16, logical // 2 if logical >= 4 else logical))

        self.intra_op_threads = opts.intra_op_num_threads
        self.session = ort.InferenceSession(
            str(self.weights_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        in_h = inp.shape[2] if len(inp.shape) >= 4 and isinstance(inp.shape[2], int) else (imgsz or 640)
        self.imgsz = int(imgsz or in_h)

        out0_shape = self.session.get_outputs()[0].shape
        out1_shape = self.session.get_outputs()[1].shape
        self.num_mask_coeffs = int(out1_shape[1]) if isinstance(out1_shape[1], int) else 32
        channels = int(out0_shape[1])
        self.num_classes = channels - 4 - self.num_mask_coeffs

        meta_map = self.session.get_modelmeta().custom_metadata_map
        self.names = _parse_names_metadata(meta_map, self.num_classes)

    def predict(
        self,
        img_bgr: np.ndarray,
        conf: float = 0.25,
        iou: float = 0.45,
        max_det: int = 100,
    ) -> SegPrediction:
        orig_h, orig_w = img_bgr.shape[:2]

        # 1) Preprocess
        padded, scale, pad_left, pad_top = _letterbox(img_bgr, self.imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) * (1.0 / 255.0)
        blob = blob[None, ...]

        # 2) Forward pass
        out0, out1 = self.session.run(None, {self.input_name: blob})
        preds = out0[0].T  # shape (N, 4 + C + 32)
        protos = out1[0]   # shape (32, proto_h, proto_w)

        # 3) Confidence filter
        cls_scores = preds[:, 4 : 4 + self.num_classes]
        class_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(preds)), class_ids]
        keep = scores >= conf
        if not np.any(keep):
            return SegPrediction(
                boxes_xyxy=np.zeros((0, 4), dtype=np.float32),
                scores=np.zeros((0,), dtype=np.float32),
                class_ids=np.zeros((0,), dtype=np.int32),
                masks=[],
                names=self.names,
            )

        preds = preds[keep]
        scores = scores[keep].astype(np.float32)
        class_ids = class_ids[keep].astype(np.int32)

        # Convert cx, cy, w, h -> x1, y1, x2, y2 in letterbox coords
        boxes_xywh = preds[:, :4]
        x1 = boxes_xywh[:, 0] - boxes_xywh[:, 2] * 0.5
        y1 = boxes_xywh[:, 1] - boxes_xywh[:, 3] * 0.5
        x2 = boxes_xywh[:, 0] + boxes_xywh[:, 2] * 0.5
        y2 = boxes_xywh[:, 1] + boxes_xywh[:, 3] * 0.5
        boxes_lb = np.stack([x1, y1, x2, y2], axis=1)
        mask_coeffs = preds[:, 4 + self.num_classes :]

        # Class-aware NMS via coordinate offset (matches Ultralytics agnostic=False)
        max_wh = 7680.0
        offsets = class_ids.astype(np.float32) * max_wh
        nms_boxes = np.stack(
            [x1 + offsets, y1 + offsets, boxes_xywh[:, 2], boxes_xywh[:, 3]], axis=1
        ).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), score_threshold=conf, nms_threshold=iou)
        if len(indices) == 0:
            return SegPrediction(
                boxes_xyxy=np.zeros((0, 4), dtype=np.float32),
                scores=np.zeros((0,), dtype=np.float32),
                class_ids=np.zeros((0,), dtype=np.int32),
                masks=[],
                names=self.names,
            )

        sel = np.array(indices).reshape(-1)[:max_det]
        boxes_lb = boxes_lb[sel]
        scores = scores[sel]
        class_ids = class_ids[sel]
        mask_coeffs = mask_coeffs[sel]

        # Scale boxes back to original image coordinates
        boxes_orig = boxes_lb.copy()
        boxes_orig[:, [0, 2]] = np.clip((boxes_orig[:, [0, 2]] - pad_left) / scale, 0, orig_w)
        boxes_orig[:, [1, 3]] = np.clip((boxes_orig[:, [1, 3]] - pad_top) / scale, 0, orig_h)

        # 4) Decode segmentation masks from prototypes
        proto_c, proto_h, proto_w = protos.shape
        # (K, 32) @ (32, proto_h*proto_w) -> (K, proto_h, proto_w)
        raw_masks = mask_coeffs @ protos.reshape(proto_c, -1)
        raw_masks = 1.0 / (1.0 + np.exp(-np.clip(raw_masks, -30.0, 30.0)))
        raw_masks = raw_masks.reshape(-1, proto_h, proto_w)

        # Compute unpadded region in prototype space
        sx = proto_w / float(self.imgsz)
        sy = proto_h / float(self.imgsz)
        px1 = max(0, int(round(pad_left * sx)))
        py1 = max(0, int(round(pad_top * sy)))
        px2 = min(proto_w, int(round((self.imgsz - pad_left) * sx)))
        py2 = min(proto_h, int(round((self.imgsz - pad_top) * sy)))

        final_masks: list[np.ndarray] = []
        for idx in range(len(sel)):
            cropped_proto = raw_masks[idx, py1:py2, px1:px2]
            if cropped_proto.size == 0:
                final_masks.append(np.zeros((orig_h, orig_w), dtype=bool))
                continue
            resized_mask = cv2.resize(
                cropped_proto.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
            )
            bin_mask = resized_mask > 0.5
            # Zero out mask pixels outside the predicted bounding box (matches Ultralytics crop_mask)
            bx1, by1, bx2, by2 = boxes_orig[idx]
            ix1, iy1 = max(0, int(np.floor(bx1))), max(0, int(np.floor(by1)))
            ix2, iy2 = min(orig_w, int(np.ceil(bx2))), min(orig_h, int(np.ceil(by2)))
            clipped = np.zeros((orig_h, orig_w), dtype=bool)
            if ix2 > ix1 and iy2 > iy1:
                clipped[iy1:iy2, ix1:ix2] = bin_mask[iy1:iy2, ix1:ix2]
            final_masks.append(clipped)

        return SegPrediction(
            boxes_xyxy=boxes_orig.astype(np.float32),
            scores=scores,
            class_ids=class_ids,
            masks=final_masks,
            names=self.names,
        )


def draw_seg_overlay(img_bgr: np.ndarray, pred: SegPrediction, alpha: float = 0.42) -> np.ndarray:
    """Render semi-transparent segmentation masks, bounding boxes, and labels."""
    vis = img_bgr.copy()
    overlay = img_bgr.copy()

    for idx in range(len(pred.scores)):
        cls_id = int(pred.class_ids[idx])
        color = _PALETTE_BGR[cls_id % len(_PALETTE_BGR)]
        mask = pred.masks[idx]
        if mask is not None and mask.any():
            overlay[mask] = color

    cv2.addWeighted(overlay, alpha, vis, 1.0 - alpha, 0, vis)

    for idx in range(len(pred.scores)):
        cls_id = int(pred.class_ids[idx])
        color = _PALETTE_BGR[cls_id % len(_PALETTE_BGR)]
        x1, y1, x2, y2 = [int(round(v)) for v in pred.boxes_xyxy[idx]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"{pred.names.get(cls_id, str(cls_id))} {float(pred.scores[idx]):.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty1 = max(0, y1 - th - 8)
        cv2.rectangle(vis, (x1, ty1), (x1 + tw + 8, ty1 + th + 8), color, -1)
        cv2.putText(
            vis,
            label,
            (x1 + 4, ty1 + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return vis
