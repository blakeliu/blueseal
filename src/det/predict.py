"""Inference and prediction pipeline supporting PyTorch (.pt), ONNX (.onnx), and RKNN (.rknn)."""

import argparse
import glob
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.det.utils import draw_detections, letterbox, resolve_dataset

DEFAULT_CLASS_NAMES = {
    0: "person",
}


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> list[int]:
    """Standard non-maximum suppression (NMS) in pure numpy."""
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds + 1]

    return keep


class BaseInferenceEngine:
    def __init__(self, model_path: Path, class_names: dict[int, str], imgsz: int = 640):
        self.model_path = model_path
        self.class_names = class_names
        self.imgsz = imgsz

    def predict_image(
        self, img_bgr: np.ndarray, conf_thresh: float = 0.25, iou_thresh: float = 0.45
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Returns (boxes_xyxy, scores, class_ids, inference_time_ms)."""
        raise NotImplementedError

    def predict_image_patched(
        self,
        img_bgr: np.ndarray,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
        patch_shape: tuple[int, int] = (640, 640),
        patch_overlap: tuple[int, int] = (64, 64),
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Sliding-window patched inference for high-resolution images."""
        h_img, w_img = img_bgr.shape[:2]
        crop_w, crop_h = patch_shape
        overlap_w, overlap_h = patch_overlap
        y_stride = max(crop_h - overlap_h, 1)
        x_stride = max(crop_w - overlap_w, 1)
        y_steps = max(h_img - crop_h + y_stride - 1, 0) // y_stride + 1
        x_steps = max(w_img - crop_w + x_stride - 1, 0) // x_stride + 1

        all_boxes, all_scores, all_classes = [], [], []
        t0 = time.perf_counter()
        for y_idx in range(y_steps):
            for x_idx in range(x_steps):
                y1 = y_idx * y_stride
                x1 = x_idx * x_stride
                y2 = min(y1 + crop_h - 1, h_img - 1)
                x2 = min(x1 + crop_w - 1, w_img - 1)
                y1 = max(y2 - crop_h + 1, 0)
                x1 = max(x2 - crop_w + 1, 0)
                crop_img = img_bgr[y1 : y2 + 1, x1 : x2 + 1]
                b, s, c, _ = self.predict_image(
                    crop_img, conf_thresh=conf_thresh, iou_thresh=iou_thresh
                )
                if len(b) > 0:
                    b_adj = b.copy()
                    b_adj[:, [0, 2]] += x1
                    b_adj[:, [1, 3]] += y1
                    all_boxes.append(b_adj)
                    all_scores.append(s)
                    all_classes.append(c)

        infer_time = (time.perf_counter() - t0) * 1000.0
        if not all_boxes:
            return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int), infer_time

        cat_boxes = np.concatenate(all_boxes, axis=0)
        cat_scores = np.concatenate(all_scores, axis=0)
        cat_classes = np.concatenate(all_classes, axis=0)

        keep_indices = []
        for cid in np.unique(cat_classes):
            mask = cat_classes == cid
            keep = nms_boxes(cat_boxes[mask], cat_scores[mask], iou_thresh)
            keep_indices.extend(np.where(mask)[0][keep])

        if not keep_indices:
            return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int), infer_time

        keep_indices = np.array(keep_indices)
        return (
            cat_boxes[keep_indices],
            cat_scores[keep_indices],
            cat_classes[keep_indices],
            infer_time,
        )


class PyTorchEngine(BaseInferenceEngine):
    def __init__(
        self, model_path: Path, class_names: dict[int, str], imgsz: int = 640, device: str = "0"
    ):
        super().__init__(model_path, class_names, imgsz)
        from ultralytics import YOLO

        self.model = YOLO(str(model_path))
        self.device = device
        if hasattr(self.model, "names") and self.model.names:
            self.class_names = {int(k): v for k, v in self.model.names.items()}

    def predict_image(
        self, img_bgr: np.ndarray, conf_thresh: float = 0.25, iou_thresh: float = 0.45
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        t0 = time.perf_counter()
        results = self.model.predict(
            source=img_bgr,
            imgsz=self.imgsz,
            conf=conf_thresh,
            iou=iou_thresh,
            device=self.device,
            verbose=False,
        )
        infer_time = (time.perf_counter() - t0) * 1000.0

        r = results[0]
        boxes = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        class_ids = r.boxes.cls.cpu().numpy().astype(int)
        return boxes, scores, class_ids, infer_time

    def predict_image_patched(
        self,
        img_bgr: np.ndarray,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
        patch_shape: tuple[int, int] = (640, 640),
        patch_overlap: tuple[int, int] = (64, 64),
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Patched inference using pip patched_yolo_infer library."""
        try:
            import patched_yolo_infer as pyi
        except ImportError:
            print("[Warning] patched_yolo_infer not installed, using fallback patched inference.")
            return super().predict_image_patched(
                img_bgr,
                conf_thresh=conf_thresh,
                iou_thresh=iou_thresh,
                patch_shape=patch_shape,
                patch_overlap=patch_overlap,
            )

        t0 = time.perf_counter()
        crops = pyi.MakeCropsDetectThem(
            image=img_bgr,
            model=self.model,
            imgsz=self.imgsz,
            conf=conf_thresh,
            iou=iou_thresh,
            shape_x=patch_shape[0],
            shape_y=patch_shape[1],
            overlap_x=patch_overlap[0],
            overlap_y=patch_overlap[1],
            show_crops=False,
            show_processing_status=False,
        )
        combined = pyi.CombineDetections(
            crops,
            nms_threshold=iou_thresh,
            match_metric="IOS",
            class_agnostic_nms=False,
        )
        infer_time = (time.perf_counter() - t0) * 1000.0

        if combined.filtered_boxes:
            boxes = np.array(combined.filtered_boxes, dtype=np.float32)
            scores = np.array(combined.filtered_confidences, dtype=np.float32)
            class_ids = np.array(combined.filtered_classes_id, dtype=int)
        else:
            boxes = np.empty((0, 4), dtype=np.float32)
            scores = np.empty((0,), dtype=np.float32)
            class_ids = np.empty((0,), dtype=int)

        return boxes, scores, class_ids, infer_time


class ONNXEngine(BaseInferenceEngine):
    def __init__(
        self, model_path: Path, class_names: dict[int, str], imgsz: int = 640, device: str = "0"
    ):
        super().__init__(model_path, class_names, imgsz)
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        if device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")

        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def predict_image(
        self, img_bgr: np.ndarray, conf_thresh: float = 0.25, iou_thresh: float = 0.45
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        h_orig, w_orig = img_bgr.shape[:2]
        padded, r, (dw, dh) = letterbox(img_bgr, (self.imgsz, self.imgsz), auto=False)

        # BGR -> RGB, HWC -> CHW, [0, 1]
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = rgb.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]

        t0 = time.perf_counter()
        outputs = self.session.run(self.output_names, {self.input_name: tensor})
        infer_time = (time.perf_counter() - t0) * 1000.0

        raw = outputs[0]  # shape [1, 4+nc, anchors] or [1, anchors, 4+nc]
        if raw.ndim == 3 and raw.shape[1] < raw.shape[2]:
            raw = np.transpose(raw, (0, 2, 1))
        preds = raw[0]  # [anchors, 4+nc]

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        max_scores = np.max(class_scores, axis=1)
        max_classes = np.argmax(class_scores, axis=1)

        mask = max_scores >= conf_thresh
        if not np.any(mask):
            return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int), infer_time

        filt_boxes = boxes_xywh[mask]
        filt_scores = max_scores[mask]
        filt_classes = max_classes[mask]

        # Convert xywh to xyxy
        x1 = filt_boxes[:, 0] - filt_boxes[:, 2] / 2
        y1 = filt_boxes[:, 1] - filt_boxes[:, 3] / 2
        x2 = filt_boxes[:, 0] + filt_boxes[:, 2] / 2
        y2 = filt_boxes[:, 1] + filt_boxes[:, 3] / 2

        # Invert letterbox padding
        x1 = (x1 - dw) / r
        y1 = (y1 - dh) / r
        x2 = (x2 - dw) / r
        y2 = (y2 - dh) / r

        x1 = np.clip(x1, 0, w_orig)
        y1 = np.clip(y1, 0, h_orig)
        x2 = np.clip(x2, 0, w_orig)
        y2 = np.clip(y2, 0, h_orig)

        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

        # NMS per class
        keep_indices = []
        for cid in np.unique(filt_classes):
            c_mask = np.where(filt_classes == cid)[0]
            c_keep = nms_boxes(boxes_xyxy[c_mask], filt_scores[c_mask], iou_thresh)
            keep_indices.extend(c_mask[c_keep])

        if not keep_indices:
            return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int), infer_time

        keep_indices = np.array(keep_indices)
        return (
            boxes_xyxy[keep_indices],
            filt_scores[keep_indices],
            filt_classes[keep_indices],
            infer_time,
        )


class RKNNInferenceEngine(BaseInferenceEngine):
    def __init__(
        self,
        model_path: Path,
        class_names: dict[int, str],
        imgsz: int = 640,
        target: str | None = None,
        device_id: str | None = None,
    ):
        super().__init__(model_path, class_names, imgsz)
        from rknn.api import RKNN

        self.rknn = RKNN(verbose=False)
        print(f"Loading RKNN model for inference: {model_path}")
        ret = self.rknn.load_rknn(str(model_path))
        if ret != 0:
            raise RuntimeError(f"Failed to load RKNN model from {model_path}")

        # Initialize board runtime or simulation
        init_kwargs = {}
        if target:
            init_kwargs["target"] = target
        if device_id:
            init_kwargs["device_id"] = device_id

        try:
            ret = self.rknn.init_runtime(**init_kwargs)
            if ret != 0:
                raise RuntimeError(f"rknn.init_runtime returned error code {ret}")
        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize RKNN runtime: {e}\n"
                "[Note] Exported .rknn models run directly on Rockchip ARM64 hardware or connected ADB boards (specify --target rk3588).\n"
                "On PC (x86_64), please use --weights model/onnx/yolo26s.onnx or PyTorch .pt for local inference."
            ) from e

    def __del__(self):
        if hasattr(self, "rknn"):
            self.rknn.release()

    def predict_image(
        self, img_bgr: np.ndarray, conf_thresh: float = 0.25, iou_thresh: float = 0.45
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        h_orig, w_orig = img_bgr.shape[:2]
        padded, r, (dw, dh) = letterbox(img_bgr, (self.imgsz, self.imgsz), auto=False)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = rgb[None, ...]

        t0 = time.perf_counter()
        outputs = self.rknn.inference(inputs=[tensor])
        infer_time = (time.perf_counter() - t0) * 1000.0

        if len(outputs) == 2:
            # Dual outputs following official rknn_model_zoo/examples/yolo26:
            # Output A: (1, 4, 8400) [xyxy pixel boxes]
            # Output B: (1, num_classes, 8400) [sigmoid class scores]
            if outputs[0].shape[1] == 4:
                boxes_t, scores_t = outputs[0], outputs[1]
            else:
                boxes_t, scores_t = outputs[1], outputs[0]

            if boxes_t.ndim == 3:
                boxes_t = boxes_t[0]
            if scores_t.ndim == 3:
                scores_t = scores_t[0]

            boxes_arr = boxes_t.T
            scores_arr = scores_t.T
            max_scores = np.max(scores_arr, axis=1)
            max_classes = np.argmax(scores_arr, axis=1)

            mask = max_scores >= conf_thresh
            if not np.any(mask):
                return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int), infer_time

            filt_boxes = boxes_arr[mask]
            filt_scores = max_scores[mask]
            filt_classes = max_classes[mask]

            cx = filt_boxes[:, 0]
            cy = filt_boxes[:, 1]
            w = filt_boxes[:, 2]
            h = filt_boxes[:, 3]

            x1 = (cx - w / 2.0 - dw) / r
            y1 = (cy - h / 2.0 - dh) / r
            x2 = (cx + w / 2.0 - dw) / r
            y2 = (cy + h / 2.0 - dh) / r

            x1 = np.clip(x1, 0, w_orig)
            y1 = np.clip(y1, 0, h_orig)
            x2 = np.clip(x2, 0, w_orig)
            y2 = np.clip(y2, 0, h_orig)
            boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

            # NMS per class
            keep_indices = []
            for cid in np.unique(filt_classes):
                c_mask = np.where(filt_classes == cid)[0]
                c_keep = nms_boxes(boxes_xyxy[c_mask], filt_scores[c_mask], iou_thresh)
                keep_indices.extend(c_mask[c_keep])

            if not keep_indices:
                return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int), infer_time

            keep_indices = np.array(keep_indices)
            order = np.argsort(filt_scores[keep_indices])[::-1][:300]
            final_keep = keep_indices[order]

            return (
                boxes_xyxy[final_keep],
                filt_scores[final_keep],
                filt_classes[final_keep],
                infer_time,
            )

        raw = outputs[0]
        if raw.ndim == 3 and raw.shape[1] < raw.shape[2]:
            raw = np.transpose(raw, (0, 2, 1))
        preds = raw[0]

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        max_scores = np.max(class_scores, axis=1)
        max_classes = np.argmax(class_scores, axis=1)

        mask = max_scores >= conf_thresh
        if not np.any(mask):
            return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int), infer_time

        filt_boxes = boxes_xywh[mask]
        filt_scores = max_scores[mask]
        filt_classes = max_classes[mask]

        x1 = (filt_boxes[:, 0] - filt_boxes[:, 2] / 2 - dw) / r
        y1 = (filt_boxes[:, 1] - filt_boxes[:, 3] / 2 - dh) / r
        x2 = (filt_boxes[:, 0] + filt_boxes[:, 2] / 2 - dw) / r
        y2 = (filt_boxes[:, 1] + filt_boxes[:, 3] / 2 - dh) / r

        x1 = np.clip(x1, 0, w_orig)
        y1 = np.clip(y1, 0, h_orig)
        x2 = np.clip(x2, 0, w_orig)
        y2 = np.clip(y2, 0, h_orig)

        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

        keep_indices = []
        for cid in np.unique(filt_classes):
            c_mask = np.where(filt_classes == cid)[0]
            c_keep = nms_boxes(boxes_xyxy[c_mask], filt_scores[c_mask], iou_thresh)
            keep_indices.extend(c_mask[c_keep])

        if not keep_indices:
            return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int), infer_time

        keep_indices = np.array(keep_indices)
        return (
            boxes_xyxy[keep_indices],
            filt_scores[keep_indices],
            filt_classes[keep_indices],
            infer_time,
        )


def predict_detector(
    source: str | Path = "data/AIResQ/images",
    weights: str | Path = "runs/det/yolo26s_airesq/weights/best.pt",
    data: str | Path | None = "data/AIResQ_crop/data.yaml",
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.45,
    patch: bool = False,
    patch_shape: tuple[int, int] = (640, 640),
    patch_overlap: tuple[int, int] = (64, 64),
    device: str = "0",
    target: str | None = None,
    device_id: str | None = None,
    save_dir: str | Path = "runs/det/predict",
    save_txt: bool = False,
    save_json: bool = True,
    max_images: int | None = None,
) -> dict[str, Any]:
    """Run defect detection inference on images using PT, ONNX, or RKNN backend.

    Args:
        source: Image path, directory, or pattern.
        weights: Model path (.pt, .onnx, or .rknn).
        data: Dataset YAML (to read class names).
        imgsz: Inference image size.
        conf: Confidence threshold.
        iou: NMS IoU threshold.
        patch: Whether to use patched/sliced inference for high-res images.
        patch_shape: (width, height) crop window size for patched inference.
        patch_overlap: (width, height) overlap size for patched inference.
        device: Device ID ('0', 'cpu').
        target: Optional Rockchip platform for connected board inference ('rk3588').
        device_id: Optional ADB device ID for connected hardware board.
        save_dir: Directory where annotated images will be saved.
        save_txt: Whether to save detection bounding boxes as txt files.
        save_json: Whether to save predictions to JSON.
        max_images: Maximum number of images to process (useful for quick demo).

    Returns:
        Summary dict containing defect statistics and output directory.
    """
    weights_path = Path(weights).expanduser()
    if not weights_path.is_absolute():
        candidates = [PROJECT_ROOT / weights_path, weights_path]
        weights_path = next((p for p in candidates if p.is_file()), weights_path)

    if not weights_path.is_file():
        # Fallback to local pretrained weights if best.pt not found
        fallback = PROJECT_ROOT / "weights/yolo26s.pt"
        if fallback.is_file():
            print(f"[Warning] '{weights}' not found, falling back to '{fallback}'")
            weights_path = fallback
        else:
            raise FileNotFoundError(f"Model file not found: {weights}")

    # Load class names
    class_names = DEFAULT_CLASS_NAMES.copy()
    if data:
        try:
            _, ds_info = resolve_dataset(data, project_root=PROJECT_ROOT)
            if "names" in ds_info:
                names = ds_info["names"]
                class_names = (
                    {int(k): v for k, v in names.items()}
                    if isinstance(names, dict)
                    else {i: v for i, v in enumerate(names)}
                )
        except Exception:
            pass

    # Initialize Engine
    ext = weights_path.suffix.lower()
    if ext == ".pt":
        engine = PyTorchEngine(weights_path, class_names, imgsz=imgsz, device=device)
    elif ext == ".onnx":
        engine = ONNXEngine(weights_path, class_names, imgsz=imgsz, device=device)
    elif ext == ".rknn":
        engine = RKNNInferenceEngine(
            weights_path, class_names, imgsz=imgsz, target=target, device_id=device_id
        )
    else:
        raise ValueError(f"Unsupported model extension: {ext} (expected .pt, .onnx, or .rknn)")

    # Collect source images
    source_path = Path(source).expanduser()
    if not source_path.is_absolute():
        source_path = PROJECT_ROOT / source_path

    if source_path.is_file():
        image_files = [source_path]
    elif source_path.is_dir():
        image_files = []
        for pattern in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.PNG"):
            image_files.extend(source_path.glob(f"**/{pattern}"))
        image_files = sorted(image_files)
    else:
        image_files = [Path(p) for p in glob.glob(str(source_path))]

    if not image_files:
        raise FileNotFoundError(f"No valid images found at: {source}")

    if max_images and max_images > 0:
        image_files = image_files[:max_images]

    out_dir = Path(save_dir).expanduser()
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("🔍 Running YOLO Defect Detection Inference")
    print(f"  - Backend:      {ext[1:].upper()} ({weights_path.name})")
    print(f"  - Images:       {len(image_files)}")
    print(f"  - Conf Thresh:  {conf}")
    print(f"  - Patch Mode:   {patch} (shape={patch_shape}, overlap={patch_overlap})")
    print(f"  - Output Dir:   {out_dir}")
    print("=" * 65)

    all_detections = []
    class_defect_counts = {name: 0 for name in class_names.values()}
    total_time_ms = 0.0

    for img_path in tqdm(image_files, desc="Detecting Defects"):
        im = cv2.imread(str(img_path))
        if im is None:
            continue

        if patch:
            boxes, scores, cids, infer_ms = engine.predict_image_patched(
                im,
                conf_thresh=conf,
                iou_thresh=iou,
                patch_shape=patch_shape,
                patch_overlap=patch_overlap,
            )
        else:
            boxes, scores, cids, infer_ms = engine.predict_image(
                im, conf_thresh=conf, iou_thresh=iou
            )
        total_time_ms += infer_ms

        # Render visualizations
        annotated = draw_detections(im, boxes, scores, cids, class_names, conf_thresh=conf)
        out_img_path = out_dir / img_path.name
        cv2.imwrite(str(out_img_path), annotated)

        img_record = {
            "image": img_path.name,
            "path": str(img_path),
            "inference_ms": round(infer_ms, 2),
            "detections": [],
        }

        # Save txt label
        txt_lines = []
        h, w = im.shape[:2]
        for box, score, cid in zip(boxes, scores, cids):
            cname = class_names.get(cid, str(cid))
            class_defect_counts[cname] = class_defect_counts.get(cname, 0) + 1

            img_record["detections"].append(
                {
                    "class_id": int(cid),
                    "class_name": cname,
                    "confidence": round(float(score), 4),
                    "box_xyxy": [round(float(v), 2) for v in box],
                }
            )

            if save_txt:
                # YOLO format: cls, x_center, y_center, width, height (normalized)
                xc = (box[0] + box[2]) / (2.0 * w)
                yc = (box[1] + box[3]) / (2.0 * h)
                bw = (box[2] - box[0]) / w
                bh = (box[3] - box[1]) / h
                txt_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} {score:.4f}")

        if save_txt and txt_lines:
            labels_dir = out_dir / "labels"
            labels_dir.mkdir(parents=True, exist_ok=True)
            txt_path = labels_dir / f"{img_path.stem}.txt"
            txt_path.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

        all_detections.append(img_record)

    avg_latency = total_time_ms / max(len(image_files), 1)
    summary = {
        "model": str(weights_path),
        "total_images": len(image_files),
        "avg_latency_ms": round(avg_latency, 2),
        "fps": round(1000.0 / avg_latency, 1) if avg_latency > 0 else 0,
        "defect_counts": class_defect_counts,
        "results": all_detections,
    }

    if save_json:
        json_path = out_dir / "predictions.json"
        json_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    print("\n" + "=" * 65)
    print(" Inference Summary:")
    print(f"  - Total Images:    {len(image_files)}")
    print(f"  - Avg Latency:     {avg_latency:.2f} ms ({summary['fps']} FPS)")
    print("  - Detected Defects Breakdown:")
    for cname, cnt in class_defect_counts.items():
        print(f"    • {cname:<18}: {cnt}")
    print(f"  - Visualizations:  {out_dir}")
    print("=" * 65)

    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Run YOLO Detection Inference")
    parser.add_argument(
        "--source",
        type=str,
        default="data/AIResQ/images",
        help="Path to image, image directory, or glob pattern",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="runs/det/yolo26s_airesq/weights/best.pt",
        help="Path to weights (.pt, .onnx, or .rknn)",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/AIResQ_crop/data.yaml",
        help="Dataset YAML to load class names",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image resolution")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument(
        "--patch",
        action="store_true",
        help="Enable patched inference via patched_yolo_infer for large images",
    )
    parser.add_argument(
        "--patch_shape",
        nargs=2,
        type=int,
        default=[640, 640],
        help="Patch size: width height",
    )
    parser.add_argument(
        "--patch_overlap",
        nargs=2,
        type=int,
        default=[64, 64],
        help="Patch overlap: width height",
    )
    parser.add_argument("--device", type=str, default="0", help="Device ('0', 'cpu')")
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="Target Rockchip platform for connected board ('rk3588')",
    )
    parser.add_argument(
        "--device_id",
        type=str,
        default=None,
        help="Optional ADB device ID for connected Rockchip board",
    )
    parser.add_argument("--save_dir", type=str, default="runs/det/predict", help="Output directory")
    parser.add_argument("--save_txt", action="store_true", help="Save detection labels in txt")
    parser.add_argument("--no_json", action="store_true", help="Do not save predictions json")
    parser.add_argument("--max_images", type=int, default=None, help="Max images to infer")
    return parser.parse_args()


def main():
    args = parse_args()
    predict_detector(
        source=args.source,
        weights=args.weights,
        data=args.data,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        patch=args.patch,
        patch_shape=tuple(args.patch_shape),
        patch_overlap=tuple(args.patch_overlap),
        device=args.device,
        target=args.target,
        device_id=args.device_id,
        save_dir=args.save_dir,
        save_txt=args.save_txt,
        save_json=not args.no_json,
        max_images=args.max_images,
    )


if __name__ == "__main__":
    main()
