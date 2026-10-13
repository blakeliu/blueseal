"""Common utility functions for dataset resolution, calibration generation, and visualization."""

import glob
import hashlib
import random
from pathlib import Path

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Distinct palette for defect classes (BGR format for OpenCV)
CLASS_COLORS = {
    0: (0, 165, 255),  # Foreign matter: Amber / Orange
    1: (0, 0, 230),  # Scratch: Red / Crimson
    2: (220, 180, 0),  # Bubble: Cyan / Sky Blue
    3: (180, 50, 150),  # Sag: Violet / Purple
}


def resolve_dataset(
    data_path: str | Path,
    project_root: Path = PROJECT_ROOT,
) -> tuple[Path, dict]:
    """Resolve and validate a dataset YAML file, returning a sanitized absolute-path YAML.

    Args:
        data_path: Path to dataset YAML file or folder containing data.yaml.
        project_root: Repository root directory.

    Returns:
        Tuple of (path_to_normalized_yaml, loaded_dict)
    """
    path = Path(data_path).expanduser()
    if not path.is_absolute():
        candidates = [project_root / path, path]
        path = next((p for p in candidates if p.exists()), project_root / path)

    if path.is_dir():
        candidates = [path / name for name in ("data.yaml", "dataset.yaml")]
        found = next((p for p in candidates if p.is_file()), None)
        if not found:
            raise FileNotFoundError(f"No data.yaml found in directory: {path}")
        path = found

    if not path.is_file():
        raise FileNotFoundError(f"Dataset configuration file not found: {path}")

    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML content in {path}")

    if not data.get("train") or not data.get("val"):
        raise ValueError(f"{path}: Must specify nonempty 'train' and 'val' splits")

    if not data.get("names"):
        raise ValueError(f"{path}: Dataset must define 'names' dictionary or list")

    # Resolve dataset root path
    raw_root = Path(data.get("path") or ".").expanduser()
    if raw_root.is_absolute():
        dataset_root = raw_root
    else:
        # Check relative to yaml directory first, then relative to project_root
        candidate1 = (path.parent / raw_root).resolve()
        candidate2 = (project_root / raw_root).resolve()
        if candidate1.exists():
            dataset_root = candidate1
        elif candidate2.exists():
            dataset_root = candidate2
        else:
            dataset_root = candidate1

    # Check images directories
    train_dir = dataset_root / data["train"]
    val_dir = dataset_root / data["val"]

    # In case path was specified as "." and train/val were relative to YAML parent
    if (not train_dir.exists() or not val_dir.exists()) and (path.parent / data["train"]).exists():
        dataset_root = path.parent.resolve()

    data["path"] = str(dataset_root.resolve())

    # Generate a cached normalized yaml to ensure absolute portability
    content = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:10]
    cached_yaml = project_root / "runs/det/_datasets" / f"{path.stem}_{digest}.yaml"
    cached_yaml.parent.mkdir(parents=True, exist_ok=True)
    cached_yaml.write_text(content, encoding="utf-8")

    return cached_yaml, data


def generate_calibration_dataset(
    images_source: str | Path | list[str],
    output_path: str | Path,
    num_samples: int = 100,
    seed: int = 42,
) -> Path:
    """Generate a dataset.txt file listing image paths for RKNN INT8 quantization calibration.

    Args:
        images_source: Directory containing calibration images, or list of image paths.
        output_path: Path where the dataset.txt calibration file will be saved.
        num_samples: Number of image samples to use (default: 100).
        seed: Random seed for deterministic image selection.

    Returns:
        Path to the generated calibration file.
    """
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    image_paths: list[str] = []
    if isinstance(images_source, (list, tuple)):
        image_paths = [str(Path(p).resolve()) for p in images_source if Path(p).is_file()]
    else:
        src = Path(images_source).expanduser().resolve()
        if src.is_file() and src.suffix.lower() == ".txt":
            # Already a file list
            return src
        elif src.is_dir():
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.PNG"):
                image_paths.extend(glob.glob(str(src / "**" / ext), recursive=True))

    if not image_paths:
        raise ValueError(f"No calibration images found in: {images_source}")

    image_paths = sorted(set(image_paths))
    rng = random.Random(seed)
    rng.shuffle(image_paths)

    selected = image_paths[:num_samples]
    with output_path.open("w", encoding="utf-8") as f:
        for p in selected:
            f.write(f"{p}\n")

    return output_path


def letterbox(
    img: np.ndarray,
    new_shape: tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
    auto: bool = False,
    scale_fill: bool = False,
    scaleup: bool = True,
    stride: int = 32,
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad image while meeting stride constraints for YOLO model inference."""
    shape = img.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:
        r = min(r, 1.0)

    # Compute padding
    new_unpad = round(shape[1] * r), round(shape[0] * r)
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    elif scale_fill:
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])

    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (dw, dh)


def draw_detections(
    image: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    class_names: dict[int, str],
    conf_thresh: float = 0.25,
) -> np.ndarray:
    """Render bounding boxes, label tags, and confidence scores onto an image.

    Args:
        image: BGR input image (numpy array).
        boxes: Array of bounding boxes [N, 4] in xyxy format.
        scores: Confidence scores [N].
        class_ids: Class IDs [N].
        class_names: Mapping from class ID to class name.
        conf_thresh: Minimum confidence to draw.

    Returns:
        Annotated BGR image.
    """
    annotated = image.copy()
    h, w = annotated.shape[:2]

    for box, score, cid in zip(boxes, scores, class_ids):
        if score < conf_thresh:
            continue

        cid = int(cid)
        x1, y1, x2, y2 = [int(v) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        color = CLASS_COLORS.get(cid, (0, 255, 0))
        label_text = f"{class_names.get(cid, str(cid))} {score:.2f}"

        # Draw bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness=2)

        # Label background pill
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1
        (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, font_thickness)
        ty1 = max(0, y1 - th - baseline - 4)
        ty2 = y1

        cv2.rectangle(
            annotated,
            (x1, ty1),
            (x1 + tw + 6, ty2),
            color,
            thickness=-1,
        )
        cv2.putText(
            annotated,
            label_text,
            (x1 + 3, ty2 - baseline),
            font,
            font_scale,
            (255, 255, 255),
            thickness=font_thickness,
            lineType=cv2.LINE_AA,
        )

    return annotated
