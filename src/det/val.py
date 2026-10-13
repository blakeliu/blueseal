"""Evaluation and validation script for YOLO26 defect detection model."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.det.utils import resolve_dataset


def evaluate_detector(
    weights: str | Path = "runs/det/yolo26s_airesq/weights/best.pt",
    data: str | Path = "data/AIResQ_crop/data.yaml",
    split: str = "val",
    batch: int = 16,
    imgsz: int = 640,
    conf: float = 0.001,
    iou: float = 0.6,
    device: str = "0",
    project: str = "runs/det",
    name: str = "val_airesq",
    save_json: bool = False,
    plots: bool = True,
) -> dict[str, Any]:
    """Evaluate YOLO26 model performance on validation or test dataset split.

    Args:
        weights: Path to trained checkpoint weights (.pt).
        data: Path to dataset YAML configuration or folder containing data.yaml.
        split: Dataset split to evaluate on ('val' or 'test').
        batch: Validation batch size.
        imgsz: Image resolution.
        conf: Object confidence threshold for evaluation.
        iou: NMS IoU threshold.
        device: Hardware device ('0', 'cpu').
        project: Directory to save evaluation outputs.
        name: Name for validation output directory.
        save_json: Save predictions to COCO JSON format.
        plots: Generate evaluation curve plots and confusion matrices.

    Returns:
        Dictionary containing overall and per-class evaluation metrics.
    """
    weights_path = Path(weights).expanduser()
    if not weights_path.is_absolute():
        candidates = [PROJECT_ROOT / weights_path, weights_path]
        weights_path = next((p for p in candidates if p.is_file()), weights_path)

    if not weights_path.is_file():
        # Fallback to local pretrained weights if best.pt not found
        fallback = PROJECT_ROOT / "weights/yolo26s.pt"
        if fallback.is_file():
            print(
                f"[Warning] Specified weights '{weights}' not found. Falling back to '{fallback}'"
            )
            weights_path = fallback
        else:
            raise FileNotFoundError(f"Model checkpoint not found: {weights}")

    resolved_yaml, dataset_info = resolve_dataset(data, project_root=PROJECT_ROOT)

    print("=" * 65)
    print("📊 Evaluating YOLO26 Model")
    print(f"  - Weights:      {weights_path}")
    print(f"  - Dataset YAML: {resolved_yaml}")
    print(f"  - Split:        {split}")
    print(f"  - Image Size:   {imgsz}")
    print(f"  - Confidence:   {conf}")
    print(f"  - IoU Thresh:   {iou}")
    print(f"  - Device:       {device}")
    print("=" * 65)

    model = YOLO(str(weights_path))

    project_dir = Path(project).expanduser()
    if not project_dir.is_absolute():
        project_dir = (PROJECT_ROOT / project_dir).resolve()

    metrics = model.val(
        data=str(resolved_yaml),
        split=split,
        batch=batch,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        project=str(project_dir),
        name=name,
        save_json=save_json,
        plots=plots,
        verbose=True,
    )

    # Extract metrics summary
    box = metrics.box
    class_names = dataset_info.get("names", {})
    if isinstance(class_names, list):
        class_names = {i: name for i, name in enumerate(class_names)}

    summary = {
        "weights": str(weights_path),
        "split": split,
        "precision": float(box.mp),
        "recall": float(box.mr),
        "mAP50": float(box.map50),
        "mAP50-95": float(box.map),
        "per_class": {},
    }

    print("\n" + "=" * 65)
    print(
        f"{'Class':<20} {'Images':<8} {'Precision':<12} {'Recall':<10} {'mAP50':<10} {'mAP50-95':<10}"
    )
    print("-" * 65)
    print(
        f"{'all':<20} {'-':<8} {box.mp:<12.4f} {box.mr:<10.4f} {box.map50:<10.4f} {box.map:<10.4f}"
    )

    if hasattr(box, "maps") and len(box.maps) > 0:
        for idx, (p, r, ap50, ap) in enumerate(zip(box.p, box.r, box.ap50, box.ap)):
            cname = class_names.get(idx, f"Class {idx}")
            summary["per_class"][cname] = {
                "precision": float(p),
                "recall": float(r),
                "mAP50": float(ap50),
                "mAP50-95": float(ap),
            }
            print(f"{cname:<20} {'-':<8} {p:<12.4f} {r:<10.4f} {ap50:<10.4f} {ap:<10.4f}")
    print("=" * 65)

    save_dir = (
        Path(metrics.save_dir) if hasattr(metrics, "save_dir") else PROJECT_ROOT / project / name
    )
    metrics_json = save_dir / "metrics_summary.json"
    metrics_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Metrics saved to: {metrics_json}")

    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate YOLO26 Defect Detection")
    parser.add_argument(
        "--weights",
        type=str,
        default="runs/det/yolo26s_airesq/weights/best.pt",
        help="Path to trained weights .pt",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/AIResQ_crop/data.yaml",
        help="Path to dataset YAML file",
    )
    parser.add_argument(
        "--split", type=str, default="val", choices=["val", "test"], help="Dataset split"
    )
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution")
    parser.add_argument("--conf", type=float, default=0.001, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.6, help="NMS IoU threshold")
    parser.add_argument("--device", type=str, default="0", help="Hardware device ('0', 'cpu')")
    parser.add_argument("--project", type=str, default="runs/det", help="Output project directory")
    parser.add_argument("--name", type=str, default="val_airesq", help="Run directory name")
    parser.add_argument("--save_json", action="store_true", help="Save predictions to JSON")
    parser.add_argument("--no_plots", action="store_true", help="Do not generate curve plots")
    return parser.parse_args()


def main():
    args = parse_args()
    evaluate_detector(
        weights=args.weights,
        data=args.data,
        split=args.split,
        batch=args.batch,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        project=args.project,
        name=args.name,
        save_json=args.save_json,
        plots=not args.no_plots,
    )


if __name__ == "__main__":
    main()
