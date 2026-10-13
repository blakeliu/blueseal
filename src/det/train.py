"""Training script for YOLO26 defect detection on furniture paint defect dataset."""

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.det.utils import resolve_dataset


def train_detector(
    data: str | Path = "data/AIResQ_crop/data.yaml",
    model: str | Path = "weights/yolo26s.pt",
    epochs: int = 50,
    batch: int = 16,
    imgsz: int = 640,
    device: str = "0",
    workers: int = 8,
    project: str = "runs/det",
    name: str = "yolo26s_airesq",
    optimizer: str = "auto",
    lr0: float = 0.01,
    lrf: float = 0.01,
    patience: int = 30,
    save_period: int = 10,
    pretrained: bool = True,
    resume: bool = False,
    exist_ok: bool = False,
    cache: bool | str = False,
    extra_train_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train YOLO26 model on the specified dataset.

    Args:
        data: Path to dataset YAML configuration or folder containing data.yaml.
        model: Pretrained weights (.pt) or model architecture (.yaml).
        epochs: Number of training epochs.
        batch: Batch size (or -1 for auto-batch).
        imgsz: Image resolution size.
        device: Device ID (e.g., '0', 'cpu', '0,1').
        workers: DataLoader worker threads.
        project: Directory where training outputs and logs will be saved.
        name: Subdirectory name for this training run.
        optimizer: Optimizer type ('auto', 'AdamW', 'SGD').
        lr0: Initial learning rate.
        lrf: Final learning rate factor.
        patience: Early stopping patience epochs.
        save_period: Save checkpoint every N epochs (-1 to disable).
        pretrained: Whether to initialize with pretrained weights.
        resume: Resume from last checkpoint if True.
        exist_ok: Overwrite output directory if it exists.
        cache: Cache images in memory ('ram') or on disk ('disk').
        extra_train_kwargs: Additional parameters passed to Ultralytics train().

    Returns:
        Dictionary containing training summary and best weights path.
    """
    resolved_yaml, dataset_info = resolve_dataset(data, project_root=PROJECT_ROOT)
    print("=" * 65)
    print("🚀 Initializing YOLO26 Training")
    print(f"  - Dataset YAML: {resolved_yaml}")
    print(
        f"  - Classes ({dataset_info.get('nc', len(dataset_info.get('names', {})))}): {dataset_info.get('names')}"
    )
    print(f"  - Base Model:   {model}")
    print(f"  - Epochs:       {epochs}")
    print(f"  - Batch Size:   {batch}")
    print(f"  - Image Size:   {imgsz}")
    print(f"  - Device:       {device}")
    print(f"  - Project/Name: {project}/{name}")
    print("=" * 65)

    # Check local pretrained weights fallback
    model_path = Path(model)
    if not model_path.is_absolute():
        local_cand = PROJECT_ROOT / model_path
        if local_cand.is_file():
            model = str(local_cand)

    yolo = YOLO(str(model))

    # Ensure project directory is absolute
    project_dir = Path(project).expanduser()
    if not project_dir.is_absolute():
        project_dir = (PROJECT_ROOT / project_dir).resolve()

    train_args = {
        "data": str(resolved_yaml),
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "device": device,
        "workers": workers,
        "project": str(project_dir),
        "name": name,
        "optimizer": optimizer,
        "lr0": lr0,
        "lrf": lrf,
        "patience": patience,
        "save_period": save_period,
        "pretrained": pretrained,
        "resume": resume,
        "exist_ok": exist_ok,
        "cache": cache,
        "val": True,
        "plots": True,
        "verbose": True,
    }

    if extra_train_kwargs:
        train_args.update(extra_train_kwargs)

    results = yolo.train(**train_args)

    save_dir = (
        Path(results.save_dir) if hasattr(results, "save_dir") else PROJECT_ROOT / project / name
    )
    best_weights = save_dir / "weights/best.pt"
    last_weights = save_dir / "weights/last.pt"

    print("\n" + "=" * 65)
    print(" Training Completed Successfully!")
    print(f"  - Run directory: {save_dir}")
    print(f"  - Best weights:  {best_weights} (exists: {best_weights.exists()})")
    print(f"  - Last weights:  {last_weights} (exists: {last_weights.exists()})")
    print("=" * 65)

    return {
        "save_dir": str(save_dir),
        "best_weights": str(best_weights),
        "last_weights": str(last_weights),
        "results": results,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO26 for Defect Detection")
    parser.add_argument(
        "--data",
        type=str,
        default="data/AIResQ_crop/data.yaml",
        help="Path to dataset YAML file or directory",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="weights/yolo26s.pt",
        help="Model checkpoint or model config YAML (e.g., weights/yolo26s.pt, yolo26s.pt, yolo26n.pt)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML configuration file with training hyperparameters",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Total training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (-1 for auto)")
    parser.add_argument("--imgsz", type=int, default=640, help="Train image size (e.g. 640)")
    parser.add_argument(
        "--device", type=str, default="0", help="CUDA device '0', '1', '0,1', or 'cpu'"
    )
    parser.add_argument("--workers", type=int, default=8, help="DataLoader workers")
    parser.add_argument("--project", type=str, default="runs/det", help="Output project directory")
    parser.add_argument("--name", type=str, default="yolo26s_airesq", help="Experiment name")
    parser.add_argument(
        "--optimizer", type=str, default="auto", choices=["auto", "AdamW", "SGD", "Adam"]
    )
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final learning rate factor")
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience")
    parser.add_argument("--save_period", type=int, default=10, help="Save checkpoint frequency")
    parser.add_argument("--resume", action="store_true", help="Resume training from last.pt")
    parser.add_argument(
        "--exist_ok", action="store_true", help="Allow overwrite of existing run dir"
    )
    parser.add_argument(
        "--cache",
        type=str,
        default="false",
        choices=["false", "ram", "disk"],
        help="Dataset caching",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    extra_kwargs = {}
    cli_keys = {arg.lstrip("-").split("=")[0] for arg in sys.argv[1:] if arg.startswith("--")}

    if args.config:
        cfg_path = Path(args.config).expanduser()
        if cfg_path.is_file():
            with cfg_path.open(encoding="utf-8") as f:
                extra_kwargs = yaml.safe_load(f) or {}

    # Extract top-level known parameters from extra_kwargs if not explicitly in CLI
    data_val = args.data if "data" in cli_keys else extra_kwargs.pop("data", args.data)
    model_val = args.model if "model" in cli_keys else extra_kwargs.pop("model", args.model)
    epochs_val = args.epochs if "epochs" in cli_keys else extra_kwargs.pop("epochs", args.epochs)
    batch_val = args.batch if "batch" in cli_keys else extra_kwargs.pop("batch", args.batch)
    imgsz_val = args.imgsz if "imgsz" in cli_keys else extra_kwargs.pop("imgsz", args.imgsz)
    device_val = str(
        args.device if "device" in cli_keys else extra_kwargs.pop("device", args.device)
    )
    workers_val = (
        args.workers if "workers" in cli_keys else extra_kwargs.pop("workers", args.workers)
    )
    project_val = (
        args.project if "project" in cli_keys else extra_kwargs.pop("project", args.project)
    )
    name_val = args.name if "name" in cli_keys else extra_kwargs.pop("name", args.name)
    optimizer_val = (
        args.optimizer if "optimizer" in cli_keys else extra_kwargs.pop("optimizer", args.optimizer)
    )
    lr0_val = args.lr0 if "lr0" in cli_keys else extra_kwargs.pop("lr0", args.lr0)
    lrf_val = args.lrf if "lrf" in cli_keys else extra_kwargs.pop("lrf", args.lrf)
    patience_val = (
        args.patience if "patience" in cli_keys else extra_kwargs.pop("patience", args.patience)
    )
    save_period_val = (
        args.save_period
        if "save_period" in cli_keys
        else extra_kwargs.pop("save_period", args.save_period)
    )

    # Clean up any leftover top-level keys in extra_kwargs
    for k in [
        "data",
        "model",
        "epochs",
        "batch",
        "imgsz",
        "device",
        "workers",
        "project",
        "name",
        "optimizer",
        "lr0",
        "lrf",
        "patience",
        "save_period",
        "resume",
        "cache",
    ]:
        extra_kwargs.pop(k, None)

    cache_val = False if args.cache.lower() == "false" else args.cache.lower()

    train_detector(
        data=data_val,
        model=model_val,
        epochs=epochs_val,
        batch=batch_val,
        imgsz=imgsz_val,
        device=device_val,
        workers=workers_val,
        project=project_val,
        name=name_val,
        optimizer=optimizer_val,
        lr0=lr0_val,
        lrf=lrf_val,
        patience=patience_val,
        save_period=save_period_val,
        resume=args.resume,
        exist_ok=args.exist_ok,
        cache=cache_val,
        extra_train_kwargs=extra_kwargs,
    )


if __name__ == "__main__":
    main()
