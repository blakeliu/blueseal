"""Unified CLI entrypoint for BlueSeal YOLO26 Detection & RKNN Deployment Suite."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.det.convert_rknn import convert_onnx_to_rknn
from src.det.export_onnx import export_detector_onnx
from src.det.predict import predict_detector
from src.det.train import train_detector
from src.det.val import evaluate_detector


def main():
    parser = argparse.ArgumentParser(
        description="BlueSeal: YOLO26 Defect Detection & RKNN Edge Deployment Toolkit",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Train
    train_parser = subparsers.add_parser("train", help="Train YOLO on defect dataset")
    train_parser.add_argument("--data", default="data/AIResQ_crop/data.yaml")
    train_parser.add_argument("--model", default="weights/yolo26s.pt")
    train_parser.add_argument("--epochs", type=int, default=50)
    train_parser.add_argument("--batch", type=int, default=16)
    train_parser.add_argument("--imgsz", type=int, default=640)
    train_parser.add_argument("--device", default="0")
    train_parser.add_argument("--workers", type=int, default=8)
    train_parser.add_argument("--project", default="runs/det")
    train_parser.add_argument("--name", default="yolo26s_airesq")
    train_parser.add_argument("--optimizer", default="auto")
    train_parser.add_argument("--lr0", type=float, default=0.01)
    train_parser.add_argument("--lrf", type=float, default=0.01)
    train_parser.add_argument("--patience", type=int, default=30)
    train_parser.add_argument("--save_period", type=int, default=10)
    train_parser.add_argument("--resume", action="store_true")
    train_parser.add_argument("--exist_ok", action="store_true")

    # Val
    val_parser = subparsers.add_parser("val", help="Evaluate trained YOLO model")
    val_parser.add_argument("--weights", default="runs/det/yolo26s_airesq/weights/best.pt")
    val_parser.add_argument("--data", default="data/AIResQ_crop/data.yaml")
    val_parser.add_argument("--split", default="val", choices=["val", "test"])
    val_parser.add_argument("--batch", type=int, default=16)
    val_parser.add_argument("--imgsz", type=int, default=640)
    val_parser.add_argument("--conf", type=float, default=0.001)
    val_parser.add_argument("--iou", type=float, default=0.6)
    val_parser.add_argument("--device", default="0")
    val_parser.add_argument("--project", default="runs/det")
    val_parser.add_argument("--name", default="val_airesq")
    val_parser.add_argument("--save_json", action="store_true")

    # Predict
    predict_parser = subparsers.add_parser(
        "predict", help="Run detection inference (PT / ONNX / RKNN)"
    )
    predict_parser.add_argument("--source", default="data/AIResQ/images")
    predict_parser.add_argument("--weights", default="runs/det/yolo26s_airesq/weights/best.pt")
    predict_parser.add_argument("--data", default="data/AIResQ_crop/data.yaml")
    predict_parser.add_argument("--imgsz", type=int, default=640)
    predict_parser.add_argument("--conf", type=float, default=0.25)
    predict_parser.add_argument("--iou", type=float, default=0.45)
    predict_parser.add_argument("--patch", action="store_true", help="Enable patched inference")
    predict_parser.add_argument("--patch_shape", nargs=2, type=int, default=[640, 640])
    predict_parser.add_argument("--patch_overlap", nargs=2, type=int, default=[64, 64])
    predict_parser.add_argument("--device", default="0")
    predict_parser.add_argument("--save_dir", default="runs/det/predict")
    predict_parser.add_argument("--save_txt", action="store_true")
    predict_parser.add_argument("--max_images", type=int, default=None)

    # Export ONNX
    export_parser = subparsers.add_parser("export", help="Export PyTorch checkpoint to ONNX")
    export_parser.add_argument("--weights", default="runs/det/yolo26s_airesq/weights/best.pt")
    export_parser.add_argument("--output", default=None)
    export_parser.add_argument("--imgsz", type=int, default=640)
    export_parser.add_argument("--batch", type=int, default=1)
    export_parser.add_argument("--opset", type=int, default=17)
    export_parser.add_argument("--dynamic", action="store_true")
    export_parser.add_argument("--device", default="cpu")

    # Convert RKNN
    rknn_parser = subparsers.add_parser("rknn", help="Convert ONNX model to Rockchip RKNN")
    rknn_parser.add_argument("--onnx", default="model/onnx/yolo26s.onnx")
    rknn_parser.add_argument("--target_platform", default="rk3588")
    rknn_parser.add_argument("--dtype", default="fp16", choices=["fp16", "i8", "hybrid"])
    rknn_parser.add_argument("--dataset", default=None)
    rknn_parser.add_argument("--num_calib", type=int, default=100)
    rknn_parser.add_argument("--output_dir", default="model/rknn")
    rknn_parser.add_argument("--output_name", default=None)
    rknn_parser.add_argument("--auto_hybrid", action="store_true")
    rknn_parser.add_argument("--test_img", default=None)

    args = parser.parse_args()

    if args.command == "train":
        train_detector(
            data=args.data,
            model=args.model,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            workers=args.workers,
            project=args.project,
            name=args.name,
            optimizer=args.optimizer,
            lr0=args.lr0,
            lrf=args.lrf,
            patience=args.patience,
            save_period=args.save_period,
            resume=args.resume,
            exist_ok=args.exist_ok,
        )
    elif args.command == "val":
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
        )
    elif args.command == "predict":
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
            save_dir=args.save_dir,
            save_txt=args.save_txt,
            max_images=args.max_images,
        )
    elif args.command == "export":
        export_detector_onnx(
            checkpoint=args.weights,
            output=args.output,
            imgsz=args.imgsz,
            batch=args.batch,
            opset=args.opset,
            dynamic=args.dynamic,
            device=args.device,
        )
    elif args.command == "rknn":
        convert_onnx_to_rknn(
            onnx_path=args.onnx,
            target_platform=args.target_platform,
            dtype=args.dtype,
            dataset=args.dataset,
            num_calib_samples=args.num_calib,
            output_dir=args.output_dir,
            output_name=args.output_name,
            auto_hybrid=args.auto_hybrid,
            test_img=args.test_img,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
