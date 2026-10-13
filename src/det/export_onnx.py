"""Export YOLO26 PyTorch detection checkpoint to ONNX format optimized for RKNN conversion."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def verify_onnx_model(
    onnx_path: Path,
    expected_shape: tuple[int, int, int, int] = (1, 3, 640, 640),
) -> dict[str, Any]:
    """Verify ONNX graph integrity and run a sanity inference pass with ONNXRuntime."""
    onnx.checker.check_model(str(onnx_path))

    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(onnx_path), sess_options=sess_options, providers=["CPUExecutionProvider"]
    )

    inputs = session.get_inputs()
    outputs = session.get_outputs()

    input_meta = [{"name": i.name, "shape": i.shape, "type": i.type} for i in inputs]
    output_meta = [{"name": o.name, "shape": o.shape, "type": o.type} for o in outputs]

    # Sanity inference
    dummy_input = np.random.randn(*expected_shape).astype(np.float32)
    res = session.run([outputs[0].name], {inputs[0].name: dummy_input})

    output_tensor = res[0]
    if not np.all(np.isfinite(output_tensor)):
        raise ValueError(f"Inference output contains NaN or Inf values in {onnx_path}")

    return {
        "inputs": input_meta,
        "outputs": output_meta,
        "test_output_shape": list(output_tensor.shape),
    }


def export_detector_onnx(
    checkpoint: str | Path = "runs/det/yolo26s_airesq/weights/best.pt",
    output: str | Path | None = None,
    imgsz: int = 640,
    batch: int = 1,
    opset: int = 17,
    simplify: bool = True,
    dynamic: bool = False,
    device: str = "cpu",
) -> dict[str, Any]:
    """Export YOLO26 model checkpoint to ONNX format.

    Args:
        checkpoint: Path to PyTorch model checkpoint (.pt).
        output: Optional destination path (.onnx). Defaults to same folder or model/onnx/.
        imgsz: Image resolution size (width and height).
        batch: Batch size for export (default 1).
        opset: ONNX opset version (default 17).
        simplify: Simplify ONNX graph using onnxslim (recommended for RKNN).
        dynamic: Enable dynamic batch/height/width (default False for RKNN compatibility).
        device: Device to use for export ('cpu' or '0').

    Returns:
        Metadata dictionary for exported model.
    """
    ckpt_path = Path(checkpoint).expanduser()
    if not ckpt_path.is_absolute():
        candidates = [PROJECT_ROOT / ckpt_path, ckpt_path]
        ckpt_path = next((p for p in candidates if p.is_file()), ckpt_path)

    if not ckpt_path.is_file():
        # Fallback to local pretrained weights if best.pt not yet trained
        fallback = PROJECT_ROOT / "weights/yolo26s.pt"
        if fallback.is_file():
            print(f"[Warning] '{checkpoint}' not found, falling back to '{fallback}'")
            ckpt_path = fallback
        else:
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    if output:
        out_path = Path(output).expanduser()
        if not out_path.is_absolute():
            out_path = PROJECT_ROOT / out_path
    else:
        out_path = PROJECT_ROOT / "model/onnx" / f"{ckpt_path.stem}.onnx"

    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("📦 Exporting YOLO26 to ONNX")
    print(f"  - Checkpoint:  {ckpt_path}")
    print(f"  - Destination: {out_path}")
    print(f"  - Image Size:  ({batch}, 3, {imgsz}, {imgsz})")
    print(f"  - Dynamic:     {dynamic}")
    print(f"  - Opset:       {opset}")
    print(f"  - Simplify:    {simplify}")
    print("=" * 65)

    with ckpt_path.open("rb") as f:
        ckpt_sha256 = hashlib.sha256(f.read()).hexdigest()

    model = YOLO(str(ckpt_path))

    exported_file = model.export(
        format="onnx",
        imgsz=imgsz,
        batch=batch,
        opset=opset,
        simplify=simplify,
        dynamic=dynamic,
        device=device,
    )

    exported_path = Path(exported_file).resolve()
    if exported_path != out_path.resolve():
        import shutil

        shutil.copy2(exported_path, out_path)

    # Verification
    print("--> Verifying exported ONNX model with ONNX Runtime...")
    test_shape = (batch, 3, imgsz, imgsz)
    verification = verify_onnx_model(out_path, expected_shape=test_shape)

    class_names = getattr(model, "names", {})
    if isinstance(class_names, dict):
        class_names = {int(k): v for k, v in class_names.items()}

    metadata = {
        "model_name": ckpt_path.stem,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha256,
        "onnx_path": str(out_path),
        "imgsz": [imgsz, imgsz],
        "batch": batch,
        "dynamic": dynamic,
        "opset": opset,
        "simplify": simplify,
        "classes": class_names,
        "verification": verification,
    }

    meta_file = out_path.with_suffix(".onnx.json")
    meta_file.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print("\n" + "=" * 65)
    print(" ONNX Export Succeeded!")
    print(f"  - Output file:   {out_path} ({size_mb:.2f} MB)")
    print(f"  - Metadata file: {meta_file}")
    print(f"  - Inputs:        {verification['inputs']}")
    print(f"  - Outputs:       {verification['outputs']}")
    print("=" * 65)

    return metadata


def parse_args():
    parser = argparse.ArgumentParser(description="Export YOLO26 PyTorch to ONNX")
    parser.add_argument(
        "--weights",
        type=str,
        default="runs/det/yolo26s_airesq/weights/best.pt",
        help="Path to trained model .pt checkpoint",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Destination ONNX path (default: model/onnx/<stem>.onnx)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution size")
    parser.add_argument("--batch", type=int, default=1, help="Export batch size")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic batch/axes")
    parser.add_argument(
        "--no_simplify", action="store_true", help="Disable onnxslim graph simplification"
    )
    parser.add_argument("--device", type=str, default="cpu", help="Device for export ('cpu', '0')")
    return parser.parse_args()


def main():
    args = parse_args()
    export_detector_onnx(
        checkpoint=args.weights,
        output=args.output,
        imgsz=args.imgsz,
        batch=args.batch,
        opset=args.opset,
        simplify=not args.no_simplify,
        dynamic=args.dynamic,
        device=args.device,
    )


if __name__ == "__main__":
    main()
