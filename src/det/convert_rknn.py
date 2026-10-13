"""RKNN Model Conversion Script for YOLO26 Defect Detection ONNX Models.

Supports FP16, INT8, and HYBRID quantization modes across Rockchip NPU platforms:
rk3588, rk3588s, rk3576, rk3568, rk3566, rk3562, rv1106, rv1103, rv1126b.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.det.utils import generate_calibration_dataset, letterbox

# Target platforms supported by RKNN-Toolkit2
SUPPORTED_PLATFORMS = [
    "rk3588",
    "rk3588s",
    "rk3576",
    "rk3568",
    "rk3566",
    "rk3562",
    "rv1106",
    "rv1103",
    "rv1126b",
]


def convert_onnx_to_rknn(
    onnx_path: str | Path = "model/onnx/yolo26s.onnx",
    target_platform: str = "rk3588",
    dtype: str = "fp16",
    dataset: str | Path | None = None,
    output_dir: str | Path = "model/rknn",
    output_name: str | None = None,
    mean_values: list[list[float]] | None = None,
    std_values: list[list[float]] | None = None,
    auto_hybrid: bool = False,
    auto_hybrid_cos_thresh: float = 0.98,
    num_calib_samples: int = 100,
    test_img: str | Path | None = None,
    truncate_yolo26: bool = True,
    outputs: list[str] | None = None,
) -> Path:
    """Convert a YOLO26 ONNX model to Rockchip RKNN format (aligned with rknn_model_zoo).

    Args:
        onnx_path: Path to the input .onnx file.
        target_platform: Target NPU chip ('rk3588', 'rk3588s', 'rk3576', 'rk3568', etc.).
        dtype: Quantization type: 'fp16', 'i8', or 'hybrid'.
        dataset: Path to calibration dataset.txt for INT8 / hybrid quantization.
                 If None and i8/hybrid is requested, will automatically generate one.
        output_dir: Directory where the converted .rknn model will be saved.
        output_name: Custom base name for the output file (without suffix).
        mean_values: Input normalization mean, e.g. [[0, 0, 0]].
        std_values: Input normalization std, e.g. [[255, 255, 255]].
        auto_hybrid: Enable automatic hybrid quantization.
        auto_hybrid_cos_thresh: Cosine similarity threshold for auto-hybrid rollback.
        num_calib_samples: Number of images to use when generating calibration dataset.
        test_img: Optional image to run simulation inference check after conversion.
        truncate_yolo26: Truncate output nodes following official rknn_model_zoo/examples/yolo26.
        outputs: Custom list of output node names to extract from ONNX.

    Returns:
        Path to the exported .rknn model.
    """
    from rknn.api import RKNN

    # Normalize platform name for RKNN-Toolkit2
    target_tag = target_platform.lower()
    platform = "rk3588" if target_tag in ("rk3588s", "3588s", "rk3588") else target_tag

    onnx_file = Path(onnx_path).expanduser()
    if not onnx_file.is_absolute():
        candidates = [PROJECT_ROOT / onnx_file, onnx_file]
        onnx_file = next((p for p in candidates if p.is_file()), onnx_file)

    if not onnx_file.is_file():
        # Fallbacks
        fallbacks = [
            PROJECT_ROOT / "model/onnx/yolo26s_airesq.onnx",
            PROJECT_ROOT / "weights/yolo26s.onnx",
        ]
        found = next((p for p in fallbacks if p.is_file()), None)
        if found:
            print(f"[Warning] '{onnx_path}' not found. Using fallback '{found}'")
            onnx_file = found
        else:
            raise FileNotFoundError(f"ONNX model file not found: {onnx_path}")

    # Set default YOLO normalization (0-255 image scaled to 0-1)
    if mean_values is None:
        mean_values = [[0.0, 0.0, 0.0]]
    if std_values is None:
        std_values = [[255.0, 255.0, 255.0]]

    is_hybrid = auto_hybrid or dtype == "hybrid"
    do_quantization = dtype in ("i8", "hybrid") or is_hybrid

    # Prepare calibration dataset if quantization is requested
    calib_file = None
    if do_quantization:
        if dataset and Path(dataset).is_file():
            calib_file = str(Path(dataset).resolve())
        else:
            # Auto-generate calibration list from dataset
            calib_dir = PROJECT_ROOT / "data/AIResQ_crop/train/images"
            if not calib_dir.is_dir():
                calib_dir = PROJECT_ROOT / "data/AIResQ_crop/val/images"

            if calib_dir.is_dir():
                generated_txt = PROJECT_ROOT / "model/rknn" / "calib_dataset.txt"
                print(f"--> Auto-generating calibration dataset list from: {calib_dir}")
                calib_file = str(
                    generate_calibration_dataset(
                        calib_dir, generated_txt, num_samples=num_calib_samples
                    )
                )
                print(f"    Calibration file created at: {calib_file}")
            else:
                print(
                    "[Warning] Quantization requested but no dataset found! Falling back to unquantized FP16 build."
                )
                do_quantization = False
                is_hybrid = False

    mode_str = "HYBRID (INT8+FP16)" if is_hybrid else dtype.upper()
    print("=" * 65)
    print("🔧 RKNN Model Conversion Pipeline (RKNN-Toolkit2 2.5.0)")
    print(f"  - Input ONNX:       {onnx_file}")
    print(f"  - Target Chip:      {target_tag.upper()} (NPU Arch: {platform})")
    print(f"  - Quantization:     {mode_str}")
    print(f"  - Mean Values:      {mean_values}")
    print(f"  - Std Values:       {std_values}")
    print(f"  - Calibration File: {calib_file}")
    print("=" * 65)

    rknn = RKNN(verbose=False)

    try:
        # 1. Configuration
        print("--> 1. Configuring model...")
        config_kwargs = {
            "mean_values": mean_values,
            "std_values": std_values,
            "target_platform": platform,
            "disable_rules": ["fuse_exmatmul_add_mul_exsoftmax13_exmatmul_to_sdpa"],
        }
        if is_hybrid:
            config_kwargs["auto_hybrid_cos_thresh"] = auto_hybrid_cos_thresh

        ret = rknn.config(**config_kwargs)
        if ret != 0:
            raise RuntimeError("rknn.config failed")

        # 2. Load ONNX model with optional YOLO26 output truncation
        print("--> 2. Loading ONNX model...")
        load_kwargs = {"model": str(onnx_file)}

        # Official rknn_model_zoo/examples/yolo26 truncation targets
        if truncate_yolo26 and not outputs:
            try:
                import onnx

                m = onnx.load(str(onnx_file))
                node_outputs = {out for node in m.graph.node for out in node.output}
                yolo26_targets = ["/model.23/Sigmoid_output_0", "/model.23/Mul_2_output_0"]
                if all(t in node_outputs for t in yolo26_targets):
                    print(
                        f"    [rknn_model_zoo] Applying YOLO26 truncated outputs: {yolo26_targets}"
                    )
                    load_kwargs["outputs"] = yolo26_targets
            except (ImportError, AttributeError, ValueError) as e:
                print(f"    [Notice] ONNX output node inspection note: {e}")
        elif outputs:
            print(f"    Using custom output nodes: {outputs}")
            load_kwargs["outputs"] = outputs

        ret = rknn.load_onnx(**load_kwargs)
        if ret != 0:
            raise RuntimeError(f"rknn.load_onnx failed for {onnx_file}")

        # 3. Build model
        print(f"--> 3. Building RKNN model (quantization={do_quantization})...")
        build_kwargs = {
            "do_quantization": do_quantization,
            "dataset": calib_file if do_quantization else None,
        }
        if is_hybrid:
            build_kwargs["auto_hybrid"] = True

        t0 = time.time()
        ret = rknn.build(**build_kwargs)
        if ret != 0:
            raise RuntimeError("rknn.build failed")
        build_time = time.time() - t0
        print(f"    RKNN build completed in {build_time:.2f}s")

        # 4. Export RKNN
        export_mode = "hybrid" if is_hybrid else dtype
        out_dir = Path(output_dir).expanduser()
        if not out_dir.is_absolute():
            out_dir = PROJECT_ROOT / out_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        chip_name = target_tag
        if output_name:
            out_str = output_name.removesuffix(".rknn")
            if f"_{chip_name}_{export_mode}" in out_str or any(
                s in out_str for s in [f"_{chip_name}", f"_{export_mode}"]
            ):
                export_filename = f"{out_str}.rknn"
            else:
                export_filename = f"{out_str}_{chip_name}_{export_mode}.rknn"
        else:
            base_name = onnx_file.stem
            export_filename = f"{base_name}_{chip_name}_{export_mode}.rknn"
        export_path = out_dir / export_filename

        print(f"--> 4. Exporting RKNN to: {export_path}")
        ret = rknn.export_rknn(str(export_path))
        if ret != 0:
            raise RuntimeError("rknn.export_rknn failed")

        size_mb = export_path.stat().st_size / (1024 * 1024)

        # 5. Optional simulation test
        if test_img:
            test_img_path = Path(test_img).expanduser()
            if not test_img_path.is_absolute():
                test_img_path = PROJECT_ROOT / test_img_path

            if test_img_path.is_file():
                print(f"--> 5. Running PC simulation test on: {test_img_path}")
                ret = rknn.init_runtime()
                if ret == 0:
                    im = cv2.imread(str(test_img_path))
                    padded, _, _ = letterbox(im, (640, 640), auto=False)
                    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
                    tensor = rgb[None, ...]
                    outputs = rknn.inference(inputs=[tensor])
                    print(
                        f"    Simulation inference successful! Output tensor shape: {[o.shape for o in outputs]}"
                    )
                else:
                    print("    [Warning] RKNN simulation init_runtime skipped or failed.")

        print("\n" + "=" * 65)
        print(" RKNN Model Conversion Succeeded!")
        print(f"  - Model Path: {export_path}")
        print(f"  - Model Size: {size_mb:.2f} MB")
        print(f"  - Platform:   {platform}")
        print(f"  - Mode:       {mode_str}")
        print("=" * 65)

        return export_path

    finally:
        rknn.release()


def parse_args():
    parser = argparse.ArgumentParser(description="Convert YOLO26 ONNX model to RKNN")
    parser.add_argument(
        "--onnx",
        type=str,
        default="model/onnx/yolo26s.onnx",
        help="Input ONNX model file path",
    )
    parser.add_argument(
        "--target_platform",
        type=str,
        default="rk3588",
        choices=SUPPORTED_PLATFORMS,
        help="Target hardware chip platform (default: rk3588)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="fp16",
        choices=["fp16", "i8", "hybrid"],
        help="Quantization dtype: fp16 (unquantized), i8 (int8), or hybrid",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to calibration dataset.txt (auto-generated if None and i8/hybrid requested)",
    )
    parser.add_argument(
        "--num_calib",
        type=int,
        default=100,
        help="Number of images to sample if auto-generating calibration dataset",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="model/rknn",
        help="Output directory for exported .rknn model",
    )
    parser.add_argument(
        "--output_name",
        type=str,
        default=None,
        help="Custom output model base name (default: onnx file stem)",
    )
    parser.add_argument(
        "--auto_hybrid",
        action="store_true",
        help="Enable automatic hybrid quantization",
    )
    parser.add_argument(
        "--auto_hybrid_cos_thresh",
        type=float,
        default=0.98,
        help="Cosine similarity threshold for hybrid quantization",
    )
    parser.add_argument(
        "--test_img",
        type=str,
        default=None,
        help="Optional test image to run simulation verification",
    )
    parser.add_argument(
        "--no_truncate",
        action="store_true",
        help="Disable official YOLO26 output truncation",
    )
    parser.add_argument(
        "--outputs",
        nargs="+",
        default=None,
        help="Custom output node names to extract from ONNX",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    convert_onnx_to_rknn(
        onnx_path=args.onnx,
        target_platform=args.target_platform,
        dtype=args.dtype,
        dataset=args.dataset,
        output_dir=args.output_dir,
        output_name=args.output_name,
        auto_hybrid=args.auto_hybrid,
        auto_hybrid_cos_thresh=args.auto_hybrid_cos_thresh,
        num_calib_samples=args.num_calib,
        test_img=args.test_img,
        truncate_yolo26=not args.no_truncate,
        outputs=args.outputs,
    )


if __name__ == "__main__":
    main()
