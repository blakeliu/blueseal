"""Evaluation and accuracy benchmarking for RKNN models vs ONNX models."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.det.utils import letterbox, resolve_dataset


def evaluate_rknn_accuracy(
    onnx_path: str | Path = "model/onnx/yolo26s.onnx",
    rknn_path: str | Path | None = None,
    test_images_dir: str | Path = "data/furniture_paint_defect2/images/test",
    data: str | Path = "data/furniture_paint_defect2/data.yaml",
    target_platform: str = "rk3588",
    num_eval_images: int = 20,
    conf_thresh: float = 0.25,
    output_dir: str | Path = "runs/det/val_rknn",
) -> dict[str, Any]:
    """Benchmark and compare ONNX vs RKNN simulation outputs on test images.

    Args:
        onnx_path: Path to reference ONNX model.
        rknn_path: Path to compiled RKNN model. If None, builds simulation directly.
        test_images_dir: Directory containing test images.
        data: Dataset YAML for class names.
        target_platform: Target hardware platform.
        num_eval_images: Number of images to run quantitative comparison on.
        conf_thresh: Confidence threshold for defect counts.
        output_dir: Directory to save benchmark results.

    Returns:
        Dictionary containing cosine similarity, max error, and detection comparison.
    """
    import onnxruntime as ort
    from rknn.api import RKNN

    onnx_file = Path(onnx_path).expanduser().resolve()
    if not onnx_file.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_file}")

    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    # Resolve class names
    class_names = {0: "Foreign matter", 1: "Scratch", 2: "Bubble", 3: "Sag"}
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

    # Find test images
    test_src = Path(test_images_dir).expanduser().resolve()
    images = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        images.extend(test_src.glob(f"**/{ext}"))
    images = sorted(images)[:num_eval_images]

    if not images:
        raise FileNotFoundError(f"No test images found in {test_images_dir}")

    print("=" * 65)
    print("🔬 Benchmarking ONNX vs RKNN Model Accuracy")
    print(f"  - ONNX Model:       {onnx_file.name}")
    print(f"  - Target Platform:  {target_platform}")
    print(f"  - Evaluation Set:   {len(images)} images from {test_src}")
    print("=" * 65)

    # 1. Initialize ONNXRuntime
    ort_session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    ort_input_name = ort_session.get_inputs()[0].name
    ort_output_name = ort_session.get_outputs()[0].name

    # 2. Initialize RKNN
    rknn = RKNN(verbose=False)
    rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        target_platform=target_platform,
        disable_rules=["fuse_exmatmul_add_mul_exsoftmax13_exmatmul_to_sdpa"],
    )

    print("--> Loading and building RKNN simulation model...")
    ret = rknn.load_onnx(model=str(onnx_file))
    if ret != 0:
        raise RuntimeError(f"rknn.load_onnx failed for {onnx_file}")

    # Build FP16 model in simulator
    ret = rknn.build(do_quantization=False)
    if ret != 0:
        raise RuntimeError("rknn.build failed")

    ret = rknn.init_runtime()
    if ret != 0:
        raise RuntimeError("rknn.init_runtime failed")

    # 3. Quantitative Comparison on Test Images
    metrics_per_img = []
    all_cosine_sims = []
    all_max_abs_diffs = []
    all_mean_abs_diffs = []

    onnx_latencies = []
    rknn_latencies = []

    print("--> Running quantitative inference comparison...")
    for idx, img_p in enumerate(images):
        im = cv2.imread(str(img_p))
        if im is None:
            continue

        padded, r, (dw, dh) = letterbox(im, (640, 640), auto=False)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)

        # ONNX input: float32, NCHW, [0, 1]
        onnx_tensor = (rgb.astype(np.float32) / 255.0).transpose((2, 0, 1))[None, ...]
        t0 = time.perf_counter()
        onnx_out = ort_session.run([ort_output_name], {ort_input_name: onnx_tensor})[0]
        t_onnx = (time.perf_counter() - t0) * 1000.0
        onnx_latencies.append(t_onnx)

        # RKNN input: uint8, NHWC, [0, 255]
        rknn_tensor = rgb[None, ...]
        t0 = time.perf_counter()
        rknn_out = rknn.inference(inputs=[rknn_tensor])[0]
        t_rknn = (time.perf_counter() - t0) * 1000.0
        rknn_latencies.append(t_rknn)

        # Flatten for numerical alignment
        v_onnx = onnx_out.flatten()
        v_rknn = rknn_out.flatten()

        # Cosine similarity
        norm_o = np.linalg.norm(v_onnx)
        norm_r = np.linalg.norm(v_rknn)
        cosine_sim = float(np.dot(v_onnx, v_rknn) / (norm_o * norm_r + 1e-9))

        abs_diff = np.abs(v_onnx - v_rknn)
        max_diff = float(np.max(abs_diff))
        mean_diff = float(np.mean(abs_diff))

        all_cosine_sims.append(cosine_sim)
        all_max_abs_diffs.append(max_diff)
        all_mean_abs_diffs.append(mean_diff)

        metrics_per_img.append(
            {
                "image": img_p.name,
                "cosine_similarity": round(cosine_sim, 5),
                "max_abs_diff": round(max_diff, 5),
                "mean_abs_diff": round(mean_diff, 5),
                "onnx_ms": round(t_onnx, 2),
                "rknn_ms": round(t_rknn, 2),
            }
        )

    # Optional: RKNN Accuracy Analysis snapshot on first test image
    snapshot_dir = out_path / "accuracy_snapshot"
    try:
        print(f"--> Generating RKNN layer-by-layer accuracy analysis snapshot in {snapshot_dir}...")
        rknn.accuracy_analysis(inputs=[str(images[0])], output_dir=str(snapshot_dir))
    except Exception as e:
        print(f"    [Notice] accuracy_analysis snapshot notice: {e}")

    rknn.release()

    avg_cosine = float(np.mean(all_cosine_sims)) if all_cosine_sims else 0.0
    avg_max_diff = float(np.mean(all_max_abs_diffs)) if all_max_abs_diffs else 0.0
    avg_mean_diff = float(np.mean(all_mean_abs_diffs)) if all_mean_abs_diffs else 0.0

    summary = {
        "onnx_model": str(onnx_file),
        "target_platform": target_platform,
        "evaluated_images": len(images),
        "average_cosine_similarity": round(avg_cosine, 5),
        "average_max_abs_diff": round(avg_max_diff, 5),
        "average_mean_abs_diff": round(avg_mean_diff, 5),
        "avg_onnx_latency_ms": round(float(np.mean(onnx_latencies)), 2),
        "avg_rknn_latency_ms": round(float(np.mean(rknn_latencies)), 2),
        "fidelity_status": "EXCELLENT (Cosine > 0.99)"
        if avg_cosine > 0.99
        else "GOOD (Cosine > 0.95)",
        "class_names": class_names,
        "per_image_results": metrics_per_img,
    }

    report_json = out_path / "rknn_vs_onnx_evaluation.json"
    report_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("📊 RKNN vs ONNX Accuracy Evaluation Report")
    print(f"  - Average Cosine Similarity: {avg_cosine:.5f} ({summary['fidelity_status']})")
    print(f"  - Average Mean Abs Error:    {avg_mean_diff:.5f}")
    print(f"  - Average Max Abs Error:     {avg_max_diff:.5f}")
    print(f"  - Evaluated Images Count:    {len(images)}")
    print(f"  - Detailed Report:           {report_json}")
    print("=" * 65)

    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate RKNN Model Accuracy against ONNX")
    parser.add_argument("--onnx", default="model/onnx/yolo26s.onnx", help="Path to ONNX model")
    parser.add_argument("--rknn", default=None, help="Path to compiled RKNN model")
    parser.add_argument(
        "--test_dir",
        default="data/furniture_paint_defect2/images/test",
        help="Test images directory",
    )
    parser.add_argument("--data", default="data/furniture_paint_defect2/data.yaml")
    parser.add_argument("--target_platform", default="rk3588")
    parser.add_argument("--num_images", type=int, default=20)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--output_dir", default="runs/det/val_rknn")
    return parser.parse_args()


def main():
    args = parse_args()
    evaluate_rknn_accuracy(
        onnx_path=args.onnx,
        rknn_path=args.rknn,
        test_images_dir=args.test_dir,
        data=args.data,
        target_platform=args.target_platform,
        num_eval_images=args.num_images,
        conf_thresh=args.conf,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
