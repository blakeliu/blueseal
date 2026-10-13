"""Automated verification script comparing C++17 inference against Python reference.

Validates detection consistency, bounding boxes, confidence scores, and patched NMS fusion.
"""

import json
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_cmd(cmd_list):
    print("Running:", " ".join(cmd_list))
    res = subprocess.run(cmd_list, cwd=PROJECT_ROOT, capture_output=True, text=True)
    if res.returncode != 0:
        print("STDOUT:\n", res.stdout)
        print("STDERR:\n", res.stderr)
        raise RuntimeError(f"Command failed with code {res.returncode}")
    return res.stdout


def main():
    img_path = "data/AIResQ/images/AA011900_1.png"
    weights = "model/onnx/yolo26s_airesq.onnx"
    data_yaml = "data/AIResQ_crop/data.yaml"

    py_dir = PROJECT_ROOT / "runs/det/verify_py"
    cpp_dir = PROJECT_ROOT / "runs/det/verify_cpp"

    print("=" * 65)
    print("🧪 Verifying C++17 Patched Inference vs Python Reference")
    print("=" * 65)

    # 1. Run Python patched inference
    py_cmd = [
        str(PROJECT_ROOT / ".venv/bin/python"),
        "src/det/predict.py",
        "--source",
        img_path,
        "--weights",
        weights,
        "--data",
        data_yaml,
        "--patch",
        "--patch_shape",
        "640",
        "640",
        "--patch_overlap",
        "64",
        "64",
        "--save_dir",
        str(py_dir),
        "--save_txt",
    ]
    run_cmd(py_cmd)

    # 2. Run C++ patched inference
    cpp_cmd = [
        str(PROJECT_ROOT / "build/blueseal_detect"),
        "--backend",
        "opencv",
        "--source",
        img_path,
        "--weights",
        weights,
        "--data",
        data_yaml,
        "--patch",
        "--patch_shape",
        "640",
        "640",
        "--patch_overlap",
        "64",
        "64",
        "--save_dir",
        str(cpp_dir),
        "--save_txt",
    ]
    run_cmd(cpp_cmd)

    # 3. Load results
    py_json = json.loads((py_dir / "predictions.json").read_text(encoding="utf-8"))
    cpp_json = json.loads((cpp_dir / "predictions.json").read_text(encoding="utf-8"))

    py_dets = py_json["results"][0]["detections"]
    cpp_dets = cpp_json["results"][0]["detections"]

    print("\n" + "=" * 65)
    print(" Comparison Results:")
    print(f"  - Python Total Detections: {len(py_dets)}")
    print(f"  - C++17  Total Detections: {len(cpp_dets)}")
    print(f"  - Python Inference Latency: {py_json['avg_latency_ms']:.2f} ms")
    print(f"  - C++17  Inference Latency: {cpp_json['avg_latency_ms']:.2f} ms")
    print("=" * 65)

    assert len(py_dets) == len(cpp_dets), (
        f"Mismatch in detection count: Python {len(py_dets)} vs C++ {len(cpp_dets)}"
    )

    max_box_diff = 0.0
    max_score_diff = 0.0

    print("\nDetailed Per-Detection Alignment:")
    print(
        f"{'Idx':<4} {'Class':<8} {'Py Conf':<10} {'C++ Conf':<10} {'Py Bounding Box':<30} {'C++ Bounding Box':<30}"
    )
    print("-" * 95)

    for i, (pd, cd) in enumerate(zip(py_dets, cpp_dets)):
        assert pd["class_id"] == cd["class_id"], f"Class ID mismatch at index {i}"
        s_diff = abs(pd["confidence"] - cd["confidence"])
        b_diff = max(abs(a - b) for a, b in zip(pd["box_xyxy"], cd["box_xyxy"]))

        max_score_diff = max(max_score_diff, s_diff)
        max_box_diff = max(max_box_diff, b_diff)

        py_box_str = f"[{', '.join(f'{v:.1f}' for v in pd['box_xyxy'])}]"
        cpp_box_str = f"[{', '.join(f'{v:.1f}' for v in cd['box_xyxy'])}]"

        print(
            f"{i:<4} {pd['class_name']:<8} {pd['confidence']:<10.4f} {cd['confidence']:<10.4f} {py_box_str:<30} {cpp_box_str:<30}"
        )

    print("-" * 95)
    print(f"  • Max Confidence Difference : {max_score_diff:.6f}")
    print(f"  • Max Coordinate Difference : {max_box_diff:.2f} pixels")

    assert max_score_diff < 0.01, f"Confidence difference too large: {max_score_diff}"
    assert max_box_diff < 2.0, f"Coordinate difference too large: {max_box_diff}"

    print("\n✅ Verification PASSED: C++17 implementation perfectly aligns with Python reference!")


if __name__ == "__main__":
    main()
