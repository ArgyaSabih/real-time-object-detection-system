from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  

BACKENDS = ("pytorch", "onnx", "openvino")
DEFAULT_RUNS = 40
WARMUP_RUNS = 8


def build_sample_frame(image_path: Path | None) -> np.ndarray:
    if image_path and image_path.exists():
        frame = cv2.imread(str(image_path))
        if frame is not None:
            return frame
        print(f"[PERINGATAN] {image_path} gagal dibaca; memakai bingkai sintetis.")

    print("[INFO] Memakai bingkai sintetis (tanpa objek nyata).")
    return np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)


def export_model(source_weights: Path, fmt: str, imgsz: int) -> Path:
    from ultralytics import YOLO

    suffix = {"onnx": f"_{imgsz}.onnx", "openvino": f"_{imgsz}_openvino_model"}[fmt]
    target = source_weights.parent / f"{source_weights.stem}{suffix}"

    if target.exists():
        print(f"  [lewati] {target.name} sudah ada")
        return target

    print(f"  [ekspor] {fmt} imgsz={imgsz} ...")
    exported = Path(YOLO(str(source_weights)).export(format=fmt, imgsz=imgsz))

    if exported != target:
        if target.exists():
            import shutil

            shutil.rmtree(target) if target.is_dir() else target.unlink()
        exported.rename(target)

    return target


def measure(model, frame: np.ndarray, imgsz: int, runs: int) -> dict:
    predict_kwargs = dict(
        conf=config.CONFIDENCE_THRESHOLD,
        iou=config.IOU_THRESHOLD,
        imgsz=imgsz,
        max_det=config.MAX_DETECTIONS,
        device=config.DEVICE,
        verbose=False,
    )

    for _ in range(WARMUP_RUNS):
        model.predict(source=frame, **predict_kwargs)

    timings = []
    detections = 0
    for _ in range(runs):
        start = time.perf_counter()
        results = model.predict(source=frame, **predict_kwargs)
        timings.append((time.perf_counter() - start) * 1000)
        detections = sum(len(r.boxes) for r in results)

    timings.sort()
    return {
        "mean_ms": statistics.mean(timings),
        "median_ms": statistics.median(timings),
        "p95_ms": timings[int(len(timings) * 0.95) - 1],
        "stdev_ms": statistics.stdev(timings) if len(timings) > 1 else 0.0,
        "detections": detections,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark backend inferensi RTOD")
    parser.add_argument("--image", type=Path, default=None,
                        help="Citra uji; bila kosong dipilih dari output/screenshots")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS,
                        help=f"Jumlah iterasi terukur (baku {DEFAULT_RUNS})")
    parser.add_argument("--sizes", type=int, nargs="+",
                        default=list(config.INPUT_SIZE_CHOICES),
                        help="Nilai input_size yang diuji")
    args = parser.parse_args()

    from ultralytics import YOLO

    image_path = args.image
    if image_path is None:
        shots = sorted(config.SCREENSHOT_DIR.glob("*.jpg"))
        image_path = shots[-1] if shots else None

    frame = build_sample_frame(image_path)

    print("=" * 78)
    print("  BENCHMARK BACKEND INFERENSI")
    print("=" * 78)
    print(f"  Bobot sumber  : {config.MODEL_PATH.name}")
    print(f"  Citra uji     : {image_path if image_path else 'sintetis'} {frame.shape}")
    print(f"  Iterasi       : {args.runs} terukur + {WARMUP_RUNS} pemanasan")
    print(f"  Perangkat     : {config.DEVICE}")
    print("=" * 78)

    rows = []
    for imgsz in args.sizes:
        print(f"\n--- input_size {imgsz} ---")
        for backend in BACKENDS:
            try:
                if backend == "pytorch":
                    weights = config.MODEL_PATH
                else:
                    weights = export_model(config.MODEL_PATH, backend, imgsz)

                model = YOLO(str(weights), task="detect")
                stats = measure(model, frame, imgsz, args.runs)
                stats.update(backend=backend, imgsz=imgsz, ok=True)
                rows.append(stats)
                print(f"  {backend:<10} {stats['mean_ms']:6.1f} ms  "
                      f"-> {1000 / stats['mean_ms']:5.1f} FPS  "
                      f"({stats['detections']} deteksi)")
            except Exception as exc:
                rows.append(dict(backend=backend, imgsz=imgsz, ok=False, error=str(exc)))
                print(f"  {backend:<10} GAGAL: {str(exc)[:70]}")

    print("\n" + "=" * 78)
    print("  RINGKASAN  (FPS inferensi murni, belum termasuk akuisisi & anotasi)")
    print("=" * 78)
    print(f"  {'input_size':<12}{'backend':<12}{'rerata':<11}{'p95':<11}"
          f"{'FPS':<9}{'NFR-01'}")
    print("  " + "-" * 74)

    for row in rows:
        if not row.get("ok"):
            print(f"  {row['imgsz']:<12}{row['backend']:<12}{'GAGAL':<40}")
            continue
        fps = 1000 / row["mean_ms"]
        status = "lulus" if fps >= 15 else "gagal"
        print(f"  {row['imgsz']:<12}{row['backend']:<12}"
              f"{row['mean_ms']:>6.1f} ms   {row['p95_ms']:>6.1f} ms   "
              f"{fps:>5.1f}    {status}")

    ok_rows = [r for r in rows if r.get("ok")]
    if ok_rows:
        best = min(ok_rows, key=lambda r: r["mean_ms"])
        print(f"\n  Tercepat  : {best['backend']} @ imgsz {best['imgsz']} "
              f"({1000 / best['mean_ms']:.1f} FPS)")

        passing = [r for r in ok_rows if 1000 / r["mean_ms"] >= 15]
        if passing:
            recommended = max(passing, key=lambda r: (r["imgsz"], -r["mean_ms"]))
            print(f"  Disarankan: {recommended['backend']} @ imgsz "
                  f"{recommended['imgsz']} ({1000 / recommended['mean_ms']:.1f} FPS) "
                  "— input_size terbesar yang masih memenuhi NFR-01")
        else:
            print("  Tidak ada kombinasi yang memenuhi NFR-01 pada perangkat ini.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
