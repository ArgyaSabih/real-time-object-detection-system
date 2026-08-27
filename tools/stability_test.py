from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import psutil

import config
from src.camera import Camera, CameraError
from src.detector import Detector, DetectorError
from src.fps_counter import FPSCounter
from src.utils import ensure_directory
from src.visualizer import Visualizer

DEFAULT_MINUTES = 30.0
SAMPLE_INTERVAL_SECONDS = 30.0

BENCH_FRAME_COUNT = 30
BENCH_FRAME_DIR = Path(
    r"C:\Users\argys\AppData\Local\Temp\claude"
    r"\D--Belajar-Coding-Belajar-Computer-Vision-Object-Detection-rtod-object-detection"
    r"\7bb4f6a4-184e-4686-bfee-f96b76166580\bench_frames"
)

OUTPUT_DIR = config.OUTPUT_DIR / "benchmarks"
CSV_PATH = OUTPUT_DIR / "stability_log.csv"


def main() -> int:
    duration_minutes = float(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MINUTES
    duration_seconds = duration_minutes * 60

    ensure_directory(OUTPUT_DIR)
    ensure_directory(BENCH_FRAME_DIR)

    config.validate()

    camera = Camera()
    detector = Detector()
    visualizer = Visualizer()
    fps_counter = FPSCounter()
    process = psutil.Process()

    try:
        camera.open()
        detector.load()
    except (CameraError, DetectorError) as exc:
        print(f"[GALAT] {exc}", file=sys.stderr)
        camera.release()
        return 1

    print(f"Kamera  : indeks {camera.index}, resolusi {camera.actual_resolution}")
    print(f"Model   : {config.MODEL_PATH.name} pada {detector.device}, "
          f"input_size={detector.input_size}")

    saved = 0
    while saved < BENCH_FRAME_COUNT:
        success, frame = camera.read()
        if not success:
            continue
        if config.MIRROR_HORIZONTAL:
            frame = cv2.flip(frame, 1)
        cv2.imwrite(str(BENCH_FRAME_DIR / f"frame_{saved:03d}.png"), frame)
        saved += 1
    print(f"Korpus  : {saved} bingkai tersimpan di {BENCH_FRAME_DIR}")

    baseline_rss = process.memory_info().rss / 1024 / 1024
    print(f"RSS awal: {baseline_rss:.0f} MB")
    print(f"\nMenjalankan uji ketahanan selama {duration_minutes:g} menit...\n")

    rows = []
    frames_total = 0
    read_failures = 0
    detections_total = 0
    peak_rss = baseline_rss

    started = time.perf_counter()
    next_sample = started + SAMPLE_INTERVAL_SECONDS

    try:
        while True:
            now = time.perf_counter()
            if now - started >= duration_seconds:
                break

            success, frame = camera.read()
            if not success:
                read_failures += 1
                continue

            if config.MIRROR_HORIZONTAL:
                frame = cv2.flip(frame, 1)

            detections = detector.detect(frame)
            fps = fps_counter.update()
            visualizer.draw(
                frame, detections, fps=fps,
                confidence_threshold=detector.confidence_threshold,
            )

            frames_total += 1
            detections_total += len(detections)

            if now >= next_sample:
                rss = process.memory_info().rss / 1024 / 1024
                peak_rss = max(peak_rss, rss)
                elapsed_min = (now - started) / 60

                rows.append({
                    "menit": round(elapsed_min, 2),
                    "rss_mb": round(rss, 1),
                    "delta_rss_mb": round(rss - baseline_rss, 1),
                    "fps": round(fps, 1),
                    "bingkai_kumulatif": frames_total,
                    "gagal_baca": read_failures,
                })
                print(f"  {elapsed_min:5.1f} menit | RSS {rss:6.1f} MB "
                      f"(Δ {rss - baseline_rss:+6.1f}) | {fps:5.1f} FPS | "
                      f"{frames_total} bingkai")

                next_sample += SAMPLE_INTERVAL_SECONDS

    except KeyboardInterrupt:
        print("\nUji dihentikan pengguna.")
    finally:
        camera.release()
        cv2.destroyAllWindows()

    total_elapsed = (time.perf_counter() - started) / 60
    final_rss = process.memory_info().rss / 1024 / 1024

    with CSV_PATH.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["menit", "rss_mb", "delta_rss_mb", "fps",
                        "bingkai_kumulatif", "gagal_baca"],
        )
        writer.writeheader()
        writer.writerows(rows)

    verdict = "TIDAK DAPAT DINILAI (sampel terlalu sedikit)"
    if len(rows) >= 6:
        third = len(rows) // 3
        early = sum(r["rss_mb"] for r in rows[:third]) / third
        late = sum(r["rss_mb"] for r in rows[-third:]) / third
        drift = late - early
        drift_per_hour = drift / (total_elapsed / 60) if total_elapsed else 0.0
        verdict = (f"drift {drift:+.1f} MB "
                   f"({drift_per_hour:+.1f} MB/jam) — "
                   f"{'STABIL' if abs(drift_per_hour) < 50 else 'PERLU DITELITI'}")

    print("\n" + "=" * 66)
    print("  HASIL UJI KETAHANAN (NFR-05 / AC-08)")
    print("=" * 66)
    print(f"  Durasi aktual        : {total_elapsed:.1f} menit")
    print(f"  Total bingkai        : {frames_total}")
    print(f"  Kegagalan baca       : {read_failures}")
    print(f"  Total deteksi        : {detections_total}")
    print(f"  RSS awal / akhir     : {baseline_rss:.1f} MB / {final_rss:.1f} MB")
    print(f"  RSS puncak           : {peak_rss:.1f} MB  (NFR-04 target <= 2048 MB)")
    print(f"  Tren memori          : {verdict}")
    print(f"  Crash                : tidak ada")
    print(f"\n  Log terperinci       : {CSV_PATH}")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    sys.exit(main())
