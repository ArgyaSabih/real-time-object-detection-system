""""
Pintasan papan ketik:
    Q / Esc   keluar dari aplikasi
    S         menyimpan tangkapan layar bingkai teranotasi
    H         menampilkan atau menyembunyikan panel informasi
    P         menjeda dan melanjutkan pemrosesan
    + / -     menaikkan atau menurunkan ambang keyakinan
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2

import config
from src.camera import Camera, CameraError
from src.detector import Detector, DetectorError
from src.fps_counter import FPSCounter
from src.utils import ensure_directory, timestamped_name, unique_path
from src.visualizer import Visualizer

EXIT_SUCCESS = 0
EXIT_FAILURE = 1


def _key_to_char(key_code: int) -> str:
    if key_code == -1:
        return ""
    return chr(key_code & 0xFF)


def _save_screenshot(frame) -> Path:
    ensure_directory(config.SCREENSHOT_DIR)
    path = unique_path(config.SCREENSHOT_DIR, timestamped_name())

    cv2.imwrite(
        str(path),
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, config.SCREENSHOT_JPEG_QUALITY],
    )
    return path


def _print_startup_banner(camera: Camera, detector: Detector, elapsed: float) -> None:
    width, height = camera.actual_resolution

    print("=" * 62)
    print("  RTOD - Real-Time Object Detection System")
    print("=" * 62)
    print(f"  Model          : {config.MODEL_PATH.name}")
    print(f"  Perangkat      : {detector.device}")
    print(f"  Kamera         : indeks {camera.index} ({width}x{height})")
    print(f"  Input size     : {detector.input_size}")
    print(f"  Confidence     : {detector.confidence_threshold:.2f}")
    print(f"  IoU (NMS)      : {detector.iou_threshold:.2f}")
    print(f"  Jumlah kelas   : {len(detector.class_names)}")
    print(f"  Inisialisasi   : {elapsed:.2f} detik")
    print("-" * 62)
    print("  [Q] Keluar   [S] Simpan   [H] Panel   [P] Jeda   [+/-] Confidence")
    print("=" * 62)


def run() -> int:
    started_at = time.perf_counter()

    camera = Camera()
    detector = Detector()
    visualizer = Visualizer()
    fps_counter = FPSCounter()

    try:
        config.validate()
        camera.open()          
        detector.load()         
    except (ValueError, CameraError, DetectorError) as exc:
        print(f"\n[GALAT] {exc}\n", file=sys.stderr)
        camera.release()
        return EXIT_FAILURE

    _print_startup_banner(camera, detector, time.perf_counter() - started_at)

    paused = False
    last_annotated = None

    try:
        while True:                                   
            if not paused:
                success, frame = camera.read()     
                if not success:
                    continue

                if config.MIRROR_HORIZONTAL:            
                    frame = cv2.flip(frame, 1)

                detections = detector.detect(frame)     
                fps = fps_counter.update()

                last_annotated = visualizer.draw(       
                    frame,
                    detections,
                    fps=fps,
                    confidence_threshold=detector.confidence_threshold,
                )

            if last_annotated is not None:
                cv2.imshow(config.WINDOW_NAME, last_annotated)  

            key = _key_to_char(cv2.waitKey(config.WAIT_KEY_DELAY_MS))

            if key in config.KEY_QUIT:               
                print("\nPenghentian diminta pengguna. Menutup aplikasi...")
                break

            if key in config.KEY_SCREENSHOT and last_annotated is not None:
                path = _save_screenshot(last_annotated)
                print(f"Tangkapan layar tersimpan: {path}")

            elif key in config.KEY_TOGGLE_HUD:          
                state = "ditampilkan" if visualizer.toggle_hud() else "disembunyikan"
                print(f"Panel informasi {state}.")

            elif key in config.KEY_PAUSE:
                paused = not paused
                if not paused:
                    fps_counter.reset()
                print("Sistem dijeda." if paused else "Sistem dilanjutkan.")

            elif key in config.KEY_CONF_UP:           
                value = detector.set_confidence(
                    detector.confidence_threshold + config.CONFIDENCE_STEP
                )
                print(f"Ambang keyakinan: {value:.2f}")

            elif key in config.KEY_CONF_DOWN:         
                value = detector.set_confidence(
                    detector.confidence_threshold - config.CONFIDENCE_STEP
                )
                print(f"Ambang keyakinan: {value:.2f}")

            if last_annotated is not None and (
                cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
            ):
                print("\nJendela tampilan ditutup. Menutup aplikasi...")
                break

    except KeyboardInterrupt:
        print("\nInterupsi papan ketik diterima. Menutup aplikasi...")

    except (CameraError, DetectorError) as exc:
        print(f"\n[GALAT] {exc}\n", file=sys.stderr)
        return EXIT_FAILURE

    finally:
        camera.release()
        cv2.destroyAllWindows()

    return EXIT_SUCCESS


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()
