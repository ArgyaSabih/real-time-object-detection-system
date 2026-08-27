from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

import config
from src.utils import clamp, ensure_directory


class DetectorError(RuntimeError):
    pass

@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]

    def as_dict(self) -> dict:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "bbox": self.bbox,
        }


class Detector:
    def __init__(
        self,
        model_path: Path = config.MODEL_PATH,
        confidence_threshold: float = config.CONFIDENCE_THRESHOLD,
        iou_threshold: float = config.IOU_THRESHOLD,
        input_size: int = config.INPUT_SIZE,
        max_detections: int = config.MAX_DETECTIONS,
        device: str = config.DEVICE,
        class_filter: Optional[Sequence[int]] = config.CLASS_FILTER,
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size
        self.max_detections = max_detections
        self.device = device
        self.class_filter = list(class_filter) if class_filter else None

        self._model = None
        self._class_names: dict[int, str] = {}


    def load(self) -> "Detector":
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise DetectorError(
                "Pustaka Ultralytics belum terpasang.\n"
                "Jalankan: pip install -r requirements.txt"
            ) from exc

        ensure_directory(self.model_path.parent)
        self.device = self._resolve_device(self.device)

        try:
            self._model = YOLO(str(self.model_path), task="detect")
        except Exception as exc:
            raise DetectorError(
                f"Bobot model '{self.model_path.name}' gagal dimuat dari "
                f"{self.model_path}.\n"
                f"Penyebab: {exc}\n"
                "Langkah pemeriksaan:\n"
                "  - Pastikan koneksi internet aktif pada eksekusi pertama, "
                "karena bobot diunduh sekali ke direktori models/.\n"
                "  - Atau unduh bobot secara manual ke direktori models/ "
                "(lihat README bagian 4.3).\n"
                "  - Apabila varian model tidak dikenali oleh versi Ultralytics "
                "yang terpasang, perbarui pustaka dengan "
                "'pip install -U ultralytics', atau ubah MODEL_NAME pada "
                "config.py ke varian yang tersedia."
            ) from exc

        self._class_names = dict(self._model.names)

        self._warm_up()
        return self

    def _resolve_device(self, requested: str) -> str:
        if requested == "cpu":
            return "cpu"

        try:
            import torch

            if torch.cuda.is_available():
                return requested
        except ImportError:
            pass

        print(
            f"[PERINGATAN] Perangkat '{requested}' tidak tersedia. "
            "Inferensi dialihkan ke CPU."
        )
        return "cpu"

    def _warm_up(self) -> None:
        blank = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        try:
            self._raw_predict(blank)
        except Exception:
            pass

    def detect(self, frame: np.ndarray) -> List[Detection]:
        if self._model is None:
            raise DetectorError("Detector.detect() dipanggil sebelum Detector.load().")

        results = self._raw_predict(frame)
        raw_boxes = self._extract_boxes(results)

        return self.postprocess(
            raw_boxes,
            frame_shape=frame.shape[:2],
            confidence_threshold=self.confidence_threshold,
            class_names=self._class_names,
            max_detections=self.max_detections,
        )

    def _raw_predict(self, frame: np.ndarray):
        return self._model.predict(
            source=frame,
            conf=self.confidence_threshold,   
            iou=self.iou_threshold,           
            imgsz=self.input_size,
            max_det=self.max_detections,
            classes=self.class_filter,        
            device=self.device,               
            verbose=False,
        )

    @staticmethod
    def _extract_boxes(results) -> List[Tuple[float, float, float, float, float, int]]:
        extracted: List[Tuple[float, float, float, float, float, int]] = []

        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue

            coordinates = boxes.xyxy.cpu().numpy()
            confidences = boxes.conf.cpu().numpy()
            class_ids = boxes.cls.cpu().numpy()

            for (x1, y1, x2, y2), confidence, class_id in zip(
                coordinates, confidences, class_ids
            ):
                extracted.append(
                    (float(x1), float(y1), float(x2), float(y2),
                     float(confidence), int(class_id))
                )

        return extracted

    @staticmethod
    def postprocess(
        raw_boxes: Iterable[Tuple[float, float, float, float, float, int]],
        frame_shape: Tuple[int, int],
        confidence_threshold: float,
        class_names: dict,
        max_detections: int = config.MAX_DETECTIONS,
    ) -> List[Detection]:
        height, width = frame_shape
        detections: List[Detection] = []

        for x1, y1, x2, y2, confidence, class_id in raw_boxes:
            if confidence < confidence_threshold:
                continue

            left = int(round(clamp(x1, 0, width - 1)))
            top = int(round(clamp(y1, 0, height - 1)))
            right = int(round(clamp(x2, 0, width - 1)))
            bottom = int(round(clamp(y2, 0, height - 1)))

            if right <= left or bottom <= top:
                continue

            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=class_names.get(class_id, f"class_{class_id}"),
                    confidence=float(confidence),
                    bbox=(left, top, right, bottom),
                )
            )

        detections.sort(key=lambda detection: detection.confidence, reverse=True)
        return detections[:max_detections]


    def set_confidence(self, value: float) -> float:
        self.confidence_threshold = clamp(value, *config.CONFIDENCE_RANGE)
        return self.confidence_threshold

    @property
    def class_names(self) -> dict:
        return dict(self._class_names)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None
