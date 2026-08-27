from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

import config
from src.detector import Detection
from src.utils import get_class_color

_FONT = cv2.FONT_HERSHEY_SIMPLEX


class Visualizer:

    def __init__(
        self,
        show_hud: bool = config.HUD_ENABLED,
        show_help: bool = config.HELP_LINE_ENABLED,
        model_name: str = config.MODEL_DISPLAY_NAME,
    ) -> None:
        self.show_hud = show_hud
        self.show_help = show_help
        self.model_name = model_name

    def draw(
        self,
        frame: np.ndarray,
        detections: Sequence[Detection],
        fps: float = 0.0,
        confidence_threshold: float = config.CONFIDENCE_THRESHOLD,
        paused: bool = False,
    ) -> np.ndarray:
        annotated = frame.copy()

        for detection in detections:
            self._draw_detection(annotated, detection)

        if self.show_hud:
            self._draw_hud(annotated, fps, len(detections), confidence_threshold, paused)

        if self.show_help:
            self._draw_help_line(annotated)

        return annotated

    def _draw_detection(self, frame: np.ndarray, detection: Detection) -> None:
        x1, y1, x2, y2 = detection.bbox
        color = get_class_color(detection.class_id)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, config.BOX_THICKNESS)

        label = f"{detection.class_name} {detection.confidence:.2f}"
        self._draw_label(frame, label, x1, y1, color)

    def _draw_label(
        self,
        frame: np.ndarray,
        label: str,
        x: int,
        y: int,
        color: tuple,
    ) -> None:
        (text_width, text_height), baseline = cv2.getTextSize(
            label, _FONT, config.FONT_SCALE, config.FONT_THICKNESS
        )

        box_height = text_height + baseline + config.LABEL_PADDING
        box_width = text_width + 2 * config.LABEL_PADDING

        top = y - box_height
        if top < 0:                 
            top = y
        bottom = top + box_height

        left = x
        right = left + box_width
        frame_width = frame.shape[1]
        if right > frame_width:        
            left = max(0, frame_width - box_width)
            right = left + box_width

        cv2.rectangle(frame, (left, top), (right, bottom), color, cv2.FILLED)
        cv2.putText(
            frame,
            label,
            (left + config.LABEL_PADDING, bottom - baseline - config.LABEL_PADDING // 2),
            _FONT,
            config.FONT_SCALE,
            config.LABEL_TEXT_COLOR,
            config.FONT_THICKNESS,
            cv2.LINE_AA,
        )

    def _draw_hud(
        self,
        frame: np.ndarray,
        fps: float,
        object_count: int,
        confidence_threshold: float,
        paused: bool,
    ) -> None:
        height = min(config.HUD_HEIGHT, frame.shape[0])

        overlay = frame.copy()
        cv2.rectangle(
            overlay, (0, 0), (frame.shape[1], height), config.HUD_BG_COLOR, cv2.FILLED
        )
        cv2.addWeighted(
            overlay, config.HUD_ALPHA, frame, 1 - config.HUD_ALPHA, 0, dst=frame
        )

        text = (
            f"FPS: {fps:5.1f}  |  Objek: {object_count}  |  "
            f"Model: {self.model_name}  |  Conf: {confidence_threshold:.2f}"
        )
        if paused:
            text += "  |  [JEDA]"

        cv2.putText(
            frame,
            text,
            (8, int(height * 0.7)),
            _FONT,
            config.HUD_FONT_SCALE,
            config.HUD_TEXT_COLOR,
            config.FONT_THICKNESS,
            cv2.LINE_AA,
        )

    def _draw_help_line(self, frame: np.ndarray) -> None:
        cv2.putText(
            frame,
            config.HELP_TEXT,
            (8, frame.shape[0] - 8),
            _FONT,
            config.HELP_FONT_SCALE,
            config.HELP_TEXT_COLOR,
            config.FONT_THICKNESS,
            cv2.LINE_AA,
        )

    def toggle_hud(self) -> bool:
        self.show_hud = not self.show_hud
        return self.show_hud
