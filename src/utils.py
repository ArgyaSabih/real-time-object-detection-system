from __future__ import annotations

import colorsys
from datetime import datetime
from pathlib import Path
from typing import Tuple

import config

_GOLDEN_RATIO_CONJUGATE = 0.618033988749895
_COLOR_CACHE: dict[int, Tuple[int, int, int]] = {}

def get_class_color(class_id: int) -> Tuple[int, int, int]:
    if class_id in _COLOR_CACHE:
        return _COLOR_CACHE[class_id]

    hue = (class_id * _GOLDEN_RATIO_CONJUGATE) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    color = (int(blue * 255), int(green * 255), int(red * 255))

    _COLOR_CACHE[class_id] = color
    return color


def timestamped_name(
    prefix: str = config.SCREENSHOT_PREFIX,
    extension: str = config.SCREENSHOT_EXTENSION,
) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    return f"{prefix}_{stamp}{extension}"


def unique_path(directory: Path, filename: str) -> Path:
    candidate = directory / filename
    if not candidate.exists():
        return candidate

    stem = candidate.stem
    suffix = candidate.suffix
    counter = 1

    while candidate.exists():
        candidate = directory / f"{stem}_{counter}{suffix}"
        counter += 1

    return candidate


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))
