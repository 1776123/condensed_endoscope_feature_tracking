"""Utilities for loading ESS-IO endoscopic images."""

from pathlib import Path

import cv2
import numpy as np

from config import ESS_IO_PATH


def get_image_paths(sequence: str) -> list[Path]:
    """Return image paths sorted chronologically."""

    image_dir = (
        ESS_IO_PATH
        / "01_endoscope"
        / "00_endoscope_imgs"
        / sequence
        / "colorimage"
    )

    if not image_dir.is_dir():
        raise FileNotFoundError(image_dir)

    image_paths = sorted(
        image_dir.glob("*.jpg"),
        key=lambda path: int(path.stem)
    )

    return image_paths


def load_image(image_path: Path) -> np.ndarray:
    """Load an endoscopic image in RGB format."""

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot load {image_path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def get_timestamp(image_path: Path) -> int:
    """Return the image acquisition timestamp in nanoseconds."""

    return int(image_path.stem)