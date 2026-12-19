"""Field-of-view masking for endoscopic images."""

import numpy as np


def create_fov_mask(
    image_shape,
    center,
    radius,
    margin=30
):
    """
    Generate a binary circular field-of-view mask.

    Inputs:
        image_shape: Shape of the original image (H, W, 3).
        center: Circular FOV center (cx, cy), in pixels.
        radius: Circular FOV radius, in pixels.
        margin: Distance to exclude from the boundary, in pixels.

    Output:
        mask: Boolean array of shape (H, W).
    """

    height, width = image_shape[:2]

    cx, cy = center

    y, x = np.ogrid[:height, :width]

    mask = (x - cx)**2 + (y - cy)**2 <= (radius - margin)**2

    return mask