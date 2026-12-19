"""Feature detection algorithms for endoscopic images."""


import numpy as np
import cv2
from scipy.ndimage import maximum_filter



def compute_gradients(image: np.ndarray):
    """
    Compute spatial image derivatives using Sobel kernels.

    Inputs:
        image: RGB (H, W, 3) or grayscale (H, W) image.

    Outputs:
        Ix: Horizontal image derivatives.
        Iy: Vertical image derivatives.

    Both outputs should have the same shape as the input.
    """

    # TODO: Convert image to float32 and normalize to [0, 1]
    image = image.astype(np.float32) / 255.0

    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    sobel_x = sobel_x / np.sum(np.abs(sobel_x))
    sobel_y = sobel_x.T
    #sobel_y = sobel_y / np.sum(np.abs(sobel_y))

    Ix = cv2.filter2D(image, -1, sobel_x)
    Iy = cv2.filter2D(image, -1, sobel_y)

    return Ix, Iy


def compute_structure_tensor(Ix, Iy, sigma=1.5):
    """
    Compute the local structure tensor components.

    Inputs:
        Ix: Horizontal image derivatives.
        Iy: Vertical image derivatives.
        sigma: Gaussian integration standard deviation.

    Outputs:
        Mxx: (H, W)
        Myy: (H, W)
        Mxy: (H, W)
    """

    Ixx = Ix * Ix
    Iyy = Iy * Iy
    Ixy = Ix * Iy

    if Ix.ndim == 3:
        Ixx = np.sum(Ixx, axis=2)
        Iyy = np.sum(Iyy, axis=2)
        Ixy = np.sum(Ixy, axis=2)

    Mxx = cv2.GaussianBlur(Ixx, (0, 0), sigma)
    Myy = cv2.GaussianBlur(Iyy, (0, 0), sigma)
    Mxy = cv2.GaussianBlur(Ixy, (0, 0), sigma)
    return Mxx, Myy, Mxy


def harris_response(Mxx, Myy, Mxy, k=0.04):
    """
    Compute the Harris corner response at every pixel.

    Output:
        response: (H, W) Harris response map.
    """

    det = Mxx * Myy - Mxy*Mxy
    trace = Mxx + Myy
    harris_response = det - k *(trace**2)

    return harris_response

def shi_tomasi_response(Mxx, Myy, Mxy):
    """
    Calculate the minimum eigenvalue of each structure tensor.

    Output:
        response: Minimum eigenvalue map (H, W).
    """

    trace = Mxx + Myy
    discriminant = np.sqrt((Mxx - Myy)**2 + 4*Mxy**2)
    lambda_min = (trace - discriminant) / 2
    return lambda_min

def select_features(response, mask, threshold=0.01, window_size=15, max_features=300):
    """
    Extract strong spatially separated features.

    Inputs:
        response: Feature response map (H, W).
        mask: Valid FOV mask (H, W).
        threshold: Relative response threshold.
        window_size: Local maximum search window.
        max_features: Maximum number of retained features.

    Outputs:
        points: Feature coordinates (N, 2), in (x, y) order.
        scores: Feature responses (N,).
    """

    # TODO: Copy response to avoid modifying original
    response_copy = response.copy()
    # TODO: Exclude locations outside FOV mask
    response_copy[~mask] = 0
    # TODO: Calculate relative response threshold
    max_response = np.max(response_copy)
    if max_response <= 0:   return np.empty((0, 2), dtype=np.float32), np.empty(0)
    threshold_value = threshold * max_response
    # TODO: Find local maxima using maximum_filter
    local_maxima = maximum_filter(response_copy, size=window_size)
    # TODO: Combine threshold and local maxima conditions
    feature_mask = (mask & (response_copy > threshold_value) & (response_copy == local_maxima))
    # TODO: Extract coordinates using np.where
    y, x = np.where(feature_mask)
    points = np.column_stack((x, y))
    # TODO: Extract corresponding scores
    scores = response_copy[feature_mask]
    # TODO: Sort features by score and retain strongest ones
    sorted_indices = np.argsort(scores)[::-1]
    points = points[sorted_indices][:max_features]
    scores = scores[sorted_indices][:max_features]
    return points.astype(np.float32), scores