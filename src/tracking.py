"""Structure tensor based feature tracking."""

import numpy as np
import cv2

# Normalizing the structure tensor so that we can use it as a descriptor for matching feats
def normalize_structure_tensor(Mxx, Myy, Mxy, eps=1e-8):
    # Inputs are Mxx, Myy, Mxy: Structure tensor components (H, W) and eps: Small constant to avoid division by zero.
    # The output is the normalized structure tensor of (H, W, 3).
    trace = Mxx + Myy + eps
    tensor = np.stack([Mxx /trace, Myy / trace, np.sqrt(2) * Mxy / trace], axis=-1)
    return tensor.astype(np.float32)

# Getting the patch around a feature of a certain square size which is the patch_radius. The patch is extracted from the structure tensor.
def extract_patch(tensor, point, patch_radius):
    # Input is the tensor: Structure tensor (H, W, 3), point: Feature coordinates (x, y), and patch_radius: Half-size of the square patch.
    # Output is the extracted patch of shape (2*patch_radius + 1, 2*patch_radius + 1, 3).
    x, y = np.round(point).astype(int)
    height, width = tensor.shape[:2]
    r = patch_radius
    if x - r < 0 or x + r >= width or y - r < 0 or y + r >= height:
        return None
    return tensor[y-r:y+r+1,x-r:x+r+1]

# the endpoint matching error which is euclidean dist btw the two candidate points so we can filter out the outliers based on the matching error. The threshold is set to 5 pixels.
def compute_matching_error(patch1, patch2):
    difference = patch1 - patch2
    error = np.mean(np.sum(difference**2, axis=-1))
    return error

# Trying to see among lists of candidate points whihc one is the best match for a defined feature point. best match is the one with the lowest matching error.
def track_feature(tensor1,tensor2, point, patch_radius=7, search_radius=10,mask=None):
    #Inputs are tensor1, tensor2: Structure tensors of two consecutive frames (H, W, 3), point: Feature coordinates (x, y), patch_radius: Half-size of the square patch, search_radius: Half-size of the search region, and mask: Optional valid FOV mask (H, W).
    # Output is the best matching point and its corresponding matching error.
    x, y = np.round(point).astype(int)
    reference = extract_patch(tensor1, point, patch_radius)
    if reference is None:
        return None, np.inf
    r = patch_radius
    s = search_radius
    # Ensure reference patch lies within valid FOV so the filtering processes dont leak into the true image area 
    if mask is not None:
        reference_mask = extract_patch(mask, point, r)
        if reference_mask is None or not reference_mask.all():
            return None, np.inf
    # Extract search region
    search_region = extract_patch(tensor2, point, r + s)
    if search_region is None:
        return None, np.inf
    #SSD for all candidate patch locations
    error_map = cv2.matchTemplate(search_region, reference, cv2.TM_SQDIFF)
    # Convert sum of squared differences to mean per pixel
    error_map /=reference.shape[0] * reference.shape[1]
    error_map = np.maximum(error_map, 0)
    # Reject candidate patches outside valid FOV
    if mask is not None:
        search_mask = extract_patch(mask, point, r + s)
        valid_patches = cv2.matchTemplate(search_mask.astype(np.float32), np.ones((2*r+1, 2*r+1), dtype=np.float32),cv2.TM_CCORR)
        valid_patches = valid_patches >= (2*r+1)**2 - 0.5
        error_map[~valid_patches] = np.inf
    if not np.isfinite(error_map).any():
        return None, np.inf
    # Finding loc of min error
    best_y, best_x = np.unravel_index(np.argmin(error_map),error_map.shape)
    dx = best_x - s
    dy = best_y - s
    best_point = np.array([x + dx, y + dy],dtype=np.float32)
    best_error = error_map[best_y, best_x]
    return best_point, best_error

# Same as prev method but for large scale tracking of all detected feats btw two respective frames
def track_features(tensor1, tensor2,points,patch_radius=7, search_radius=10,mask=None):
    matched_points = np.full(points.shape, np.nan, dtype=np.float32)
    errors = np.full(len(points), np.inf)
    for i, point in enumerate(points):
        match, error = track_feature(tensor1, tensor2, point, patch_radius, search_radius,mask)
        if match is not None:
            matched_points[i] = match
            errors[i] = error
    valid = np.isfinite(errors)
    return matched_points, errors, valid