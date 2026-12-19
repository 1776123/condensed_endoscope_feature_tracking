"""Visualize the endoscopic field-of-view mask."""

import matplotlib.pyplot as plt

from src.dataset import get_image_paths, load_image
from src.field_of_view_mask import create_fov_mask
from config import FOV_CENTER, FOV_RADIUS, FOV_MARGIN


def main():

    image_paths = get_image_paths("Left1End")
    image = load_image(image_paths[34270])

    print("Image shape:", image.shape)

    mask = create_fov_mask(
        image.shape,
        FOV_CENTER,
        FOV_RADIUS,
        FOV_MARGIN
    )

    masked_image = image.copy()
    masked_image[~mask] = 0

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    axes[0].imshow(image)
    axes[0].set_title("Original image")

    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("FOV mask")

    axes[2].imshow(masked_image)
    axes[2].set_title("Valid tracking region")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()