"""Inspect an ESS-IO endoscopic sequence."""

import matplotlib.pyplot as plt

from src.dataset import (
    get_image_paths,
    load_image,
    get_timestamp
)


def main():

    sequence = "Left1End"

    image_paths = get_image_paths(sequence)

    print("Number of images:", len(image_paths))

    if not image_paths:
        raise ValueError("No images found")

    first_image = load_image(image_paths[0])
    timestamp = get_timestamp(image_paths[0])

    print("Timestamp:", timestamp)
    print("Image dimensions:", first_image.shape)

    plt.imshow(first_image)
    plt.title("First endoscopic frame")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    main()