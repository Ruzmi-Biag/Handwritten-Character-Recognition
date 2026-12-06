
import os
import cv2
import matplotlib.pyplot as plt

from src.preprocessing import preprocess_image

# Input and output paths
image_path = "input/handwriting.jpg"

os.makedirs("output", exist_ok=True)

# Process image
data = preprocess_image(image_path)

print("Image processing completed!")
print("Detected regions:", data["count"])

# Save processed images
for name, image in data.items():

    if name != "count":

        cv2.imwrite(
            f"output/{name}.jpg",
            image
        )

# Display results
titles = [
    "Original",
    "Grayscale",
    "Gaussian Blur",
    "Otsu Thresholding",
    "Morphological Closing",
    "Morphological Opening",
    "Detected Regions"
]

images = [
    data["original"],
    data["grayscale"],
    data["blur"],
    data["threshold"],
    data["closing"],
    data["opening"],
    data["result"]
]

plt.figure(figsize=(15, 10))

for i in range(len(images)):

    plt.subplot(3, 3, i + 1)

    if len(images[i].shape) == 3:
        plt.imshow(
            cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB)
        )
    else:
        plt.imshow(images[i], cmap="gray")

    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()

print("Results saved in output folder!")
