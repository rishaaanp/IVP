import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import glob

# Create output directory
os.makedirs("outputs", exist_ok=True)

# Load Cameraman image
files = glob.glob("images/cameraman.*")

if not files:
    raise FileNotFoundError("Cameraman image not found in images folder")

image = cv2.imread(files[0], cv2.IMREAD_GRAYSCALE)

if image is None:
    raise ValueError("Unable to read the image")


# Image Negative Function
def image_negative(img):
    return 255 - img


# A1: Negative of original grayscale image
negative = image_negative(image)

# A2: Generate low contrast and high contrast images
low_contrast = np.clip(image.astype(np.float32) * 0.35 + 90, 0, 255).astype(np.uint8)

high_contrast = np.clip(
    (image.astype(np.float32) - 127.5) * 1.7 + 127.5, 0, 255
).astype(np.uint8)

# Apply negative transformation
low_negative = image_negative(low_contrast)
high_negative = image_negative(high_contrast)

# Save all images
cv2.imwrite("outputs/original.png", image)
cv2.imwrite("outputs/negative.png", negative)
cv2.imwrite("outputs/low_contrast.png", low_contrast)
cv2.imwrite("outputs/low_contrast_negative.png", low_negative)
cv2.imwrite("outputs/high_contrast.png", high_contrast)
cv2.imwrite("outputs/high_contrast_negative.png", high_negative)

# A1: Display original and negative
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(image, cmap="gray")
plt.title("Original Grayscale Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(negative, cmap="gray")
plt.title("Negative Image")
plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/A1_negative.png")
plt.show()

# A2: Compare low and high contrast images
fig, axes = plt.subplots(2, 2, figsize=(10, 9))

images = [
    (low_contrast, "Low Contrast"),
    (low_negative, "Low Contrast Negative"),
    (high_contrast, "High Contrast"),
    (high_negative, "High Contrast Negative"),
]

for ax, (img, title) in zip(axes.flat, images):
    ax.imshow(img, cmap="gray")
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.savefig("outputs/A2_contrast_comparison.png")
plt.show()

# A3: Compare histograms
plt.figure(figsize=(10, 5))

plt.hist(
    image.ravel(), bins=256, range=(0, 256), color="blue", alpha=0.6, label="Original"
)

plt.hist(
    negative.ravel(), bins=256, range=(0, 256), color="red", alpha=0.6, label="Negative"
)

plt.title("Histogram: Original vs Negative")
plt.xlabel("Pixel Intensity")
plt.ylabel("Number of Pixels")
plt.legend()

plt.tight_layout()
plt.savefig("outputs/A3_histogram.png")
plt.show()

# Print statistical comparison
print("Original Mean Intensity:", np.mean(image))
print("Negative Mean Intensity:", np.mean(negative))
print("Original Standard Deviation:", np.std(image))
print("Negative Standard Deviation:", np.std(negative))

print("\nExperiment A completed successfully!")
