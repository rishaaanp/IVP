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
    raise ValueError("Unable to read image")

# --------------------------------------------------
# B1: Create an image with low gray-level values
# --------------------------------------------------

# Compress original intensities into the range 0-60
low_image = (image.astype(np.float32) * (60 / 255)).astype(np.uint8)


# --------------------------------------------------
# Log Transformation Function
# --------------------------------------------------


def log_transform(img, c):
    img_float = img.astype(np.float32)

    transformed = c * np.log1p(img_float)

    # Clip values to valid 8-bit range
    transformed = np.clip(transformed, 0, 255)

    return transformed.astype(np.uint8)


# --------------------------------------------------
# B1: Apply Log Transformation
# --------------------------------------------------

# Standard scaling constant for 8-bit images
c_standard = 255 / np.log1p(255)

log_image = log_transform(low_image, c_standard)

cv2.imwrite("outputs/B1_low_intensity.png", low_image)
cv2.imwrite("outputs/B1_log_transformed.png", log_image)

# Display original and transformed images
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(low_image, cmap="gray", vmin=0, vmax=255)
plt.title("Low Gray-Level Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(log_image, cmap="gray", vmin=0, vmax=255)
plt.title("Log Transformed Image")
plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/B1_log_comparison.png")
plt.show()


# --------------------------------------------------
# B2: Analyse enhancement of dark details
# --------------------------------------------------

plt.figure(figsize=(10, 5))

plt.hist(
    low_image.ravel(),
    bins=256,
    range=(0, 256),
    alpha=0.6,
    label="Before Log Transformation",
)

plt.hist(
    log_image.ravel(),
    bins=256,
    range=(0, 256),
    alpha=0.6,
    label="After Log Transformation",
)

plt.title("Histogram Before and After Log Transformation")
plt.xlabel("Pixel Intensity")
plt.ylabel("Number of Pixels")
plt.legend()

plt.tight_layout()
plt.savefig("outputs/B2_log_histogram.png")
plt.show()


# --------------------------------------------------
# B3: Experiment with different values of c
# --------------------------------------------------

c_values = [20, 40, 60]

fig, axes = plt.subplots(1, 4, figsize=(16, 5))

axes[0].imshow(low_image, cmap="gray", vmin=0, vmax=255)
axes[0].set_title("Original Low-Intensity")

for ax in axes:
    ax.axis("off")

for i, c in enumerate(c_values):
    result = log_transform(low_image, c)

    axes[i + 1].imshow(result, cmap="gray", vmin=0, vmax=255)
    axes[i + 1].set_title(f"Log Transform (c={c})")

    cv2.imwrite(f"outputs/B3_log_c_{c}.png", result)

plt.tight_layout()
plt.savefig("outputs/B3_constant_comparison.png")
plt.show()


# --------------------------------------------------
# Print numerical observations
# --------------------------------------------------

print("Original Low-Intensity Image")
print("Minimum:", np.min(low_image))
print("Maximum:", np.max(low_image))
print("Mean:", np.mean(low_image))

print("\nStandard c value:", c_standard)

print("\nResults for different c values:")

for c in c_values:
    result = log_transform(low_image, c)

    print(
        f"c = {c}: "
        f"Minimum = {np.min(result)}, "
        f"Maximum = {np.max(result)}, "
        f"Mean = {np.mean(result):.2f}"
    )

print("\nExperiment B - Log Transformation Completed!")
