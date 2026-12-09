import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Create output directory
os.makedirs("outputs", exist_ok=True)

# --------------------------------------------------
# Load original grayscale image
# --------------------------------------------------

image = cv2.imread("images/cameraman.tif", cv2.IMREAD_GRAYSCALE)

if image is None:
    raise FileNotFoundError("Cameraman image not found in images folder.")

image = image.astype(np.uint8)

print("Original image loaded successfully!")
print("Image shape:", image.shape)


# --------------------------------------------------
# Utility function: PSNR
# --------------------------------------------------


def calculate_psnr(original, processed):
    mse = np.mean((original.astype(np.float32) - processed.astype(np.float32)) ** 2)

    if mse == 0:
        return float("inf")

    return 10 * np.log10((255**2) / mse)


# ==================================================
# E1. IMAGE SUBTRACTION - CHANGE DETECTION
# ==================================================

# Create a second image representing a scene after an event.
# Here, a rectangular object is added to simulate a change.

before_image = image.copy()
after_image = image.copy()

cv2.rectangle(after_image, (300, 150), (420, 280), 220, thickness=-1)

# Absolute image subtraction
difference = cv2.absdiff(before_image, after_image)

# Apply thresholding to highlight changed regions
_, change_mask = cv2.threshold(difference, 30, 255, cv2.THRESH_BINARY)

cv2.imwrite("outputs/before_image.png", before_image)
cv2.imwrite("outputs/after_image.png", after_image)
cv2.imwrite("outputs/change_detection.png", difference)
cv2.imwrite("outputs/change_mask.png", change_mask)

# Display results
plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(before_image, cmap="gray")
plt.title("Before Event")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(after_image, cmap="gray")
plt.title("After Event")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(change_mask, cmap="gray")
plt.title("Detected Changes")
plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/E1_change_detection.png")
plt.show()

print("\nImage subtraction completed successfully!")


# ==================================================
# E2. IMAGE WATERMARKING USING ADDITION/SUBTRACTION
# ==================================================

# Create a watermark containing text
watermark = np.zeros(image.shape, dtype=np.uint8)

cv2.putText(
    watermark, "DIVP LAB", (100, 260), cv2.FONT_HERSHEY_SIMPLEX, 2, 255, 4, cv2.LINE_AA
)

# Add watermark to original image
alpha = 0.25

watermarked_float = image.astype(np.float32) + alpha * watermark.astype(np.float32)

watermarked_image = np.clip(watermarked_float, 0, 255).astype(np.uint8)

# Extract watermark using subtraction
extracted_float = (
    watermarked_image.astype(np.float32) - image.astype(np.float32)
) / alpha

extracted_watermark = np.clip(extracted_float, 0, 255).astype(np.uint8)

cv2.imwrite("outputs/watermark.png", watermark)
cv2.imwrite("outputs/watermarked_image.png", watermarked_image)
cv2.imwrite("outputs/extracted_watermark.png", extracted_watermark)

# Display results
plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(image, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(watermarked_image, cmap="gray")
plt.title("Watermarked Image")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(extracted_watermark, cmap="gray")
plt.title("Extracted Watermark")
plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/E2_watermarking.png")
plt.show()

print("\nImage watermarking completed successfully!")


# ==================================================
# E3. IMAGE AVERAGING TO REDUCE NOISE
# ==================================================

# Generate multiple noisy images
number_of_images = 10
noisy_images = []

np.random.seed(42)

for i in range(number_of_images):

    # Generate Gaussian noise
    noise = np.random.normal(0, 25, image.shape)

    noisy_image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    noisy_images.append(noisy_image)

# Average all noisy images
average_image = np.mean(np.stack(noisy_images, axis=0), axis=0).astype(np.uint8)

# Compare PSNR values
single_noisy_image = noisy_images[0]

psnr_noisy = calculate_psnr(image, single_noisy_image)

psnr_average = calculate_psnr(image, average_image)

cv2.imwrite("outputs/single_noisy_image.png", single_noisy_image)

cv2.imwrite("outputs/averaged_image.png", average_image)

# Display results
plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(image, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(single_noisy_image, cmap="gray")
plt.title("Single Noisy Image")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(average_image, cmap="gray")
plt.title("Averaged Image (10 Frames)")
plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/E3_image_averaging.png")
plt.show()

print("\nImage Averaging Results")
print("------------------------------")
print(f"Number of images averaged: {number_of_images}")
print(f"PSNR of single noisy image: {psnr_noisy:.2f} dB")
print(f"PSNR of averaged image: {psnr_average:.2f} dB")


# ==================================================
# FINAL RESULT
# ==================================================

print("\n====================================")
print("Experiment E - Completed Successfully!")
print("====================================")
