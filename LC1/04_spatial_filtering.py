import cv2
import numpy as np
import matplotlib.pyplot as plt
import glob
import os

# --------------------------------------------------
# 1. LOAD IMAGE
# --------------------------------------------------

os.makedirs("outputs", exist_ok=True)

image_files = glob.glob("images/cameraman.*")

if not image_files:
    raise FileNotFoundError("Cameraman image not found. Check the images folder.")

image = cv2.imread(image_files[0], cv2.IMREAD_GRAYSCALE)

if image is None:
    raise ValueError("Unable to read the cameraman image.")

image = image.astype(np.uint8)

print("Original image loaded successfully!")
print("Image shape:", image.shape)


# --------------------------------------------------
# 2. NOISE GENERATION
# --------------------------------------------------


def add_salt_pepper_noise(img, amount=0.05):
    """Add salt-and-pepper noise to an image."""
    noisy = img.copy()
    total_pixels = img.size
    number = int(amount * total_pixels)

    # Salt noise (white pixels)
    salt_y = np.random.randint(0, img.shape[0], number // 2)
    salt_x = np.random.randint(0, img.shape[1], number // 2)
    noisy[salt_y, salt_x] = 255

    # Pepper noise (black pixels)
    pepper_y = np.random.randint(0, img.shape[0], number // 2)
    pepper_x = np.random.randint(0, img.shape[1], number // 2)
    noisy[pepper_y, pepper_x] = 0

    return noisy


def add_gaussian_noise(img, mean=0, sigma=25):
    """Add Gaussian noise to an image."""
    noise = np.random.normal(mean, sigma, img.shape)
    noisy = img.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


np.random.seed(42)

sp_noisy = add_salt_pepper_noise(image, amount=0.05)
gaussian_noisy = add_gaussian_noise(image, sigma=25)


# --------------------------------------------------
# 3. APPLY MEAN, MEDIAN AND GAUSSIAN FILTERS
# --------------------------------------------------

# Mean filter
mean_sp = cv2.blur(sp_noisy, (3, 3))
mean_gaussian = cv2.blur(gaussian_noisy, (3, 3))

# Median filter
median_sp = cv2.medianBlur(sp_noisy, 3)
median_gaussian = cv2.medianBlur(gaussian_noisy, 3)

# Gaussian filter
gaussian_sp = cv2.GaussianBlur(sp_noisy, (3, 3), 0)
gaussian_gaussian = cv2.GaussianBlur(gaussian_noisy, (3, 3), 0)


# --------------------------------------------------
# 4. PSNR CALCULATION
# --------------------------------------------------


def calculate_psnr(original, processed):
    mse = np.mean((original.astype(np.float32) - processed.astype(np.float32)) ** 2)

    if mse == 0:
        return float("inf")

    return 10 * np.log10((255**2) / mse)


print("\nDENOISING RESULTS (PSNR)")
print("-" * 55)

results = {
    "Salt-Pepper - Mean": mean_sp,
    "Salt-Pepper - Median": median_sp,
    "Salt-Pepper - Gaussian": gaussian_sp,
    "Gaussian Noise - Mean": mean_gaussian,
    "Gaussian Noise - Median": median_gaussian,
    "Gaussian Noise - Gaussian": gaussian_gaussian,
}

for name, result in results.items():
    print(f"{name}: {calculate_psnr(image, result):.2f} dB")


# --------------------------------------------------
# 5. DISPLAY NOISE FILTERING RESULTS
# --------------------------------------------------

plt.figure(figsize=(14, 9))

images = [
    image,
    sp_noisy,
    mean_sp,
    median_sp,
    gaussian_sp,
    image,
    gaussian_noisy,
    mean_gaussian,
    median_gaussian,
    gaussian_gaussian,
]

titles = [
    "Original Image",
    "Salt and Pepper Noise",
    "Mean Filter",
    "Median Filter",
    "Gaussian Filter",
    "Original Image",
    "Gaussian Noise",
    "Mean Filter",
    "Median Filter",
    "Gaussian Filter",
]

for i in range(len(images)):
    plt.subplot(2, 5, i + 1)
    plt.imshow(images[i], cmap="gray", vmin=0, vmax=255)
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/spatial_denoising_comparison.png")
plt.show()


# --------------------------------------------------
# 6. CUSTOM SHARPENING FILTER
# --------------------------------------------------

# Gaussian blur is used to create a smooth version.
blurred = cv2.GaussianBlur(image, (5, 5), 1.0)

# Unsharp masking:
# Original + alpha * (Original - Blurred)
alpha = 1.5

detail_mask = cv2.subtract(image, blurred)

sharpened = cv2.addWeighted(image, 1.0, detail_mask, alpha, 0)

print("\nCustom sharpening filter applied successfully!")

plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(image, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(blurred, cmap="gray")
plt.title("Gaussian Blurred Image")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(sharpened, cmap="gray")
plt.title("Sharpened Image")
plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/custom_sharpening.png")
plt.show()

cv2.imwrite("outputs/sharpened_image.png", sharpened)


# --------------------------------------------------
# 7. LAPLACIAN OPERATORS
# --------------------------------------------------

# 4-connected Laplacian operator
laplacian_4 = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32)

# 8-connected Laplacian operator
laplacian_8 = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float32)

# Apply the two operators
edge_4 = cv2.filter2D(image, cv2.CV_32F, laplacian_4)

edge_8 = cv2.filter2D(image, cv2.CV_32F, laplacian_8)

# Convert absolute edge responses to displayable images
edge_4_display = cv2.convertScaleAbs(edge_4)
edge_8_display = cv2.convertScaleAbs(edge_8)

# Optional: Laplacian sharpening
sharp_4 = np.clip(image.astype(np.float32) + edge_4, 0, 255).astype(np.uint8)

sharp_8 = np.clip(image.astype(np.float32) + edge_8, 0, 255).astype(np.uint8)


# --------------------------------------------------
# 8. DISPLAY LAPLACIAN RESULTS
# --------------------------------------------------

plt.figure(figsize=(12, 8))

lap_images = [image, edge_4_display, edge_8_display, sharp_4, sharp_8]

lap_titles = [
    "Original Image",
    "4-Connected Laplacian",
    "8-Connected Laplacian",
    "Sharpened using 4-Connected",
    "Sharpened using 8-Connected",
]

for i in range(len(lap_images)):
    plt.subplot(2, 3, i + 1)
    plt.imshow(lap_images[i], cmap="gray")
    plt.title(lap_titles[i])
    plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/laplacian_comparison.png")
plt.show()


# --------------------------------------------------
# 9. SAVE OUTPUTS
# --------------------------------------------------

cv2.imwrite("outputs/salt_pepper_noise.png", sp_noisy)
cv2.imwrite("outputs/gaussian_noise.png", gaussian_noisy)

cv2.imwrite("outputs/mean_salt_pepper.png", mean_sp)
cv2.imwrite("outputs/median_salt_pepper.png", median_sp)
cv2.imwrite("outputs/gaussian_filter_salt_pepper.png", gaussian_sp)

cv2.imwrite("outputs/mean_gaussian_noise.png", mean_gaussian)
cv2.imwrite("outputs/median_gaussian_noise.png", median_gaussian)
cv2.imwrite("outputs/gaussian_filter_gaussian_noise.png", gaussian_gaussian)

cv2.imwrite("outputs/laplacian_4_connected.png", edge_4_display)
cv2.imwrite("outputs/laplacian_8_connected.png", edge_8_display)

print("\nExperiment D - Spatial Filtering Completed!")
print("All output images saved in the outputs folder.")
