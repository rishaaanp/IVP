import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import glob

# --------------------------------------------------
# CREATE OUTPUT DIRECTORY
# --------------------------------------------------

os.makedirs("outputs", exist_ok=True)


# --------------------------------------------------
# FUNCTION TO LOAD GRAYSCALE IMAGES
# --------------------------------------------------


def load_image(name):
    files = glob.glob(f"images/{name}.*")

    if not files:
        raise FileNotFoundError(f"Could not find {name} in the images folder!")

    image = cv2.imread(files[0], cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Could not read {files[0]}")

    return image


# --------------------------------------------------
# FUNCTION TO DISPLAY AND SAVE IMAGES
# --------------------------------------------------


def display_images(images, filename, figsize=(15, 8)):
    plt.figure(figsize=figsize)

    for i, (img, title) in enumerate(images):
        plt.subplot(2, 3, i + 1)
        plt.imshow(img, cmap="gray")
        plt.title(title)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(f"outputs/{filename}", dpi=150)
    plt.show()


# ==================================================
# PART 1: 2D DFT AND INVERSE DFT
# ==================================================

print("\nPART 1: 2D DISCRETE FOURIER TRANSFORM")
print("--------------------------------------")

original = load_image("cameraman")

print("Grayscale image loaded successfully!")
print("Image shape:", original.shape)

# Apply 2D DFT
dft = np.fft.fft2(original)

# Shift zero frequency to the center
dft_shift = np.fft.fftshift(dft)

# Calculate magnitude spectrum
magnitude_spectrum = 20 * np.log(np.abs(dft_shift) + 1)

# Apply inverse DFT
inverse_dft = np.fft.ifft2(dft)

reconstructed = np.abs(inverse_dft)

# Calculate reconstruction error
reconstruction_error = np.mean(np.abs(original.astype(float) - reconstructed))

print("\nDFT completed successfully!")
print("Inverse DFT completed successfully!")
print(f"Reconstruction error: {reconstruction_error:.12e}")

display_images(
    [
        (original, "Original Image"),
        (magnitude_spectrum, "DFT Magnitude Spectrum"),
        (reconstructed, "Inverse DFT"),
    ],
    "dft_results.png",
)


# ==================================================
# PART 2: FREQUENCY DOMAIN FILTERING
# ==================================================

print("\nPART 2: FREQUENCY DOMAIN FILTERING")
print("----------------------------------")

# Apply DFT and shift
rows, cols = original.shape
crow, ccol = rows // 2, cols // 2

dft = np.fft.fft2(original)
dft_shift = np.fft.fftshift(dft)

# Create distance matrix from frequency center
y, x = np.ogrid[:rows, :cols]

distance = np.sqrt((x - ccol) ** 2 + (y - crow) ** 2)

# --------------------------------------------------
# LOW-PASS FILTER
# --------------------------------------------------

D0 = 30

low_pass_mask = np.zeros((rows, cols), np.float32)
low_pass_mask[distance <= D0] = 1

low_pass_dft = dft_shift * low_pass_mask

low_pass_result = np.fft.ifft2(np.fft.ifftshift(low_pass_dft))

low_pass_result = np.abs(low_pass_result)


# --------------------------------------------------
# HIGH-PASS FILTER
# --------------------------------------------------

high_pass_mask = 1 - low_pass_mask

high_pass_dft = dft_shift * high_pass_mask

high_pass_result = np.fft.ifft2(np.fft.ifftshift(high_pass_dft))

high_pass_result = np.abs(high_pass_result)


# --------------------------------------------------
# BAND-PASS FILTER
# --------------------------------------------------

D_low = 20
D_high = 70

band_pass_mask = np.zeros((rows, cols), np.float32)

band_pass_mask[(distance >= D_low) & (distance <= D_high)] = 1

band_pass_dft = dft_shift * band_pass_mask

band_pass_result = np.fft.ifft2(np.fft.ifftshift(band_pass_dft))

band_pass_result = np.abs(band_pass_result)


# Display frequency filtering results

display_images(
    [
        (original, "Original Image"),
        (low_pass_result, "Low-Pass Filter"),
        (high_pass_result, "High-Pass Filter"),
        (band_pass_result, "Band-Pass Filter"),
        (low_pass_mask, "Low-Pass Mask"),
        (band_pass_mask, "Band-Pass Mask"),
    ],
    "frequency_filtering.png",
)

# Save filtered images
cv2.imwrite("outputs/low_pass.png", np.uint8(np.clip(low_pass_result, 0, 255)))

cv2.imwrite("outputs/high_pass.png", np.uint8(np.clip(high_pass_result, 0, 255)))

cv2.imwrite("outputs/band_pass.png", np.uint8(np.clip(band_pass_result, 0, 255)))

print("Low-pass filtering completed!")
print("High-pass filtering completed!")
print("Band-pass filtering completed!")


# ==================================================
# PART 3: HOMOMORPHIC FILTERING
# ==================================================

print("\nPART 3: HOMOMORPHIC FILTERING")
print("-----------------------------")

# Load house image
house = load_image("house")

# Convert image to floating point
img = house.astype(np.float32) / 255.0

# --------------------------------------------------
# CREATE UNEVEN ILLUMINATION
# --------------------------------------------------

rows, cols = img.shape

# Create illumination gradient
x_gradient = np.linspace(0.35, 1.0, cols)
y_gradient = np.linspace(0.55, 1.0, rows)

illumination = np.outer(y_gradient, x_gradient)

# Apply uneven illumination
uneven = img * illumination

uneven_image = np.uint8(np.clip(uneven * 255, 0, 255))

# --------------------------------------------------
# HOMOMORPHIC FILTERING
# --------------------------------------------------

# Convert image to floating point
uneven_float = uneven_image.astype(np.float32) / 255.0

# Step 1: Log transformation
log_image = np.log(uneven_float + 1e-6)

# Step 2: Apply 2D Fourier Transform
dft = np.fft.fft2(log_image)
dft_shift = np.fft.fftshift(dft)

# Step 3: Create frequency distance matrix
rows, cols = log_image.shape

crow, ccol = rows // 2, cols // 2

y, x = np.ogrid[:rows, :cols]

distance = np.sqrt((x - ccol) ** 2 + (y - crow) ** 2)

# Step 4: Homomorphic filter parameters
gamma_low = 0.8
gamma_high = 1.5
c = 1.0
D0 = 40

# Step 5: Construct homomorphic filter
homomorphic_filter = (gamma_high - gamma_low) * (
    1 - np.exp(-c * (distance**2) / (D0**2))
) + gamma_low

# Step 6: Apply filter
filtered_dft = dft_shift * homomorphic_filter

# Step 7: Inverse Fourier Transform
filtered_log = np.fft.ifft2(np.fft.ifftshift(filtered_dft))

filtered_log = np.real(filtered_log)

# Step 8: Exponential transformation
enhanced = np.exp(filtered_log)

# Step 9: Normalize output for display
# Percentile clipping prevents extreme values from
# dominating the contrast adjustment.

lower = np.percentile(enhanced, 1)
upper = np.percentile(enhanced, 99)

enhanced = np.clip(enhanced, lower, upper)

enhanced = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)

enhanced = np.uint8(enhanced)

# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

plt.figure(figsize=(15, 8))

results = [
    (house, "Original House Image"),
    (uneven_image, "Uneven Illumination"),
    (enhanced, "Homomorphic Filtered Image"),
    (homomorphic_filter, "Homomorphic Filter Mask"),
]

for i, (image, title) in enumerate(results):
    plt.subplot(2, 2, i + 1)

    if title == "Homomorphic Filter Mask":
        plt.imshow(image, cmap="gray", vmin=gamma_low, vmax=gamma_high)
    else:
        plt.imshow(image, cmap="gray", vmin=0, vmax=255)

    plt.title(title)
    plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/homomorphic_results.png", dpi=150)
plt.show()

# Save output images
cv2.imwrite("outputs/uneven_illumination.png", uneven_image)
cv2.imwrite("outputs/homomorphic_enhanced.png", enhanced)

print("\nHomomorphic filtering completed successfully!")

print("\n========================================")
print("Experiment C - Completed Successfully!")
print("========================================")
