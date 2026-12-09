import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import glob

# ==================================================
# CREATE OUTPUT DIRECTORY
# ==================================================

os.makedirs("outputs", exist_ok=True)


# ==================================================
# FUNCTION TO LOAD COLOR IMAGE
# ==================================================


def load_color_image(name):

    files = glob.glob(f"images/{name}.*")

    if not files:
        raise FileNotFoundError(f"Could not find {name} in the images folder!")

    image = cv2.imread(files[0], cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Could not read {files[0]}")

    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    return image


# ==================================================
# FUNCTION TO DISPLAY IMAGES
# ==================================================


def display_images(images, filename, figsize=(15, 9)):

    plt.figure(figsize=figsize)

    for i, (img, title) in enumerate(images):

        plt.subplot(2, 3, i + 1)

        if len(img.shape) == 2:
            plt.imshow(img, cmap="gray")
        else:
            plt.imshow(img)

        plt.title(title)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(f"outputs/{filename}", dpi=150)
    plt.show()


# ==================================================
# PART 1: RGB, HSI AND YCbCr COLOR SPACE CONVERSION
# ==================================================

print("\nPART 1: COLOR SPACE CONVERSION")
print("--------------------------------")

# Load color image
original = load_color_image("peppers_color")

print("Color image loaded successfully!")
print("Image shape:", original.shape)


# --------------------------------------------------
# RGB COLOR SPACE
# --------------------------------------------------

R = original[:, :, 0]
G = original[:, :, 1]
B = original[:, :, 2]


# --------------------------------------------------
# RGB TO HSI CONVERSION
# --------------------------------------------------


def rgb_to_hsi(image):

    # Normalize RGB values between 0 and 1
    rgb = image.astype(np.float32) / 255.0

    R = rgb[:, :, 0]
    G = rgb[:, :, 1]
    B = rgb[:, :, 2]

    # Intensity
    I = (R + G + B) / 3.0

    # Saturation
    minimum = np.minimum(np.minimum(R, G), B)

    S = np.zeros_like(I)

    nonzero = I > 0

    S[nonzero] = 1 - (minimum[nonzero] / I[nonzero])

    # Hue calculation
    numerator = 0.5 * ((R - G) + (R - B))

    denominator = np.sqrt((R - G) ** 2 + (R - B) * (G - B))

    theta = np.zeros_like(I)

    valid = denominator > 0

    theta[valid] = np.arccos(np.clip(numerator[valid] / denominator[valid], -1, 1))

    H = np.where(B <= G, theta, 2 * np.pi - theta)

    # Convert hue to range 0 to 360 degrees
    H = H * 180 / np.pi

    # Scale saturation and intensity to 0-255
    H = np.clip(H, 0, 360)
    S = np.clip(S * 255, 0, 255)
    I = np.clip(I * 255, 0, 255)

    return H, S, I


H, S, I = rgb_to_hsi(original)


# --------------------------------------------------
# RGB TO YCbCr CONVERSION
# --------------------------------------------------

# OpenCV returns channels in Y, Cr, Cb order.
ycrcb = cv2.cvtColor(original, cv2.COLOR_RGB2YCrCb)

Y = ycrcb[:, :, 0]
Cr = ycrcb[:, :, 1]
Cb = ycrcb[:, :, 2]


# --------------------------------------------------
# DISPLAY COLOR SPACE CONVERSIONS
# --------------------------------------------------

plt.figure(figsize=(15, 10))

plt.subplot(3, 3, 1)
plt.imshow(original)
plt.title("Original RGB Image")
plt.axis("off")

plt.subplot(3, 3, 2)
plt.imshow(R, cmap="gray")
plt.title("Red Channel")
plt.axis("off")

plt.subplot(3, 3, 3)
plt.imshow(G, cmap="gray")
plt.title("Green Channel")
plt.axis("off")

plt.subplot(3, 3, 4)
plt.imshow(B, cmap="gray")
plt.title("Blue Channel")
plt.axis("off")

plt.subplot(3, 3, 5)
plt.imshow(H, cmap="hsv", vmin=0, vmax=360)
plt.title("HSI - Hue")
plt.axis("off")

plt.subplot(3, 3, 6)
plt.imshow(S, cmap="gray")
plt.title("HSI - Saturation")
plt.axis("off")

plt.subplot(3, 3, 7)
plt.imshow(I, cmap="gray")
plt.title("HSI - Intensity")
plt.axis("off")

plt.subplot(3, 3, 8)
plt.imshow(Y, cmap="gray")
plt.title("YCbCr - Y")
plt.axis("off")

plt.subplot(3, 3, 9)
plt.imshow(Cb, cmap="gray")
plt.title("YCbCr - Cb")
plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/color_space_conversion.png", dpi=150)
plt.show()


# Save Cr separately for completeness
cv2.imwrite("outputs/y_channel.png", Y)
cv2.imwrite("outputs/cb_channel.png", Cb)
cv2.imwrite("outputs/cr_channel.png", Cr)

print("RGB conversion completed!")
print("HSI conversion completed!")
print("YCbCr conversion completed!")


# ==================================================
# PART 2: COLOR HISTOGRAM EQUALIZATION
# ==================================================

print("\nPART 2: COLOR HISTOGRAM EQUALIZATION")
print("-------------------------------------")


# --------------------------------------------------
# METHOD 1: EQUALIZE EACH RGB CHANNEL
# --------------------------------------------------

rgb_equalized = np.zeros_like(original)

for channel in range(3):

    rgb_equalized[:, :, channel] = cv2.equalizeHist(original[:, :, channel])


# --------------------------------------------------
# METHOD 2: EQUALIZE LUMINANCE USING YCbCr
# --------------------------------------------------

ycrcb_image = cv2.cvtColor(original, cv2.COLOR_RGB2YCrCb)

# Extract luminance channel
y_channel = ycrcb_image[:, :, 0]

# Apply histogram equalization
y_equalized = cv2.equalizeHist(y_channel)

# Replace original luminance channel
ycrcb_image[:, :, 0] = y_equalized

# Convert back to RGB
ycbcr_equalized = cv2.cvtColor(ycrcb_image, cv2.COLOR_YCrCb2RGB)


# --------------------------------------------------
# DISPLAY HISTOGRAM EQUALIZATION RESULTS
# --------------------------------------------------

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(original)
plt.title("Original Color Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(rgb_equalized)
plt.title("RGB Channel Equalization")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(ycbcr_equalized)
plt.title("YCbCr Luminance Equalization")
plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/color_histogram_equalization.png", dpi=150)
plt.show()


# --------------------------------------------------
# PLOT RGB HISTOGRAMS
# --------------------------------------------------

colors = ["red", "green", "blue"]

plt.figure(figsize=(14, 5))

for channel, color in enumerate(colors):

    plt.hist(
        original[:, :, channel].ravel(),
        bins=256,
        range=(0, 256),
        color=color,
        alpha=0.4,
        label=f"Original {color}",
    )

    plt.hist(
        rgb_equalized[:, :, channel].ravel(),
        bins=256,
        range=(0, 256),
        color=color,
        histtype="step",
        linewidth=1.5,
        label=f"Equalized {color}",
    )

plt.title("RGB Histogram Comparison")
plt.xlabel("Pixel Intensity")
plt.ylabel("Number of Pixels")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/rgb_histogram_comparison.png", dpi=150)
plt.show()


# --------------------------------------------------
# COMPARE LUMINANCE HISTOGRAMS
# --------------------------------------------------

plt.figure(figsize=(12, 5))

plt.hist(
    y_channel.ravel(), bins=256, range=(0, 256), alpha=0.5, label="Original Y Channel"
)

plt.hist(
    y_equalized.ravel(),
    bins=256,
    range=(0, 256),
    alpha=0.5,
    label="Equalized Y Channel",
)

plt.title("YCbCr Luminance Histogram Comparison")
plt.xlabel("Pixel Intensity")
plt.ylabel("Number of Pixels")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/y_histogram_comparison.png", dpi=150)
plt.show()


# Save equalized images
cv2.imwrite("outputs/rgb_equalized.png", cv2.cvtColor(rgb_equalized, cv2.COLOR_RGB2BGR))

cv2.imwrite(
    "outputs/ycbcr_equalized.png", cv2.cvtColor(ycbcr_equalized, cv2.COLOR_RGB2BGR)
)

print("RGB histogram equalization completed!")
print("YCbCr luminance equalization completed!")


# ==================================================
# PART 3: COLOR EDGE DETECTION
# ==================================================

print("\nPART 3: COLOR EDGE DETECTION")
print("-----------------------------")


# --------------------------------------------------
# CONVERT RGB TO GRAYSCALE
# --------------------------------------------------

gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)


# --------------------------------------------------
# SOBEL EDGE DETECTION
# --------------------------------------------------

# Calculate horizontal gradient
sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)

# Calculate vertical gradient
sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

# Calculate gradient magnitude
sobel_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)

# Normalize result
sobel_result = cv2.normalize(sobel_magnitude, None, 0, 255, cv2.NORM_MINMAX)

sobel_result = np.uint8(sobel_result)


# --------------------------------------------------
# CANNY EDGE DETECTION
# --------------------------------------------------

canny_result = cv2.Canny(gray, 100, 200)


# --------------------------------------------------
# DISPLAY EDGE DETECTION RESULTS
# --------------------------------------------------

display_images(
    [
        (original, "Original Color Image"),
        (gray, "Grayscale Image"),
        (sobel_result, "Sobel Edge Detection"),
        (canny_result, "Canny Edge Detection"),
    ],
    "color_edge_detection.png",
)


# --------------------------------------------------
# SAVE EDGE DETECTION RESULTS
# --------------------------------------------------

cv2.imwrite("outputs/grayscale.png", gray)

cv2.imwrite("outputs/sobel_edges.png", sobel_result)

cv2.imwrite("outputs/canny_edges.png", canny_result)


print("Sobel edge detection completed!")
print("Canny edge detection completed!")


# ==================================================
# FINAL RESULT
# ==================================================

print("\n========================================")
print("EXPERIMENT D COMPLETED SUCCESSFULLY!")
print("========================================")

print("\nGenerated output files are stored in:")
print("outputs/")
