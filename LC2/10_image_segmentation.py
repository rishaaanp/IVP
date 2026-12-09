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
# FUNCTION TO LOAD COLOR IMAGE
# --------------------------------------------------


def load_image(name):
    files = glob.glob(f"images/{name}.*")

    if not files:
        raise FileNotFoundError(f"Could not find {name} in the images folder!")

    image = cv2.imread(files[0], cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Could not read {files[0]}")

    return image


# --------------------------------------------------
# FUNCTION TO DISPLAY AND SAVE IMAGES
# --------------------------------------------------


def display_images(images, filename, figsize=(15, 9)):

    plt.figure(figsize=figsize)

    for i, (img, title) in enumerate(images):

        plt.subplot(2, 3, i + 1)

        if len(img.shape) == 3:
            plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            plt.imshow(img, cmap="gray")

        plt.title(title)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(f"outputs/{filename}", dpi=150)
    plt.show()


# --------------------------------------------------
# LOAD IMAGE
# --------------------------------------------------

print("\nIMAGE SEGMENTATION")
print("------------------")

original = load_image("peppers_color")

gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

print("Image loaded successfully!")
print("Image dimensions:", original.shape)


# ==================================================
# PART 1: THRESHOLDING SEGMENTATION
# ==================================================

print("\nPART 1: THRESHOLDING SEGMENTATION")
print("---------------------------------")

# 1. Global thresholding

_, binary_threshold = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# 2. Otsu thresholding

otsu_value, otsu_threshold = cv2.threshold(
    gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# 3. Adaptive thresholding

adaptive_threshold = cv2.adaptiveThreshold(
    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
)

print("Global thresholding completed!")
print("Otsu threshold value:", otsu_value)
print("Adaptive thresholding completed!")

display_images(
    [
        (original, "Original Color Image"),
        (gray, "Grayscale Image"),
        (binary_threshold, "Global Thresholding"),
        (otsu_threshold, "Otsu Thresholding"),
        (adaptive_threshold, "Adaptive Thresholding"),
    ],
    "thresholding_results.png",
)

cv2.imwrite("outputs/global_threshold.png", binary_threshold)

cv2.imwrite("outputs/otsu_threshold.png", otsu_threshold)

cv2.imwrite("outputs/adaptive_threshold.png", adaptive_threshold)


# ==================================================
# PART 2: REGION-BASED SEGMENTATION
# ==================================================

print("\nPART 2: REGION-BASED SEGMENTATION")
print("---------------------------------")

# Apply Gaussian blur to reduce noise

blurred = cv2.GaussianBlur(gray, (5, 5), 0)

# Apply Otsu thresholding with inverse binary
# to identify foreground objects

_, foreground = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# Remove small noise using morphological opening

kernel = np.ones((3, 3), np.uint8)

opening = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel, iterations=2)

# Identify sure background

sure_background = cv2.dilate(opening, kernel, iterations=3)

# Find sure foreground using distance transform

distance_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)

_, sure_foreground = cv2.threshold(
    distance_transform, 0.4 * distance_transform.max(), 255, 0
)

sure_foreground = np.uint8(sure_foreground)

# Identify unknown regions

unknown = cv2.subtract(sure_background, sure_foreground)

# Create markers for watershed

num_labels, markers = cv2.connectedComponents(sure_foreground)

markers = markers + 1

markers[unknown == 255] = 0

# Apply watershed algorithm

watershed_markers = cv2.watershed(original.copy(), markers)

# Create segmented output

region_result = original.copy()

region_result[watershed_markers == -1] = [0, 0, 255]

print("Watershed region-based segmentation completed!")
print("Number of detected foreground regions:", num_labels - 1)

display_images(
    [
        (original, "Original Image"),
        (foreground, "Initial Foreground"),
        (opening, "Noise Removed"),
        (sure_background, "Sure Background"),
        (sure_foreground, "Sure Foreground"),
        (region_result, "Watershed Segmentation"),
    ],
    "region_segmentation.png",
)

cv2.imwrite("outputs/region_segmentation.png", region_result)


# ==================================================
# PART 3: EDGE-BASED SEGMENTATION
# ==================================================

print("\nPART 3: EDGE-BASED SEGMENTATION")
print("--------------------------------")

# Apply Gaussian blur

edge_blur = cv2.GaussianBlur(gray, (5, 5), 1.4)

# Apply Canny edge detection

canny_edges = cv2.Canny(edge_blur, 50, 150)

# Apply Sobel edge detection

sobel_x = cv2.Sobel(edge_blur, cv2.CV_64F, 1, 0, ksize=3)

sobel_y = cv2.Sobel(edge_blur, cv2.CV_64F, 0, 1, ksize=3)

sobel_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)

sobel_edges = cv2.convertScaleAbs(sobel_magnitude)

# Draw Canny edges on original color image

edge_overlay = original.copy()

edge_overlay[canny_edges > 0] = [0, 0, 255]

print("Canny edge detection completed!")
print("Sobel edge detection completed!")

display_images(
    [
        (original, "Original Color Image"),
        (gray, "Grayscale Image"),
        (edge_blur, "Gaussian Blurred Image"),
        (sobel_edges, "Sobel Edge Detection"),
        (canny_edges, "Canny Edge Detection"),
        (edge_overlay, "Detected Edges on Original"),
    ],
    "edge_segmentation.png",
)

cv2.imwrite("outputs/sobel_edges.png", sobel_edges)

cv2.imwrite("outputs/canny_edges.png", canny_edges)

cv2.imwrite("outputs/edge_overlay.png", edge_overlay)


# ==================================================
# FINAL RESULT
# ==================================================

print("\n======================================")
print("IMAGE SEGMENTATION COMPLETED!")
print("======================================")

print("\nGenerated output files:")
print("1. thresholding_results.png")
print("2. region_segmentation.png")
print("3. edge_segmentation.png")

print("\nAll processed images are saved in the outputs folder.")
