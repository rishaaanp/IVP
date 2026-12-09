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
# FUNCTION TO LOAD IMAGES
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
# FUNCTION TO CALCULATE ENTROPY
# --------------------------------------------------


def calculate_entropy(image):
    histogram = np.bincount(image.ravel(), minlength=256)

    probabilities = histogram / image.size
    probabilities = probabilities[probabilities > 0]

    entropy = -np.sum(probabilities * np.log2(probabilities))

    return entropy


# --------------------------------------------------
# FUNCTION TO CALCULATE IMAGE STATISTICS
# --------------------------------------------------


def calculate_metrics(image):
    entropy = calculate_entropy(image)
    mean = np.mean(image)
    contrast = np.std(image)

    return entropy, mean, contrast


# --------------------------------------------------
# FUNCTION FOR HISTOGRAM MATCHING
# --------------------------------------------------


def histogram_matching(source, reference):

    source_hist = np.bincount(source.ravel(), minlength=256)

    reference_hist = np.bincount(reference.ravel(), minlength=256)

    source_cdf = np.cumsum(source_hist) / source.size
    reference_cdf = np.cumsum(reference_hist) / reference.size

    lookup_table = np.zeros(256, dtype=np.uint8)

    for pixel_value in range(256):
        lookup_table[pixel_value] = np.argmin(
            np.abs(reference_cdf - source_cdf[pixel_value])
        )

    matched = lookup_table[source]

    return matched


# ==================================================
# PART 1: HISTOGRAM EQUALIZATION AND MATCHING
# ==================================================

print("\nPART 1: HISTOGRAM PROCESSING")
print("--------------------------------")

# Load images
original = load_image("cameraman")
reference = load_image("lake")

print("Original image loaded successfully!")
print("Reference image loaded successfully!")
print("Image shape:", original.shape)

# Histogram Equalization
equalized = cv2.equalizeHist(original)

# Histogram Matching
matched = histogram_matching(original, reference)

# Display images
plt.figure(figsize=(15, 8))

images = [
    (original, "Original Image"),
    (equalized, "Histogram Equalized"),
    (reference, "Reference Image"),
    (matched, "Histogram Matched"),
]

for i, (img, title) in enumerate(images):
    plt.subplot(2, 2, i + 1)
    plt.imshow(img, cmap="gray", vmin=0, vmax=255)
    plt.title(title)
    plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/histogram_images.png")
plt.show()

# Plot histograms
plt.figure(figsize=(12, 5))

plt.hist(original.ravel(), bins=256, range=(0, 256), alpha=0.5, label="Original")

plt.hist(equalized.ravel(), bins=256, range=(0, 256), alpha=0.5, label="Equalized")

plt.hist(reference.ravel(), bins=256, range=(0, 256), alpha=0.5, label="Reference")

plt.hist(matched.ravel(), bins=256, range=(0, 256), alpha=0.5, label="Matched")

plt.title("Histogram Comparison")
plt.xlabel("Pixel Intensity")
plt.ylabel("Number of Pixels")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/histogram_comparison.png")
plt.show()

# Calculate metrics
print("\nHISTOGRAM PROCESSING RESULTS")
print("--------------------------------")

for name, img in [
    ("Original", original),
    ("Equalized", equalized),
    ("Reference", reference),
    ("Matched", matched),
]:

    entropy, mean, contrast = calculate_metrics(img)

    print(f"\n{name} Image:")
    print(f"Entropy: {entropy:.4f} bits")
    print(f"Mean Intensity: {mean:.2f}")
    print(f"Contrast (Std Dev): {contrast:.2f}")

cv2.imwrite("outputs/equalized_image.png", equalized)
cv2.imwrite("outputs/matched_image.png", matched)


# ==================================================
# PART 2: LOW-CONTRAST IMAGE ENHANCEMENT
# ==================================================

print("\n\nPART 2: LOW-CONTRAST ENHANCEMENT")
print("--------------------------------")

# Load natural image
natural = load_image("house")

# Create a low-contrast version
low_contrast = cv2.convertScaleAbs(natural, alpha=0.35, beta=80)

# Apply global histogram equalization
global_enhanced = cv2.equalizeHist(low_contrast)

# Apply CLAHE
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

clahe_enhanced = clahe.apply(low_contrast)

# Display results
plt.figure(figsize=(15, 8))

results = [
    (natural, "Original Natural Image"),
    (low_contrast, "Low Contrast Image"),
    (global_enhanced, "Global Histogram Equalization"),
    (clahe_enhanced, "CLAHE Enhanced Image"),
]

for i, (img, title) in enumerate(results):
    plt.subplot(2, 2, i + 1)
    plt.imshow(img, cmap="gray", vmin=0, vmax=255)
    plt.title(title)
    plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/contrast_enhancement.png")
plt.show()

# Compare histograms
plt.figure(figsize=(12, 5))

for img, label in [
    (natural, "Original"),
    (low_contrast, "Low Contrast"),
    (global_enhanced, "Global Equalization"),
    (clahe_enhanced, "CLAHE"),
]:

    plt.hist(img.ravel(), bins=256, range=(0, 256), alpha=0.4, label=label)

plt.title("Contrast Enhancement Histogram Comparison")
plt.xlabel("Pixel Intensity")
plt.ylabel("Number of Pixels")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/contrast_histograms.png")
plt.show()

# Calculate metrics
print("\nCONTRAST ENHANCEMENT RESULTS")
print("--------------------------------")

for name, img in [
    ("Original", natural),
    ("Low Contrast", low_contrast),
    ("Global Equalization", global_enhanced),
    ("CLAHE", clahe_enhanced),
]:

    entropy, mean, contrast = calculate_metrics(img)

    print(f"\n{name}:")
    print(f"Entropy: {entropy:.4f} bits")
    print(f"Mean Intensity: {mean:.2f}")
    print(f"Contrast (Std Dev): {contrast:.2f}")

# Save output images
cv2.imwrite("outputs/low_contrast.png", low_contrast)
cv2.imwrite("outputs/global_enhanced.png", global_enhanced)
cv2.imwrite("outputs/clahe_enhanced.png", clahe_enhanced)

print("\n========================================")
print("Experiment B - Completed Successfully!")
print("========================================")
