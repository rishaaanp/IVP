import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import glob

# Create output directory
os.makedirs("outputs", exist_ok=True)

# --------------------------------------------------
# Load original Cameraman image
# --------------------------------------------------

files = glob.glob("images/cameraman.*")

if not files:
    raise FileNotFoundError("Cameraman image not found!")

image = cv2.imread(files[0], cv2.IMREAD_GRAYSCALE)

if image is None:
    raise ValueError("Unable to read Cameraman image")


# --------------------------------------------------
# C1: Power-Law Transformation Function
# --------------------------------------------------


def power_law_transform(img, gamma):
    # Normalize pixel values between 0 and 1
    normalized = img.astype(np.float32) / 255.0

    # Apply power-law transformation
    transformed = np.power(normalized, gamma)

    # Convert back to 8-bit range
    result = np.clip(transformed * 255, 0, 255)

    return result.astype(np.uint8)


# Different gamma values
gamma_values = [0.4, 1.0, 2.2]

# Display original and transformed images
fig, axes = plt.subplots(1, 4, figsize=(16, 5))

axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
axes[0].set_title("Original")

for ax in axes:
    ax.axis("off")

for i, gamma in enumerate(gamma_values):
    result = power_law_transform(image, gamma)

    axes[i + 1].imshow(result, cmap="gray", vmin=0, vmax=255)
    axes[i + 1].set_title(f"Gamma = {gamma}")

    cv2.imwrite(f"outputs/C1_gamma_{gamma}.png", result)

plt.tight_layout()
plt.savefig("outputs/C1_gamma_comparison.png")
plt.show()


# --------------------------------------------------
# C2: Apply Transformation to Different Contrast Images
# --------------------------------------------------

# Create low-contrast image
low_contrast = np.clip(image.astype(np.float32) * 0.4 + 50, 0, 255).astype(np.uint8)

# Create high-contrast image
high_contrast = np.clip(
    (image.astype(np.float32) - 127.5) * 1.8 + 127.5, 0, 255
).astype(np.uint8)

contrast_images = [("Low Contrast", low_contrast), ("High Contrast", high_contrast)]

fig, axes = plt.subplots(2, 4, figsize=(14, 8))

for row, (name, img) in enumerate(contrast_images):

    axes[row, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
    axes[row, 0].set_title(name)
    axes[row, 0].axis("off")

    for col, gamma in enumerate(gamma_values):
        result = power_law_transform(img, gamma)

        axes[row, col + 1].imshow(result, cmap="gray", vmin=0, vmax=255)

        axes[row, col + 1].set_title(f"Gamma = {gamma}")
        axes[row, col + 1].axis("off")

        cv2.imwrite(f"outputs/C2_{name.replace(' ', '_')}_gamma_{gamma}.png", result)

plt.tight_layout()
plt.savefig("outputs/C2_contrast_comparison.png")
plt.show()


# --------------------------------------------------
# C3: Plot Gamma Transformation Curves
# --------------------------------------------------

r = np.linspace(0, 1, 256)

plt.figure(figsize=(8, 6))

for gamma in gamma_values:
    s = np.power(r, gamma)
    plt.plot(r, s, label=f"Gamma = {gamma}")

plt.plot([0, 1], [0, 1], "--", label="Identity line")

plt.title("Power-Law Transformation Curves")
plt.xlabel("Normalized Input Intensity")
plt.ylabel("Normalized Output Intensity")
plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig("outputs/C3_gamma_curves.png")
plt.show()


# --------------------------------------------------
# C4: Medical, Satellite and Natural Images
# --------------------------------------------------

# Put these images inside the images folder.
# Cameraman is used as the natural image if natural.jpg
# is not available.

image_types = {
    "Natural": ["natural.*", "house.*"],
    "Medical": ["medical.*"],
    "Satellite": ["satellite.*", "aerial.*"],
}

for category, patterns in image_types.items():

    selected_file = None

    for pattern in patterns:
        matches = glob.glob(f"images/{pattern}")

        if matches:
            selected_file = matches[0]
            break

    if selected_file is None:
        print(f"\n{category} image not found. Skipping.")
        continue

    img = cv2.imread(selected_file, cv2.IMREAD_GRAYSCALE)

    if img is None:
        print(f"\nUnable to read {category} image. Skipping.")
        continue

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))

    axes[0].imshow(img, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(f"{category} Original")
    axes[0].axis("off")

    for i, gamma in enumerate(gamma_values):

        result = power_law_transform(img, gamma)

        axes[i + 1].imshow(result, cmap="gray", vmin=0, vmax=255)

        axes[i + 1].set_title(f"Gamma = {gamma}")
        axes[i + 1].axis("off")

        cv2.imwrite(f"outputs/C4_{category}_gamma_{gamma}.png", result)

    plt.tight_layout()
    plt.savefig(f"outputs/C4_{category}_comparison.png")
    plt.show()

    print(f"{category} image processed successfully!")


# --------------------------------------------------
# Print Numerical Results
# --------------------------------------------------

print("\nGamma Transformation Results")

for gamma in gamma_values:
    result = power_law_transform(image, gamma)

    print(
        f"Gamma = {gamma}: "
        f"Mean intensity = {np.mean(result):.2f}, "
        f"Minimum = {np.min(result)}, "
        f"Maximum = {np.max(result)}"
    )

print("\nExperiment C - Power-Law Transformation Completed!")
