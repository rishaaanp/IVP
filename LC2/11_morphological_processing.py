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


# ==================================================
# LOAD IMAGE AND CONVERT TO BINARY
# ==================================================

print("\nIMAGE MORPHOLOGICAL PROCESSING")
print("--------------------------------")

original = load_image("peppers_color")

gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

# Convert grayscale image into binary image using Otsu thresholding

_, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

print("Image loaded successfully!")
print("Image dimensions:", original.shape)


# ==================================================
# PART 1: CREATE STRUCTURING ELEMENT
# ==================================================

print("\nPART 1: STRUCTURING ELEMENT")
print("----------------------------")

# Create a 5x5 rectangular kernel

kernel = np.ones((5, 5), np.uint8)

print("Structuring element:")
print(kernel)


# ==================================================
# PART 2: EROSION
# ==================================================

print("\nPART 2: EROSION")
print("----------------")

erosion = cv2.erode(binary, kernel, iterations=1)

print("Erosion completed!")

cv2.imwrite("outputs/erosion.png", erosion)


# ==================================================
# PART 3: DILATION
# ==================================================

print("\nPART 3: DILATION")
print("-----------------")

dilation = cv2.dilate(binary, kernel, iterations=1)

print("Dilation completed!")

cv2.imwrite("outputs/dilation.png", dilation)


# ==================================================
# PART 4: OPENING
# ==================================================

print("\nPART 4: OPENING")
print("----------------")

opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

print("Opening completed!")

cv2.imwrite("outputs/opening.png", opening)


# ==================================================
# PART 5: CLOSING
# ==================================================

print("\nPART 5: CLOSING")
print("----------------")

closing = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

print("Closing completed!")

cv2.imwrite("outputs/closing.png", closing)


# ==================================================
# DISPLAY ALL RESULTS
# ==================================================

display_images(
    [
        (original, "Original Color Image"),
        (binary, "Binary Image"),
        (erosion, "Erosion"),
        (dilation, "Dilation"),
        (opening, "Opening"),
        (closing, "Closing"),
    ],
    "morphological_results.png",
)


# ==================================================
# FINAL RESULT
# ==================================================

print("\n========================================")
print("MORPHOLOGICAL PROCESSING COMPLETED!")
print("========================================")

print("\nGenerated output files:")

print("1. erosion.png")
print("2. dilation.png")
print("3. opening.png")
print("4. closing.png")
print("5. morphological_results.png")

print("\nAll processed images are saved in the outputs folder.")
