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
# LOAD REFERENCE IMAGE
# --------------------------------------------------

print("\nIMAGE REGISTRATION")
print("------------------")

reference = load_image("peppers_color")

height, width = reference.shape[:2]

print("Reference image loaded successfully!")
print("Image dimensions:", reference.shape)


# ==================================================
# PART 1: CREATE A MODIFIED IMAGE
# ==================================================

print("\nPART 1: CREATING MODIFIED IMAGE")
print("--------------------------------")

# Create a rotation and scaling transformation

center = (width // 2, height // 2)

rotation_matrix = cv2.getRotationMatrix2D(
    center, 8, 0.95  # Rotation angle  # Scaling factor
)

# Add translation

rotation_matrix[0, 2] += 15
rotation_matrix[1, 2] += 10

# Generate the modified image

moving = cv2.warpAffine(reference, rotation_matrix, (width, height))

print("Modified image created successfully!")


# ==================================================
# PART 2: FEATURE DETECTION USING ORB
# ==================================================

print("\nPART 2: ORB FEATURE DETECTION")
print("------------------------------")

# Convert images to grayscale

reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)

moving_gray = cv2.cvtColor(moving, cv2.COLOR_BGR2GRAY)

# Create ORB detector

orb = cv2.ORB_create(nfeatures=3000)

# Detect keypoints and descriptors

keypoints1, descriptors1 = orb.detectAndCompute(reference_gray, None)

keypoints2, descriptors2 = orb.detectAndCompute(moving_gray, None)

print("Reference keypoints:", len(keypoints1))
print("Modified image keypoints:", len(keypoints2))


# ==================================================
# PART 3: FEATURE MATCHING
# ==================================================

print("\nPART 3: FEATURE MATCHING")
print("-------------------------")

# Create Brute Force matcher

bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

# Match descriptors using KNN

matches = bf.knnMatch(descriptors2, descriptors1, k=2)

# Apply Lowe's ratio test

good_matches = []

for pair in matches:

    if len(pair) == 2:

        m, n = pair

        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

print("Total matches:", len(matches))
print("Good matches:", len(good_matches))


# Display feature matches

match_image = cv2.drawMatches(
    moving,
    keypoints2,
    reference,
    keypoints1,
    good_matches[:50],
    None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
)


# ==================================================
# PART 4: FIND HOMOGRAPHY MATRIX
# ==================================================

print("\nPART 4: HOMOGRAPHY ESTIMATION")
print("------------------------------")

if len(good_matches) < 4:
    raise RuntimeError("Not enough feature matches for image registration!")

# Extract matched feature coordinates

source_points = np.float32([keypoints2[m.queryIdx].pt for m in good_matches]).reshape(
    -1, 1, 2
)

destination_points = np.float32(
    [keypoints1[m.trainIdx].pt for m in good_matches]
).reshape(-1, 1, 2)

# Calculate homography matrix using RANSAC

homography, mask = cv2.findHomography(
    source_points, destination_points, cv2.RANSAC, 5.0
)

if homography is None:
    raise RuntimeError("Could not calculate homography matrix!")

print("Homography matrix:")
print(homography)

print("Inlier matches:", int(mask.sum()))


# ==================================================
# PART 5: IMAGE REGISTRATION
# ==================================================

print("\nPART 5: IMAGE REGISTRATION")
print("---------------------------")

# Align the modified image with the reference image

registered = cv2.warpPerspective(moving, homography, (width, height))

print("Image registration completed successfully!")


# ==================================================
# PART 6: DIFFERENCE COMPARISON
# ==================================================

print("\nPART 6: IMAGE DIFFERENCE")
print("------------------------")

# Calculate difference before registration

before_difference = cv2.absdiff(reference, moving)

# Calculate difference after registration

after_difference = cv2.absdiff(reference, registered)

# Convert differences to grayscale for display

before_difference_gray = cv2.cvtColor(before_difference, cv2.COLOR_BGR2GRAY)

after_difference_gray = cv2.cvtColor(after_difference, cv2.COLOR_BGR2GRAY)

# Calculate mean absolute error

before_error = np.mean(before_difference_gray)
after_error = np.mean(after_difference_gray)

print("Difference before registration:", before_error)
print("Difference after registration:", after_error)


# ==================================================
# PART 7: DISPLAY RESULTS
# ==================================================

display_images(
    [
        (reference, "Reference Image"),
        (moving, "Modified Image"),
        (registered, "Registered Image"),
        (before_difference_gray, "Difference Before Registration"),
        (after_difference_gray, "Difference After Registration"),
        (cv2.cvtColor(match_image, cv2.COLOR_BGR2RGB), "Feature Matches"),
    ],
    "image_registration_results.png",
    figsize=(16, 10),
)


# ==================================================
# SAVE OUTPUT IMAGES
# ==================================================

cv2.imwrite("outputs/modified_image.png", moving)

cv2.imwrite("outputs/registered_image.png", registered)

cv2.imwrite("outputs/feature_matches.png", match_image)

cv2.imwrite("outputs/difference_before.png", before_difference)

cv2.imwrite("outputs/difference_after.png", after_difference)


# ==================================================
# FINAL RESULT
# ==================================================

print("\n======================================")
print("IMAGE REGISTRATION COMPLETED!")
print("======================================")

print("\nGenerated output files:")
print("1. image_registration_results.png")
print("2. modified_image.png")
print("3. registered_image.png")
print("4. feature_matches.png")
print("5. difference_before.png")
print("6. difference_after.png")

print("\nAll processed images are saved in the outputs folder.")
