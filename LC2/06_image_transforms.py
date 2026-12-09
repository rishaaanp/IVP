import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Create output directory
os.makedirs("outputs", exist_ok=True)

# --------------------------------------------------
# Load grayscale image
# --------------------------------------------------

image = cv2.imread("images/cameraman.tif", cv2.IMREAD_GRAYSCALE)

if image is None:
    raise FileNotFoundError("Cameraman image not found in images folder.")

image = image.astype(np.float64)

print("Grayscale image loaded successfully!")
print("Image shape:", image.shape)


# ==================================================
# A1. DISCRETE FOURIER TRANSFORM (DFT)
# ==================================================

# Apply 2D Fourier Transform
dft = np.fft.fft2(image)

# Shift zero frequency to the centre
dft_shift = np.fft.fftshift(dft)

# Calculate magnitude spectrum
magnitude_spectrum = 20 * np.log(np.abs(dft_shift) + 1)

# Inverse DFT
inverse_dft = np.fft.ifft2(dft).real

# Display DFT results
plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(image, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(magnitude_spectrum, cmap="gray")
plt.title("DFT Magnitude Spectrum")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(inverse_dft, cmap="gray")
plt.title("Inverse DFT")
plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/A1_DFT.png")
plt.show()

cv2.imwrite(
    "outputs/DFT_magnitude.png",
    cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
)

print("\nDFT completed successfully!")
print("DFT reconstruction error:", np.mean(np.abs(image - inverse_dft)))


# ==================================================
# A2. TWO-DIMENSIONAL Z-TRANSFORM
# ==================================================

# Resize image to 64 x 64 to make the calculation efficient
small_image = cv2.resize(image.astype(np.uint8), (64, 64)).astype(np.float64)

rows, cols = small_image.shape

# Frequency values
omega_x = np.linspace(-np.pi, np.pi, 64)
omega_y = np.linspace(-np.pi, np.pi, 64)

# Select points slightly outside the unit circle
radius = 1.05

z_x = radius * np.exp(1j * omega_x)
z_y = radius * np.exp(1j * omega_y)

# Construct Z-transform matrices
row_indices = np.arange(rows)
col_indices = np.arange(cols)

A = z_x[:, None] ** (-row_indices[None, :])
B = z_y[None, :] ** (-col_indices[:, None])

# Calculate the 2D Z-transform:
# Z(z1,z2) = sum sum f(m,n) z1^(-m) z2^(-n)

z_transform = A @ small_image @ B

# Calculate magnitude spectrum
z_magnitude = np.log1p(np.abs(z_transform))

# Display Z-transform results
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(small_image, cmap="gray")
plt.title("Original Image (64 x 64)")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(
    z_magnitude,
    cmap="gray",
    extent=[-np.pi, np.pi, -np.pi, np.pi],
    origin="lower",
    aspect="auto",
)
plt.title("2D Z-Transform Magnitude")
plt.xlabel("Frequency X")
plt.ylabel("Frequency Y")
plt.colorbar(label="Log Magnitude")

plt.tight_layout()
plt.savefig("outputs/A2_Z_Transform.png")
plt.show()

print("\n2D Z-Transform completed successfully!")


# ==================================================
# A3. KARHUNEN-LOEVE TRANSFORM (KLT)
# ==================================================

# Treat each image row as an observation
# and each column as a feature.

mean_vector = np.mean(image, axis=0)

# Mean-centre the image
centered_image = image - mean_vector

# Calculate covariance matrix
covariance_matrix = np.cov(centered_image, rowvar=False)

# Calculate eigenvalues and eigenvectors
eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)

# Sort eigenvalues in descending order
indices = np.argsort(eigenvalues)[::-1]

eigenvalues = eigenvalues[indices]
eigenvectors = eigenvectors[:, indices]

# Apply KLT
klt_coefficients = centered_image @ eigenvectors

# Retain the first 64 principal components
number_of_components = 64

reduced_coefficients = klt_coefficients[:, :number_of_components]

# Reconstruct image using the selected components
reconstructed_image = (
    reduced_coefficients @ eigenvectors[:, :number_of_components].T
) + mean_vector

# Display KLT results
plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(image, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(np.log1p(np.abs(klt_coefficients)), cmap="gray")
plt.title("KLT Coefficients (Log Magnitude)")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(reconstructed_image, cmap="gray", vmin=0, vmax=255)
plt.title("KLT Reconstruction (64 Components)")
plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/A3_KLT.png")
plt.show()

# Calculate reconstruction error
klt_error = np.mean((image - reconstructed_image) ** 2)

# Calculate percentage of variance retained
total_variance = np.sum(eigenvalues)

retained_variance = (np.sum(eigenvalues[:number_of_components]) / total_variance) * 100

print("\nKLT Results")
print("------------------------------")
print("Number of components:", number_of_components)
print(f"Variance retained: {retained_variance:.2f}%")
print(f"Reconstruction MSE: {klt_error:.2f}")

print("\n====================================")
print("Experiment A - Image Transform Completed!")
print("====================================")
