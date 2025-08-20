import numpy as np
import cv2
import matplotlib.pyplot as plt

# Perform FFT of an image and visualize 
# its spectrum. (Input Image: 'cameraman.tif')
def center_transform(image):
    image = image.astype(np.float64)
    rows, cols = image.shape
    x = np.arange(rows).reshape(-1, 1)
    y = np.arange(cols).reshape(1, -1)
    mask = (-1) ** (x + y)
    return image * mask

def dft(image):
    rows, cols = image.shape
    F = np.zeros((rows, cols), dtype=complex)

    for u in range(rows):
        for v in range(cols):
            sum_val = 0.0 + 0.0j
            for x in range(rows):
                for y in range(cols):
                    angle = -2j * np.pi * ((u * x) / rows + (v * y) / cols)
                    sum_val += image[x, y] * np.exp(angle)
            F[u, v] = sum_val
    return F

def compute_spectrum(F_uv):
    magnitude = np.abs(F_uv)
    spectrum = np.log(1 + magnitude)
    spectrum = 255 * (spectrum / np.max(spectrum))
    return spectrum.astype(np.uint8)

img = cv2.imread('20701016_Q7_input.tif', 0)
org_shape = img.shape
img = cv2.resize(img, (64, 64))  
centered_img = center_transform(img)

F_uv = dft(centered_img)

spectrum = compute_spectrum(F_uv)

spectrum = cv2.resize(spectrum, org_shape)

plt.figure(figsize=(10, 10))
plt.imshow(spectrum, cmap='gray')
plt.axis('off')
plt.show()

cv2.imwrite('20701016_Q7_output.jpg', spectrum)
