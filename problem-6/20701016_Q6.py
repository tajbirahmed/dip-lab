import numpy as np
import cv2
import matplotlib.pyplot as plt

# Design and apply a custom sharpening filter on an image. 
# (Input Image: 'cameraman.tif')
def custom_sharpening_filter(image, kernel):
    rows, cols = image.shape
    k = kernel.shape[0]
    pad = k // 2

    padded_img = np.zeros((rows + 2 * pad, cols + 2 * pad))
    padded_img[pad : rows + pad, pad : cols + pad] = image

    filtered_img = np.zeros((rows, cols), dtype = float)

    for i in range(rows):
        for j in range(cols):
            region = padded_img[i : i + k, j : j + k]
            filtered_img[i, j] = np.sum(region * kernel)

    filtered_img = np.clip(filtered_img, 0, 255)

    return filtered_img.astype(np.uint8)

img = cv2.imread('20701016_Q6_input.tif', 0)

custom_kernel = np.array([
    [-1, -1, -1],
    [-1,  9, -1],
    [-1, -1, -1]
], dtype = float)

sharpened_img = custom_sharpening_filter(img, custom_kernel)

plt.figure(figsize=(12, 4))
plt.imshow(sharpened_img, cmap='gray')
plt.axis('off')
plt.show()

cv2.imwrite('20701016_Q6_output.jpg', sharpened_img)
