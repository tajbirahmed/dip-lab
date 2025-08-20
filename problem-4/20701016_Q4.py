import numpy as np
import cv2
import matplotlib.pyplot as plt

# Detect horizontal and vertical edges in an image using Sobel operators. 
# (Input Image: 'cameraman.tif')
def apply_filter(image, kernel):
    rows, cols = image.shape
    k = kernel.shape[0]
    padding = k // 2

    padded_img = np.zeros((rows + 2 * padding, cols + 2 * padding))
    padded_img[padding : rows + padding, padding : cols + padding] = image.astype(float)

    filtered_img = np.zeros((rows, cols))

    for i in range(rows):
        for j in range(cols):
            region = padded_img[i : i + k, j : j + k]
            filtered_img[i, j] = np.sum(region * kernel)

    return filtered_img

sobel_x = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
], dtype = float)

sobel_y = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
], dtype = float)

img = cv2.imread('20701016_Q4_input.tif', 0)

edges_x = apply_filter(img, sobel_x)
edges_y = apply_filter(img, sobel_y)

edges_magnitude = np.add(np.abs(edges_x), np.abs(edges_y)) # from slide, using Manhattan distance

edges_magnitude = np.clip(edges_magnitude, 0, 255).astype(np.uint8)

plt.figure(figsize=(12, 4))
plt.imshow(edges_magnitude, cmap='gray')
plt.axis('off')
plt.show()

cv2.imwrite('20701016_Q4_output.tif', edges_magnitude)
