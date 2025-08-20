import numpy as np
import cv2
import matplotlib.pyplot as plt


# Create a sharpening filter and use it to 
# detect edges in an image. (Input Image: 'cameraman.tif')
def sharpening_filter(image, kernel):
    rows, cols = image.shape
    k = kernel.shape[0]
    padding = k // 2

    padded_img = np.zeros((rows + 2 * padding, cols + 2 * padding))
    padded_img[padding : rows + padding, padding : cols + padding] = image

    filtered_img = np.zeros((rows, cols), dtype = float)

    for i in range(rows):
        for j in range(cols):
            region = padded_img[i : i + k, j : j + k]
            filtered_img[i, j] = np.sum(region * kernel)

    filtered_img = np.clip(filtered_img, 0, 255)
    return filtered_img.astype(np.uint8)

img = cv2.imread('20701016_Q3_input.tif', 0)


edge_kernel = np.array([
    [0, -1, 0],
    [-1, 4, -1],
    [0, -1, 0]
], dtype = float)

edges = sharpening_filter(img, edge_kernel)

plt.figure(figsize=(12, 4))
plt.imshow(edges, cmap='gray')
plt.axis('off')
plt.show()

cv2.imwrite('20701016_Q3_output.jpg', edges)
