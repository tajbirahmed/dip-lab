import cv2
import numpy as np
import matplotlib.pyplot as plt

# Generate a binary image and use closing on a the 
# image to fill small black holes in white regions. 
# (Input Image: 'cameraman.tif')


img = cv2.imread('20701016_Q18_input.tif', 0)

threshold = 128
binary = np.where(img >= threshold, 255, 0).astype(np.uint8)

def dilate(img):
    rows, cols = img.shape
    result = np.zeros((rows, cols), dtype = np.uint8)
    for i in range(1, rows - 1):
        for j in range(1, cols - 1):
            region = img[i - 1 : i + 2, j - 1 : j + 2]
            if np.any(region == 255):
                result[i, j] = 255

    return result

def erode(img):
    rows, cols = img.shape
    result = np.zeros((rows, cols), dtype = np.uint8)
    for i in range(1, rows - 1):
        for j in range(1, cols - 1):
            region = img[i - 1 : i + 2, j - 1 : j + 2]
            if np.all(region == 255):
                result[i, j] = 255

    return result

dilated = dilate(binary)
closed = erode(dilated)

plt.figure(figsize=(12, 4))
plt.imshow(closed, cmap='gray')
plt.axis('off')
plt.show()

cv2.imwrite('20701016_Q18_output.jpg', closed)
