import cv2
import numpy as np
import matplotlib.pyplot as plt


# Binarize a gray level image and use erosion to shrink 
# white regions in the image. (Input Image: 'cameraman.tif')

img = cv2.imread('20701016_Q16_input.tif', 0)

threshold = 128
binary = np.where(img >= threshold, 255, 0).astype(np.uint8)

def erode(binary_img):
    h, w = binary_img.shape
    eroded = np.zeros((h, w), dtype=np.uint8)
    
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            region = binary_img[i-1:i+2, j-1:j+2]
            if np.all(region == 255):
                eroded[i, j] = 255

    return eroded

eroded = erode(binary)

plt.figure(figsize=(12, 4))
plt.imshow(eroded, cmap='gray')
plt.axis('off')
plt.show()

cv2.imwrite('20701016_Q16_output.jpg', eroded)