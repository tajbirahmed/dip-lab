import numpy as np
import cv2
import matplotlib.pyplot as plt

def averaging_filter(image, kernel_size):
    rows, cols = image.shape
    k = kernel_size // 2
    
    # Create padded image to handle borders
    padded_img = np.zeros((rows + 2*k, cols + 2*k))
    padded_img[k:rows+k, k:cols+k] = image
    
    filtered_img = np.zeros((rows, cols))
    
    for i in range(rows):
        for j in range(cols):
            neighborhood = padded_img[i:i+kernel_size, j:j+kernel_size]
            filtered_img[i, j] = np.mean(neighborhood)
    
    return filtered_img.astype(np.uint8)

img = cv2.imread('20701016_Q1_input.tif', 0)  # Load as grayscale

filtered_img = averaging_filter(img, 3)

plt.imshow(filtered_img, cmap='gray')
plt.axis('off')
plt.show()

cv2.imwrite('20701016_Q1_output.jpg', filtered_img)