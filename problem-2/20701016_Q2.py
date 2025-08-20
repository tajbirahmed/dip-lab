import numpy as np
import cv2
import matplotlib.pyplot as plt
import math

def create_gaussian_kernel(size, sigma):
    kernel = np.zeros((size, size))
    center = size // 2
    
    for i in range(size):
        for j in range(size):
            x = i - center
            y = j - center
            kernel[i, j] = (1 / (2 * math.pi * sigma ** 2)) * math.exp(- (x ** 2 + y ** 2) / (2 * sigma ** 2))
    
    kernel = kernel / np.sum(kernel)
    return kernel

def apply_gaussian_filter(image, kernel):
    rows, cols = image.shape
    kernel_size = kernel.shape[0]
    padding = kernel_size // 2
    
    padded_img = np.zeros((rows + 2 * padding, cols + 2 * padding))
    padded_img[padding : rows + padding, padding : cols + padding] = image

    filtered_img = np.zeros((rows, cols))
    
    for i in range(rows):
        for j in range(cols):
            region = padded_img[i : i + kernel_size, j : j + kernel_size]
            filtered_img[i, j] = np.sum(region * kernel)
    
    return filtered_img.astype(np.uint8)

def add_noise(image):
    noise = np.random.normal(0, 25, image.shape)
    noisy_img = image + noise
    
    return np.clip(noisy_img, 0, 255).astype(np.uint8)

img = cv2.imread('20701016_Q2_input.tif', 0) 

noisy_img = add_noise(img)

kernel = create_gaussian_kernel(3, 1.0)

filtered_image = apply_gaussian_filter(noisy_img, kernel)

plt.figure(figsize=(12, 6))
plt.imshow(filtered_image, cmap='gray')
plt.axis('off')
plt.show()

cv2.imwrite('20701016_Q2_output.jpg', filtered_image)