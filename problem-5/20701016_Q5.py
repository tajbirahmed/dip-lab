from matplotlib import image
import numpy as np
import cv2
import matplotlib.pyplot as plt

# Add salt-pepper noise on a image and remove the noise using 
# a median filter. (Input Image: 'cameraman.tif')
def add_noise(image, amount):
    noisy = image.copy()
    total_pixels = image.size
    num_salt = int(total_pixels * amount / 2)
    num_pepper = int(total_pixels * amount / 2)

    coords = [np.random.randint(0, i - 1, num_salt) for i in image.shape]
    noisy[coords[0], coords[1]] = 255

    coords = [np.random.randint(0, i - 1, num_pepper) for i in image.shape]
    noisy[coords[0], coords[1]] = 0

    return noisy

def apply_median_filter(image, kernel_size = 3):
    rows, cols = image.shape
    pad = kernel_size // 2

    padded_img = np.zeros((rows + 2 * pad, cols + 2 * pad))
    padded_img[pad : rows + pad, pad : cols + pad] = image

    filtered_img = np.zeros((rows, cols), dtype = float)

    for i in range(rows):
        for j in range(cols):
            window = padded_img[i : i + kernel_size, j : j + kernel_size].flatten()
            filtered_img[i, j] = np.median(window)

    return filtered_img.astype(np.uint8)

img = cv2.imread('20701016_Q5_input.tif', 0)

noisy_img = add_noise(img, 0.05)

denoised_img = apply_median_filter(noisy_img, 3)

plt.figure(figsize=(12, 4))
plt.imshow(denoised_img, cmap='gray')
plt.axis('off')
plt.show()

cv2.imwrite('20701016_Q5_output.jpg', denoised_img)
