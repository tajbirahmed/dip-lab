import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('20701016_Q14_input.tif', 0)

# Enhance an image using contrast 
# stretching. (Input Image: 'cameraman.tif')

def contrast_stretch(img, r1, r2, s1, s2):
    img = img.astype(np.float32)
    output = np.zeros_like(img)

    mask1 = img < r1
    output[mask1] = (s1 / r1) * img[mask1]

    mask2 = (img >= r1) & (img <= r2)
    output[mask2] = ((s2 - s1) / (r2 - r1)) * (img[mask2] - r1) + s1

    mask3 = img > r2
    output[mask3] = ((255 - s2) / (255 - r2)) * (img[mask3] - r2) + s2

    return np.clip(output, 0, 255).astype(np.uint8)

stretched = stretched = contrast_stretch(img, 70, 180, 0, 255)

plt.figure(figsize=(10, 4))
plt.imshow(stretched, cmap='gray')
plt.title('Contrast Stretched')
plt.axis('off')
plt.show()

cv2.imwrite('20701016_Q14_output.jpg', stretched)
