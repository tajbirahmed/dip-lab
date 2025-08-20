import cv2
import numpy as np
import matplotlib.pyplot as plt

# Enhance an RGB image using histogram 
# equalization.  (Input Image: 'peppers.png')

def compute_histogram(channel):
    hist = np.zeros(256, dtype=int)
    for value in channel.flatten():
        hist[value] += 1
    return hist

def equalize_channel(channel):
    hist = compute_histogram(channel)

    cdf = np.cumsum(hist)
    cdf_min = cdf[np.nonzero(cdf)].min()  
    total_pixels = channel.size
    cdf_normalized = (cdf - cdf_min) / (total_pixels - cdf_min) * 255
    cdf_normalized = cdf_normalized.clip(0, 255).astype(np.uint8)

    equalized = np.zeros_like(channel)
    for i in range(channel.shape[0]):
        for j in range(channel.shape[1]):
            equalized[i, j] = cdf_normalized[channel[i, j]]
    
    return equalized

img = cv2.imread('20701016_Q15_input.jpeg')  
b, g, r = cv2.split(img)

eq_b = equalize_channel(b)
eq_g = equalize_channel(g)
eq_r = equalize_channel(r)

equalized_img = cv2.merge([eq_b, eq_g, eq_r])

plt.figure(figsize=(12, 5))

plt.imshow(equalized_img)
plt.title('Histogram Equalized RGB')
plt.axis('off')

plt.show()

cv2.imwrite('20701016_Q15_output.jpg', equalized_img)
