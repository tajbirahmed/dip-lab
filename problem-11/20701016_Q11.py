import numpy as np
import cv2
import matplotlib.pyplot as plt

# Remove a specific band of frequencies using Band-Reject 
# Filtering (Ideal Notch). (Input Image: 'cameraman.tif')

def center_transform(image):
    img = image.astype(np.float64)
    rows, cols = img.shape
    x = np.arange(rows).reshape(-1,1)
    y = np.arange(cols).reshape(1,-1)
    return img * ((-1)**(x+y))

def dft(image):
    rows, cols = image.shape
    F = np.zeros((rows, cols), dtype = complex)

    for u in range(rows):
        for v in range(cols):
            sum_val = 0+0j
            for x in range(rows):
                for y in range(cols):
                    angle = -2j * np.pi * ((u*x)/rows + (v*y)/cols)
                    sum_val += image[x, y] * np.exp(angle)
            F[u, v] = sum_val

    return F

def ideal_bandreject_filter(shape, d0, w):
    rows, cols = shape
    center_row, center_col = rows // 2, cols // 2
    H = np.ones((rows, cols), dtype=float)
    for u in range(rows):
        for v in range(cols):
            D = np.sqrt((u - center_row) ** 2 + (v - center_col) ** 2)
            if d0 - w/2 <= D <= d0 + w/2:  
                H[u, v] = 0

    return H

def inverse_dft(freq_domain):
    rows, cols = freq_domain.shape
    img = np.zeros((rows, cols), dtype = complex)

    for x in range(rows):
        for y in range(cols):
            sum_val = 0+0j
            for u in range(rows):
                for v in range(cols):
                    angle = 2j * np.pi * ((u * x) / rows + (v * y) / cols)
                    sum_val += freq_domain[u, v] * np.exp(angle)
            img[x, y] = sum_val / (rows * cols)

    return img

img = cv2.imread('20701016_Q11_input.tif', 0)
org_shape = img.shape
img = cv2.resize(img, (64, 64))  

centered = center_transform(img)

F_uv = dft(centered)

H_uv = ideal_bandreject_filter(F_uv.shape, 10, 6)

G_uv = F_uv * H_uv

inv_dft = inverse_dft(G_uv)
real = np.real(inv_dft)

output = center_transform(real)
output = np.clip(output, 0, 255).astype(np.uint8)
output = cv2.resize(output, org_shape)

plt.figure(figsize=(10, 10))
plt.imshow(output, cmap='gray')
plt.axis('off')
plt.show()

cv2.imwrite('20701016_Q11_output.jpg', output)
