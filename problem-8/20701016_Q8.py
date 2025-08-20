import numpy as np
import cv2
import matplotlib.pyplot as plt

# Apply an ideal low-pass filter on an 
# image in the frequency domain. (Input Image: 'cameraman.tif')
def center_transform(image):
    rows, cols = image.shape
    image = image.astype(float)
    centered = np.zeros((rows, cols), dtype = float)

    for x in range(rows):
        for y in range(cols):
            centered[x, y] = image[x, y] * ((-1) ** (x + y))

    return centered

def dft(image):
    rows, cols = image.shape

    output = np.zeros((rows, cols), dtype = complex)

    for u in range(rows):
        for v in range(cols):
            sum_val = 0.0 + 0.0j
            for x in range(rows):
                for y in range(cols):
                    angle = -2j * np.pi * ((u * x) / rows + (v * y) / cols)
                    sum_val += image[x, y] * np.exp(angle)

            output[u, v] = sum_val
    return output

def ideal_lowpass_filter(shape, cutoff):
    rows, cols = shape
    center_row, center_col = rows // 2, cols // 2

    H = np.zeros((rows, cols), dtype = float)

    for u in range(rows):
        for v in range(cols):
            D = np.sqrt((u - center_row)**2 + (v - center_col)**2)
            if D <= cutoff:
                H[u, v] = 1.0
    return H



def inverse_dft(freq_domain):

    rows, cols = freq_domain.shape
    output = np.zeros((rows, cols), dtype=complex)

    for x in range(rows):
        for y in range(cols):
            sum_val = 0.0 + 0.0j
            for u in range(rows):
                for v in range(cols):
                    angle = 2j * np.pi * ((u * x) / rows + (v * y) / cols)
                    sum_val += freq_domain[u, v] * np.exp(angle)
            output[x, y] = sum_val / (rows * cols)
    return output

img = cv2.imread('20701016_Q8_input.tif', 0)

org_shape = img.shape
img = cv2.resize(img, (64, 64))

centered_img = center_transform(img)

F_uv = dft(centered_img)

H_uv = ideal_lowpass_filter(F_uv.shape, 30)

G_uv = F_uv * H_uv

inverse =  inverse_dft(G_uv)

centered = np.real(inverse)

output_img = center_transform(centered)

output_img = cv2.resize(output_img, org_shape)

output_img = np.clip(output_img, 0, 255).astype(np.uint8)

plt.figure(figsize=(8, 8))
plt.imshow(output_img, cmap='gray')
plt.axis('off')
plt.show()

cv2.imwrite('20701016_Q8_output.jpg', output_img)

