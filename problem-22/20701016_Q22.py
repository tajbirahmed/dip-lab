import cv2
import numpy as np

def descriptor(image):
    rows, cols = image.shape

    mean_intensity = np.sum(image) / (rows * cols)

    std_dev = np.sqrt(np.sum((image - mean_intensity) ** 2) / (rows * cols))

    hist = np.zeros(16, dtype=int)
    for value in image.flatten():
        bin_index = int(value * 16 / 256)
        if bin_index == 16:
            bin_index = 15
        hist[bin_index] += 1

    gradient = np.zeros((rows, cols), dtype=float)
    for i in range(1, rows - 1):
        for j in range(1, cols - 1):
            dx = (image[i, j + 1] - image[i, j - 1]) / 2
            dy = (image[i + 1, j] - image[i - 1, j]) / 2
            gradient[i, j] = np.sqrt(dx ** 2 + dy ** 2)

    edge_count = np.sum(gradient > 20)
    edge_density = edge_count / (rows * cols)

    descriptor = [mean_intensity, std_dev] + hist.tolist() + [edge_density]
    return descriptor


img = cv2.imread('20701016_Q22_input.jpeg', 0)
img = img.astype(float)
desc = descriptor(img)

with open('20701016_Q22_output.txt', 'w') as f:
    f.write(f"Mean Intensity        : {desc[0]:.2f}\n")
    f.write(f"Standard Deviation    : {desc[1]:.2f}\n")
    f.write(f"Histogram (16 bins)   : " + " ".join(f"{int(x)}" for x in desc[2:18]) + "\n")
    f.write(f"Edge Density          : {desc[18]:.4f}\n")

