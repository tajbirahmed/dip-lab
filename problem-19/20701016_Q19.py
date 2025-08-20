import cv2
import numpy as np
import matplotlib.pyplot as plt

# Remove objects smaller than a specified pixel size 
# in an image. 'cameraman.tif')

img = cv2.imread('20701016_Q19_input.tif', 0)
threshold = 128
binary = np.where(img >= threshold, 255, 0).astype(np.uint8)

def connected_components(binary_img):
    rows, cols = binary_img.shape
    labels = np.zeros((rows, cols), dtype=int)
    label = 1
    equivalences = {}

    def neighbors(i, j):

        return [(i - 1, j), (i, j - 1), (i + 1, j), (i, j + 1)]

    for i in range(rows):
        for j in range(cols):
            if binary_img[i, j] == 255:
                neighbor_labels = [labels[x, y] for x, y in neighbors(i, j) if 0 <= x < rows and 0 <= y < cols and labels[x, y] > 0]
                if not neighbor_labels:
                    labels[i, j] = label
                    label += 1
                else:
                    min_label = min(neighbor_labels)
                    labels[i, j] = min_label
                    for l in neighbor_labels:
                        if l != min_label:
                            equivalences.setdefault(l, set()).add(min_label)
                            equivalences.setdefault(min_label, set()).add(l)

    def find_root(label, parents):
        while parents[label] != label:
            label = parents[label]
        return label

    parents = {i: i for i in range(1, label)}
    for lbl, eqs in equivalences.items():
        for eq in eqs:
            root1 = find_root(lbl, parents)
            root2 = find_root(eq, parents)
            if root1 != root2:
                parents[root2] = root1

    label_map = {i: find_root(i, parents) for i in range(1, label)}

    for i in range(rows):
        for j in range(cols):
            if labels[i, j] > 0:
                labels[i, j] = label_map[labels[i, j]]

    return labels

def remove_small_objects(binary_img, min_size=100):
    labels = connected_components(binary_img)
    unique, counts = np.unique(labels, return_counts=True)
    filtered = np.zeros_like(binary_img)

    for lbl, count in zip(unique, counts):
        if lbl == 0:
            continue
        if count >= min_size:
            filtered[labels == lbl] = 255

    return filtered

filtered_img = remove_small_objects(binary, min_size=100)

plt.figure(figsize=(12, 4))
plt.imshow(filtered_img, cmap='gray')
plt.axis('off')
plt.show()

cv2.imwrite('20701016_Q19_output.jpg', filtered_img)
