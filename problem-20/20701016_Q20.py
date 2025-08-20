import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('20701016_Q20_input.jpeg')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

pixel_data = img_rgb.reshape((-1, 3)).astype(np.float32)

K = 6
criteria = (10, 1.0)  

def initialize_centroids(data, k):
    indices = np.random.choice(data.shape[0], k, replace = False)

    return data[indices]

def assign_clusters(data, centroids):
    distances = np.linalg.norm(data[:, None] - centroids[None, :], axis = 2)

    return np.argmin(distances, axis = 1)

def update_centroids(data, labels, k):
    new_centroids = np.zeros((k, data.shape[1]))
    for i in range(k):
        cluster_points = data[labels == i]
        if len(cluster_points) > 0:
            new_centroids[i] = np.mean(cluster_points, axis = 0)
    return new_centroids

centroids = initialize_centroids(pixel_data, K)

for _ in range(criteria[0]):
    labels = assign_clusters(pixel_data, centroids)
    new_centroids = update_centroids(pixel_data, labels, K)
    shift = np.linalg.norm(centroids - new_centroids)
    centroids = new_centroids
    if shift < criteria[1]:
        break

segmented_data = centroids[labels].astype(np.uint8)
segmented_img = segmented_data.reshape(img_rgb.shape)

plt.figure(figsize = (12, 4))
plt.imshow(segmented_img)
plt.axis('off')
plt.show()

cv2.imwrite('20701016_Q20_output.jpg', cv2.cvtColor(segmented_img, cv2.COLOR_RGB2BGR))
