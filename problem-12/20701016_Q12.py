import cv2
import numpy as np
import matplotlib.pyplot as plt

# Separate the three channels in an 
# RGB image and then display them. (Input Image: 'peppers.png')

image = cv2.imread('20701016_Q12_input.jpeg')
rows, cols, channels = image.shape

image_rgb = np.zeros((rows, cols, 3), dtype = np.uint8)

for i in range(rows):
    for j in range(cols):
        b, g, r = image[i, j]
        image_rgb[i, j] = [r, g, b]

R = np.zeros((rows, cols), dtype = np.uint8)
G = np.zeros((rows, cols), dtype = np.uint8)
B = np.zeros((rows, cols), dtype = np.uint8)

for i in range(rows):
    for j in range(cols):
        R[i, j] = image_rgb[i, j][0]
        G[i, j] = image_rgb[i, j][1]
        B[i, j] = image_rgb[i, j][2]

plt.figure(figsize=(12, 4))

plt.subplot(1, 4, 1)
plt.imshow(image_rgb)
plt.title('Original (RGB)')
plt.axis('off')

plt.subplot(1, 4, 2)
plt.imshow(R, cmap='Reds')
plt.title('Red Channel')
plt.axis('off')

plt.subplot(1, 4, 3)
plt.imshow(G, cmap='Greens')
plt.title('Green Channel')
plt.axis('off')

plt.subplot(1, 4, 4)
plt.imshow(B, cmap='Blues')
plt.title('Blue Channel')
plt.axis('off')

plt.tight_layout()
plt.show()

R_color = cv2.merge([R, np.zeros_like(R), np.zeros_like(R)])
G_color = cv2.merge([np.zeros_like(G), G, np.zeros_like(G)])
B_color = cv2.merge([np.zeros_like(B), np.zeros_like(B), B])

font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = 1
font_thickness = 2
text_color = (255, 255, 255) 

height, width, _ = image.shape
text_position = (10, height - 10) 

cv2.putText(B_color, 'Red Channel', text_position, font, font_scale, text_color, font_thickness)
cv2.putText(R_color, 'Blue Channel', text_position, font, font_scale, text_color, font_thickness)
cv2.putText(G_color, 'Green Channel', text_position, font, font_scale, text_color, font_thickness)

combined = np.hstack((R_color, G_color, B_color))

cv2.imwrite('20701016_Q12_output.jpg', combined)
