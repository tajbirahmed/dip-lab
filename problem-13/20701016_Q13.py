import cv2
import numpy as np
import matplotlib.pyplot as plt


# Convert and RGB image to HSV and display them. 
# (Input Image: 'peppers.png')
bgr = cv2.imread('20701016_Q13_input.jpeg')
rows, cols, _ = bgr.shape

rgb = np.zeros_like(bgr)
for i in range(rows):
    for j in range(cols):
        b, g, r = bgr[i, j]
        rgb[i, j] = [r, g, b]

H = np.zeros((rows, cols), dtype = float)
S = np.zeros((rows, cols), dtype = float)
V = np.zeros((rows, cols), dtype = float)

for i in range(rows):
    for j in range(cols):
        r = rgb[i, j][0] / 255.0
        g = rgb[i, j][1] / 255.0
        b = rgb[i, j][2] / 255.0

        cmax = max(r, g, b)
        cmin = min(r, g, b)
        delta = cmax - cmin

        if delta == 0:
            h = 0
        elif cmax == r:
            h = (60 * ((g - b) / delta)) % 360
        elif cmax == g:
            h = (60 * ((b - r) / delta)) + 120
        else:
            h = (60 * ((r - g) / delta)) + 240

        s = 0 if cmax == 0 else delta / cmax

        v = cmax

        H[i, j] = h
        S[i, j] = s * 255
        V[i, j] = v * 255

H_disp = (H / 360 * 255).astype(np.uint8)
S_disp = np.clip(S, 0, 255).astype(np.uint8)
V_disp = np.clip(V, 0, 255).astype(np.uint8)

plt.figure(figsize = (12, 4))

plt.subplot(1, 4, 1)
plt.imshow(rgb)
plt.title('Original RGB')
plt.axis('off')

plt.subplot(1, 4, 2)
plt.imshow(H_disp, cmap = 'hsv')
plt.title('Hue')
plt.axis('off')

plt.subplot(1, 4, 3)
plt.imshow(S_disp, cmap = 'gray')
plt.title('Saturation')
plt.axis('off')

plt.subplot(1, 4, 4)
plt.imshow(V_disp, cmap = 'gray')
plt.title('Value')
plt.axis('off')

plt.tight_layout()
plt.show()

H_cv = ((H / 360.0) * 179).astype(np.uint8)
S_full = np.ones_like(H_cv) * 255
V_full = np.ones_like(H_cv) * 255
HSV = cv2.merge([H_cv, S_full, V_full])
H_color = cv2.cvtColor(HSV, cv2.COLOR_HSV2BGR)

S_color = cv2.merge([S_disp, S_disp, S_disp])
V_color = cv2.merge([V_disp, V_disp, V_disp])

font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = 1
font_thickness = 2
text_color = (255, 255, 255)
text_pos = (10, rows - 10)

cv2.putText(H_color, 'Hue Channel', text_pos, font, font_scale, text_color, font_thickness)
cv2.putText(S_color, 'Saturation Channel', text_pos, font, font_scale, text_color, font_thickness)
cv2.putText(V_color, 'Value Channel', text_pos, font, font_scale, text_color, font_thickness)

combined = np.hstack((H_color, S_color, V_color))
cv2.imwrite('20701016_Q13_output.jpg', combined)