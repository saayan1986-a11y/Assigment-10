import cv2
import numpy as np

image = cv2.imread('image.jpg')
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)

hist = cv2.calcHist([blurred], [0], None, [165], [0, 165])

most_frequent = np.argmax(hist)

T = most_frequent + 25

binary = blurred.copy()
binary[binary < T] = 0
binary[binary >= T] = 255

cv2.imshow("Original", gray)
cv2.imshow(f"Thresholded (T={T})", binary)

print(f"Most frequent intensity: {most_frequent}")
print(f"Threshold value: {T}")
cv2.waitKey(0)
cv2.destroyAllWindows()

