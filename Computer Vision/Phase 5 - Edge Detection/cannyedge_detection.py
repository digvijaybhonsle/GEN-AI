import cv2

img = cv2.imread("digvijay.jpg", cv2.IMREAD_GRAYSCALE)
ret, edges = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY)
cv2.imshow("Original", img)
cv2.imshow("Canny Edges", edges)    
cv2.waitKey(0)
cv2.destroyAllWindows()
