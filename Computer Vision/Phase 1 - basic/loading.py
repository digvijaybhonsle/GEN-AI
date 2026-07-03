import cv2

image = cv2.imread("Phase 1\digvijay.jpg")
if image is not None:
    print("Image loaded successfully.")
else:   
    print("Error: Image not found.")