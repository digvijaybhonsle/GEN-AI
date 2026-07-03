import cv2

image = cv2.imread("Phase 1\digvijay.jpg")

if image is not None:
    height, width, channels = image.shape
    print(f"Image dimensions: {width}x{height}x{channels} pixels")
else:
    print("Error: Image not found.")