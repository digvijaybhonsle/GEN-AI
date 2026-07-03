import cv2

image = cv2.imread("Phase 1\digvijay.jpg")

if image is not None:
    success = cv2.imwrite("output_python.jpg", image)
    if success:
        print("Image saved successfully.")
    else:
        print("Error: Failed to save image.")
else:
    print("Error: Image not found.")