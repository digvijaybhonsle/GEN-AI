import cv2

image = cv2.imread("Phase 1 - basic\digvijay.jpg")

if image is None:
    print("Could not read the image.")
else:   
    print("Image read successfully.")
    center = (210, 200)
    radius = 160
    color = (0, 255, 0)  # Green color in BGR
    thickness = 5

    cv2.circle(image, center, radius, color, thickness)
    cv2.imshow("Image with Circle", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
