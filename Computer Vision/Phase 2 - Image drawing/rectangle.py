import cv2

image = cv2.imread("Phase 1 - basic\digvijay.jpg")

if image is None:
    print("Could not read the image.")
else:   
    print("Image read successfully.")
    pt1 = (50, 20)
    pt2 = (350, 400)
    color = (0, 255, 0)  # Green color in BGR
    thickness = 5

    cv2.rectangle(image, pt1, pt2, color, thickness)
    cv2.imshow("Image with Rectangle", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
