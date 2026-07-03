import cv2

image = cv2.imread("Phase 1\digvijay.jpg")

if image is not None:
    flipped_horizontal = cv2.flip(image, 1)
    flipped_vertical = cv2.flip(image, 0)
    cv2.imshow("Original Image", image)
    cv2.imshow("Flipped Horizontal", flipped_horizontal)
    cv2.imshow("Flipped Vertical", flipped_vertical)
    cv2.imwrite("Flipped_Horizontal.jpg", flipped_horizontal)
    cv2.imwrite("Flipped_Vertical.jpg", flipped_vertical)
    print("Flipped images saved successfully.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("Could not load image.")