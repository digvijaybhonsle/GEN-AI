import cv2

image = cv2.imread("Phase 1\digvijay.jpg")

if image is not None:
    cropped = image[10:400, 10:400]

    cv2.imshow("Cropped Image", cropped)
    cv2.imshow("Original Image", image)
    cv2.imwrite("Cropped_Image.jpg", cropped)
    print("Cropped image saved successfully.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("Error: Image not found.")