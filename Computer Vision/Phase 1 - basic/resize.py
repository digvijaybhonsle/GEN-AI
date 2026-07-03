import cv2

image = cv2.imread("Phase 1/digvijay.jpg")

if image is None:
    print("Image not found")
else:
    print("Image loaded successfully")

    resized = cv2.resize(image, (400, 400))
    cv2.imshow("Resized Image", resized)
    cv2.imshow("Original Image", image)

    cv2.imwrite("Resized_Image.jpg", resized)
    print("Resized image saved successfully.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()