import cv2

image = cv2.imread("Phase 1\digvijay.jpg")

if image is not None:
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # success = cv2.imwrite("output_grayscale.jpg", gray_image)
    cv2.imshow("Grayscale Image", gray_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    # if success:
    #     print("Grayscale image saved successfully.")
    # else:
    #     print("Error: Failed to save grayscale image.")
else:
    print("Error: Image not found.")