import cv2

image = cv2.imread("Phase 1 - basic\digvijay.jpg")

if image is None:
    print("Could not read the image.")
    exit()
else:
    print("Image read successfully.")
    text = "Hello, OpenCV!"
    org = (50, 50)  # Bottom-left corner of the text
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1
    color = (255, 0, 255)  # Blue color in BGR
    thickness = 2

    cv2.putText(image, text, org, font, font_scale, color, thickness)
    cv2.imshow("Image with Text", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()