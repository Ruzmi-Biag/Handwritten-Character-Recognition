
import cv2
import numpy as np

def preprocess_image(image_path):

    # 1. Load original image
    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError("Handwriting image not found!")

    # 2. Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 3. Apply Gaussian Blur
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 4. Apply Otsu Thresholding
    _, threshold = cv2.threshold(
        blur, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # 5. Morphological Closing
    kernel = np.ones((3, 3), np.uint8)

    closing = cv2.morphologyEx(
        threshold,
        cv2.MORPH_CLOSE,
        kernel
    )

    # 6. Morphological Opening
    opening = cv2.morphologyEx(
        closing,
        cv2.MORPH_OPEN,
        kernel
    )

    # 7. Find contours
    contours, _ = cv2.findContours(
        opening,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # 8. Draw bounding boxes
    result = image.copy()
    detected_count = 0

    for contour in contours:

        area = cv2.contourArea(contour)

        if area > 30:

            x, y, w, h = cv2.boundingRect(contour)

            cv2.rectangle(
                result,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            detected_count += 1

    return {
        "original": image,
        "grayscale": gray,
        "blur": blur,
        "threshold": threshold,
        "closing": closing,
        "opening": opening,
        "result": result,
        "count": detected_count
    }
