import cv2
import numpy as np


def hough_line_detection(
    img_path,
    canny_low=100,
    canny_high=200,
    rho_res=1,
    theta_res=np.pi / 180,
    threshold=130
):
    # ===============================
    # 1. Image Load
    # ===============================
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {img_path}")

    img_draw = img.copy()
    h, w = img.shape[:2]

    # ===============================
    # 2. Grayscale + Canny Edge
    # ===============================
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, canny_low, canny_high)

    # ===============================
    # 3. Hough Line Transform
    # ===============================
    lines = cv2.HoughLines(edges, rho_res, theta_res, threshold)

    if lines is None:
        print("No lines detected.")
        return img, img_draw, edges

    # ===============================
    # 4. Draw Lines
    # ===============================
    for line in lines:
        rho, theta = line[0]

        a = np.cos(theta)
        b = np.sin(theta)

        x0 = a * rho
        y0 = b * rho

        # 기준점 표시 (int 필수)
        cv2.circle(
            img_draw,
            (int(x0), int(y0)),
            3,
            (0, 0, 255),
            -1
        )

        # 직선의 두 점 계산
        x1 = int(x0 + w * (-b))
        y1 = int(y0 + h * (a))
        x2 = int(x0 - w * (-b))
        y2 = int(y0 - h * (a))

        cv2.line(
            img_draw,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            1
        )

    return img, img_draw, edges


# ===============================
# Main
# ===============================
if __name__ == "__main__":
    img_path = "chessImages/imageChess01.jpg"

    original, hough_result, edges = hough_line_detection(img_path)

    # 상단: 원본 + 허프 결과
    top = np.hstack((original, hough_result))

    # 하단: edge 결과 (width 맞추기)
    bottom = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    bottom = np.hstack((bottom, bottom))

    merged = np.vstack((top, bottom))

    cv2.imshow("Hough Line Detection", merged)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
