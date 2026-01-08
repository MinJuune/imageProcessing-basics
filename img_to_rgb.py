import cv2
import numpy as np

def img_to_rgb():
    img = cv2.imread("chessImages/imageChess01.jpg", cv2.IMREAD_GRAYSCALE)

    h, w = img.shape

    for y in range(h):
        for x in range(w):
            print(f"{img[y, x]:3d}", end=" ")
        print()

if __name__ == "__main__":
    img_to_rgb()