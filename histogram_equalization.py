import cv2 as cv
import argparse
import sys
import os
import numpy as np

def load_image(path):
    """
    1. Load image from given path.
    """
    img = cv.imread(path)
    if img is None:
        print(f"Could not open or find the image: {path}")
        sys.exit(1)
    return img

def to_grayscale(img):
    """
    2. Convert RGB image to grayscale.
    """
    return cv.cvtColor(img, cv.COLOR_BGR2GRAY)


# OpenCV 활용한 histogram equalization 
# def histogram_equalization(gray):
#     """Apply histogram equalization to grayscale image."""
#     return cv.equalizeHist(gray)

def histogram_equalization(gray):
    """
    3. Histogram Equalization using PDF + CDF 
    """
    # 1. histogram (PDF)
    imhist, bins = np.histogram(gray.flatten(), 256, [0, 256], density=True)

    # 2. CDF
    cdf = imhist.cumsum()

    # 3. normalize to [0, 255]
    cdf = cdf / cdf[-1] * 255

    # 4. interpolate (pixel mapping)
    im2 = np.interp(gray.flatten(), bins[:-1], cdf)

    return im2.reshape(gray.shape).astype(np.uint8)


def make_hist_image(gray, width=512, height=400):
    """
    4. Create a histogram visualization image (grayscale) using OpenCV.
    Returns a single-channel image where histogram is drawn in black.
    """
    hist = cv.calcHist([gray], [0], None, [256], [0, 256])  # (256, 1)
    hist = cv.normalize(hist, None, 0, height, cv.NORM_MINMAX).flatten()

    hist_img = np.ones((height, width), dtype=np.uint8) * 255  # white background
    bin_w = int(round(width / 256))

    for i in range(1, 256):
        x1 = bin_w * (i - 1)
        y1 = height - int(round(hist[i - 1]))
        x2 = bin_w * i
        y2 = height - int(round(hist[i]))
        cv.line(hist_img, (x1, y1), (x2, y2), 0, 2)

    return hist_img

def visualize(name, gray, equalized):
    """
    4. Display images and histograms.
    """
    hist_gray = make_hist_image(gray)
    hist_eq = make_hist_image(equalized)

    cv.imshow(f"{name} - Source (Gray)", gray)
    cv.imshow(f"{name} - Equalized", equalized)
    cv.imshow(f"{name} - Histogram (Source)", hist_gray)
    cv.imshow(f"{name} - Histogram (Equalized)", hist_eq)

    cv.waitKey(0)
    cv.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(description="Histogram Equalization")
    parser.add_argument("--input", type=str, default="imgs/ex1.jpg", help="Path to input image")
    args = parser.parse_args()

    img = load_image(args.input)
    gray = to_grayscale(img)
    eq = histogram_equalization(gray)

    name = os.path.basename(args.input)
    visualize(name, gray, eq)

if __name__ == "__main__":
    main()