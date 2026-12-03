# Short ready code (copy, change the file name, run)
Start every script with:
```python
import cv2, numpy as np, matplotlib.pyplot as plt
img = cv2.imread("img.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
show = lambda im: (plt.imshow(im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2RGB), cmap="gray"), plt.axis("off"), plt.show())
```

## Enhance
```python
neg = 255 - gray
logi = (255 / np.log(256) * np.log1p(gray.astype(float))).astype(np.uint8)
gam = (255 * (gray / 255) ** 0.5).astype(np.uint8)
eq = cv2.equalizeHist(gray)
cl = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
st = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
lab[..., 0] = cv2.equalizeHist(lab[..., 0])
color_eq = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
```

## Histogram
```python
h = cv2.calcHist([gray], [0], None, [256], [0, 256])
plt.plot(h)
plt.show()
for i, c in enumerate("bgr"):
    plt.plot(cv2.calcHist([img], [i], None, [256], [0, 256]), c)
```

## Filters and noise
```python
noisy = np.clip(gray + np.random.normal(0, 20, gray.shape), 0, 255).astype(np.uint8)
sp = gray.copy()
r = np.random.rand(*gray.shape)
sp[r < .05] = 0
sp[r > .95] = 255
med = cv2.medianBlur(sp, 5)
gau = cv2.GaussianBlur(noisy, (5, 5), 0)
bil = cv2.bilateralFilter(img, 9, 75, 75)
k = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
sharp = cv2.filter2D(img, -1, k)
print(cv2.PSNR(gray, med))
```

## Edges
```python
gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
mag = cv2.convertScaleAbs(np.hypot(gx, gy))
lap = cv2.convertScaleAbs(cv2.Laplacian(cv2.GaussianBlur(gray, (5, 5), 0), cv2.CV_64F))
can = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
pk = np.array([[-1, 0, 1]] * 3)
prewitt = cv2.filter2D(gray, cv2.CV_64F, pk)
```

## Threshold and segmentation
```python
_, b = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
T, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
ad = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
green = cv2.inRange(hsv, (35, 50, 50), (85, 255, 255))
red = cv2.inRange(hsv, (0, 80, 50), (10, 255, 255)) | cv2.inRange(hsv, (170, 80, 50), (179, 255, 255))
Z = img.reshape(-1, 3).astype(np.float32)
_, lab_, cen = cv2.kmeans(Z, 4, None, (3, 100, .2), 10, cv2.KMEANS_PP_CENTERS)
seg = cen.astype(np.uint8)[lab_.ravel()].reshape(img.shape)
```

## Morphology and contours
```python
se = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
op = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, se)
cl2 = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, se)
cnts, _ = cv2.findContours(op, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cnts = [c for c in cnts if cv2.contourArea(c) > 100]
print("objects:", len(cnts))
out = img.copy()
for c in cnts:
    x, y, w, h = cv2.boundingRect(c)
    cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
    M = cv2.moments(c)
    cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
    n = len(cv2.approxPolyDP(c, .02 * cv2.arcLength(c, True), True))
n_lab, labels, stats, cents = cv2.connectedComponentsWithStats(op)
```

## Watershed (touching objects)
```python
_, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
k3 = np.ones((3, 3), np.uint8)
op = cv2.morphologyEx(th, cv2.MORPH_OPEN, k3, iterations=2)
bg = cv2.dilate(op, k3, iterations=3)
d = cv2.distanceTransform(op, cv2.DIST_L2, 5)
_, fg = cv2.threshold(d, .5 * d.max(), 255, 0)
fg = fg.astype(np.uint8)
unk = cv2.subtract(bg, fg)
_, m = cv2.connectedComponents(fg)
m = m + 1
m[unk == 255] = 0
m = cv2.watershed(img, m)
img[m == -1] = (0, 0, 255)
print("count:", len(np.unique(m)) - 2)
```

## Geometry
```python
h, w = img.shape[:2]
T = np.float32([[1, 0, 50], [0, 1, 30]])
R = cv2.getRotationMatrix2D((w / 2, h / 2), 45, 1)
S = np.float32([[1, .3, 0], [0, 1, 0]])
for M in (T, R, S):
    show(cv2.warpAffine(img, M, (w, h)))
A = cv2.getAffineTransform(np.float32([[0, 0], [w, 0], [0, h]]), np.float32([[10, 20], [w - 30, 5], [40, h - 10]]))
src = np.float32([[x1, y1], [x2, y2], [x3, y3], [x4, y4]])  # TL TR BR BL: replace x1..y4 with your 4 corners
dst = np.float32([[0, 0], [400, 0], [400, 600], [0, 600]])
flat = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (400, 600))
flip = cv2.flip(img, 1)
big = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
```

## Features, matching, panorama
```python
sift = cv2.SIFT_create()
img2 = cv2.imread("img2.jpg")
k1, d1 = sift.detectAndCompute(img, None)
k2, d2 = sift.detectAndCompute(img2, None)
good = [m for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2) if m.distance < .75 * n.distance]
s = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
t = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
H, mask = cv2.findHomography(s, t, cv2.RANSAC, 5.0)
show(cv2.drawMatches(img, k1, img2, k2, good[:50], None, flags=2))
orb = cv2.ORB_create(500)
ka, da = orb.detectAndCompute(gray, None)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
kb, db = orb.detectAndCompute(gray2, None)
mt = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db), key=lambda m: m.distance)
status, pano = cv2.Stitcher_create().stitch([img, img2])
Rh = cv2.cornerHarris(np.float32(gray), 2, 3, .04)
img[Rh > .01 * Rh.max()] = (0, 0, 255)
corners = cv2.goodFeaturesToTrack(gray, 100, .01, 10)
```

## Hough
```python
L = cv2.HoughLinesP(cv2.Canny(gray, 50, 150), 1, np.pi / 180, 50, minLineLength=40, maxLineGap=10)
for x1, y1, x2, y2 in L[:, 0]:
    cv2.line(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
C = cv2.HoughCircles(cv2.medianBlur(gray, 5), cv2.HOUGH_GRADIENT, 1.2, 50, param1=100, param2=40, minRadius=10, maxRadius=80)
for x, y, r in np.uint16(np.around(C[0])):
    cv2.circle(img, (int(x), int(y)), int(r), (0, 255, 0), 2)
print("circles:", len(C[0]))
```

## Calibration
```python
import glob
B = (9, 6)
op_ = np.zeros((B[0] * B[1], 3), np.float32)
op_[:, :2] = np.mgrid[0:B[0], 0:B[1]].T.reshape(-1, 2)
O, I = [], []
for f in glob.glob("calib/*.jpg"):
    g = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY)
    ok, c = cv2.findChessboardCorners(g, B)
    if ok:
        O.append(op_)
        I.append(cv2.cornerSubPix(g, c, (11, 11), (-1, -1), (3, 30, .001)))
err, K, dist, rv, tv = cv2.calibrateCamera(O, I, g.shape[::-1], None, None)
und = cv2.undistort(img, K, dist)
```

## Detection
```python
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)

from ultralytics import YOLO
m = YOLO("yolov8n.pt")
r = m(img, conf=.5, iou=.7, classes=None)[0]
show(r.plot())
for b in r.boxes:
    print(m.names[int(b.cls)], float(b.conf), b.xyxy[0].tolist())
pose = YOLO("yolov8n-pose.pt")(img)[0]
kp = pose.keypoints.xy
```

## Wavelet / FFT
```python
import pywt
LL, (LH, HL, HH) = pywt.dwt2(gray, "haar")
F = np.fft.fftshift(np.fft.fft2(gray))
mag = 20 * np.log(np.abs(F) + 1)
r_, c_ = gray.shape
Y, X = np.ogrid[:r_, :c_]
D2 = (Y - r_ // 2) ** 2 + (X - c_ // 2) ** 2
lp = np.exp(-D2 / (2 * 30 ** 2))
blur = np.abs(np.fft.ifft2(np.fft.ifftshift(F * lp)))
hp = np.abs(np.fft.ifft2(np.fft.ifftshift(F * (1 - lp))))
```

## Video / webcam loop
```python
cap = cv2.VideoCapture(0)  # or "video.mp4"
bg = cv2.createBackgroundSubtractorMOG2()
while True:
    ok, f = cap.read()
    if not ok:
        break
    fg = bg.apply(f)
    cv2.imshow("f", f)
    cv2.imshow("motion", fg)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
```
