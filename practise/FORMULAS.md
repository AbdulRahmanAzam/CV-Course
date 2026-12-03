# CV formulas and facts (Ctrl+F)

## Image basics
- Gray: Y = 0.299 R + 0.587 G + 0.114 B. OpenCV order is BGR. Shape is (H, W, C). Pixel = img[y, x].
- k bits give 2^k levels. Image size in bits = H * W * C * bits.
- cv2.add saturates (250 + 10 = 255). NumPy wraps around (250 + 10 = 4).

## Point operations
- Negative: s = L - 1 - r.
- Log: s = c log(1 + r), with c = 255 / log(256).
- Gamma: s = 255 (r / 255)^gamma. gamma < 1 brightens, gamma > 1 darkens.
- Contrast stretch: s = (r - min) / (max - min) * 255.
- Histogram equalization: s = round((L - 1) * CDF(r)).

## Filters and edges
- Conv output size: O = floor((N + 2P - K) / S) + 1. "Same" padding: P = (K - 1) / 2.
- Conv parameters: out_ch * (K * K * in_ch) + out_ch. Pooling has 0 parameters.
- Box 3x3 = all 1/9. Gaussian 3x3 = [1 2 1; 2 4 2; 1 2 1] / 16.
- Sobel x = [-1 0 1; -2 0 2; -1 0 1]. Prewitt x = [-1 0 1] in every row. Roberts = [1 0; 0 -1] and [0 1; -1 0].
- Laplacian = [0 1 0; 1 -4 1; 0 1 0]. Sharpen = [0 -1 0; -1 5 -1; 0 -1 0].
- Gradient magnitude = sqrt(gx^2 + gy^2). Direction = atan2(gy, gx).
- Canny steps: 1) Gaussian blur, 2) gradient, 3) non-max suppression, 4) double threshold, 5) hysteresis.
- Median filter is best for salt-and-pepper noise. Bilateral filter keeps edges.

## Corners and features
- Harris: R = det(M) - k trace(M)^2, k = 0.04 to 0.06. R large = corner, R < 0 = edge, |R| small = flat.
- Shi-Tomasi: R = min(l1, l2).
- SIFT: 128-D descriptor. DoG scale space, sigma = 1.6, k = 2^(1/3). Extremum check uses 26 neighbours.
- ORB: FAST + rotated BRIEF, 256 bits (32 bytes). Match with Hamming distance.
- Ratio test: keep a match if d1 < 0.75 d2.
- HOG: 9 bins over 0-180, 8x8 cells, 2x2 blocks. A 64x128 window gives 3780 values.
- LBP: 8 neighbours give a code 0-255. Uniform LBP has P + 2 bins.

## Geometry
- Degrees of freedom: translation 2, rigid 3, similarity 4, affine 6, homography 8.
- Minimum point pairs: affine 3, homography 4, F matrix 8 (7), E matrix 5.
- Rotation matrix: [cos -sin; sin cos].
- RANSAC iterations: N = log(1 - p) / log(1 - w^s).
- Hough line: rho = x cos(theta) + y sin(theta).
- Camera projection: x = K [R | t] X, then divide by z. K = [fx 0 cx; 0 fy cy; 0 0 1].
- Field of view: FOV = 2 atan(W / 2f).
- Distortion: k1 < 0 gives barrel, k1 > 0 gives pincushion.
- Essential matrix: E = [t]x R. Fundamental matrix: F = K^-T E K^-1. Epipolar constraint: x2^T F x1 = 0.

## Segmentation
- Otsu: maximise w0 w1 (mu0 - mu1)^2.
- Opening = erode then dilate (removes specks). Closing = dilate then erode (fills holes).
- Watershed needs markers. Boundary pixels get label -1.
- K-Means needs K. Data must be float32.

## Detection
- IoU = intersection / (A + B - intersection).
- Precision = TP / (TP + FP). Recall = TP / (TP + FN). F1 = 2PR / (P + R).
- AP = area under the P-R curve. mAP = mean AP over classes. COCO also averages over IoU 0.5:0.95.
- Model speed: R-CNN (2000 CNN passes per image) is slower than Fast R-CNN (1 pass + RoI pooling), which is slower than Faster R-CNN (RPN + anchors, 9 per location).
- One-stage detectors: YOLO, SSD, RetinaNet. Two-stage detectors: R-CNN family.
- Focal loss = -alpha (1 - p_t)^gamma log(p_t), gamma = 2, alpha = 0.25.
- YOLO label format: class xc yc w h, all values normalised to 0-1.
- Few-shot terms: zero-shot uses 0 examples (text/attributes). One-shot uses 1 (Siamese network). Few-shot uses K examples (prototypes).
- Pose keypoints: COCO 17, MediaPipe 33.
