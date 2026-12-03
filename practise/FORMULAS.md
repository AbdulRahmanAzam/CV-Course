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

## More concepts
- Color models: OpenCV HSV ranges are H 0-179, S and V 0-255. Red hue wraps around (0-10 and 170-179). LAB: L is lightness, a is green-red, b is blue-yellow. YCrCb is used in JPEG and skin detection. CMY = 1 - RGB.
- Interpolation: nearest is blocky, bilinear uses 4 neighbours, bicubic uses 16, INTER_AREA is best for shrinking.
- Mapping: forward mapping leaves holes; backward (inverse) mapping does not.
- Sampling sets spatial resolution. Quantization sets the number of gray levels (too few gives false contours).
- Fourier: low-pass filters blur; high-pass filters keep edges; an ideal filter causes ringing; Gaussian does not. Convolution in space = multiplication in frequency. The DC component is at the centre after fftshift.
- Butterworth filter: H = 1 / (1 + (D / D0)^(2n)).
- Wavelets: one DWT level gives LL, LH, HL, HH, each half size. The CWT gives a time-frequency scalogram. Soft threshold: sign(c) * max(|c| - T, 0).
- Pyramids: a Gaussian pyramid repeatedly blurs and downsamples by 2. A Laplacian level is G_i - up(G_i+1).
- Morphology: hit-or-miss finds shapes. Boundary = A - erode(A). Top hat = A - open(A). Black hat = close(A) - A. Gradient = dilate - erode.
- Region methods: region growing starts from a seed and a similarity rule. Split-and-merge uses a quadtree.
- Clustering: mean shift needs no K. SLIC makes superpixels. GrabCut uses GMMs and graph cut. Snakes minimise internal + external energy.
- Optical flow: Lucas-Kanade (sparse) assumes brightness constancy, small motion and that neighbouring pixels move together. Farneback is dense.
- Background subtraction: MOG2 (Gaussian mixture per pixel), KNN, or simple frame differencing.
- Template matching: TM_SQDIFF best = minimum; TM_CCOEFF_NORMED best = maximum. It is not scale or rotation invariant.
- CNN building blocks: ReLU = max(0, x); softmax turns scores into probabilities; dropout and data augmentation fight overfitting; batch norm makes training stable; stride or pooling reduces size.
- Receptive field grows with depth.
- Transfer learning: freeze the backbone and train a new head (feature extraction), or also update some layers (fine-tuning).
- Task types: classification gives a label; detection gives boxes + labels; semantic segmentation labels every pixel with a class; instance segmentation separates each object (Mask R-CNN = Faster R-CNN + mask branch + RoIAlign).
- FPN uses multi-scale features (small objects).
- SSD predicts from multiple feature maps with default boxes. YOLO splits the image into an S x S grid and predicts boxes + classes in one pass. RetinaNet = FPN + focal loss.
- RPN (region proposal network): for each anchor, predicts an objectness score + box offsets (tx, ty, tw, th).
- Box regression: tx = (x - xa) / wa, tw = log(w / wa).
- Calibration: Zhang's method with a chessboard; findChessboardCorners takes INNER corners. Good calibration has reprojection error below 0.5 px. Intrinsics: fx, fy, cx, cy, skew. Extrinsics: R, t.
- SfM pipeline: features, matching, geometric verification, incremental reconstruction / triangulation, bundle adjustment. MVS produces a dense cloud, then a mesh.
- DIP steps: acquisition, enhancement, restoration, color, wavelets, compression, morphology, segmentation, representation and description, recognition.
