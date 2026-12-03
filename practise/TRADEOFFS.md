# Parameter effects: what you gain and what you lose (Ctrl+F the function name)

Each entry: what the setting does, then what happens when you raise (UP) or lower (DOWN) it.

## Blur / smoothing
`cv2.GaussianBlur(img, (k, k), sigma)`
- UP (bigger k or sigma): removes more noise, but edges and fine detail get blurry.
- DOWN: keeps detail, but more noise is left.
- k must be ODD. sigma 0 means sigma is computed from k.

`cv2.medianBlur(img, k)`
- UP: removes more salt-and-pepper noise, but thin lines disappear and corners get rounded.

`cv2.blur(img, (k, k))` (box filter)
- Same effect as Gaussian, but gives blocky artifacts.

`cv2.bilateralFilter(img, d, sigmaColor, sigmaSpace)`
- sigmaColor UP: very different colors get mixed, so edges blur (cartoon look).
- sigmaSpace UP: pixels further away are mixed in.
- d UP: slower.

`cv2.fastNlMeansDenoising(img, None, h)`
- h UP: cleaner image, but texture is lost (looks plastic).

## Sharpen / contrast
Unsharp mask: `cv2.addWeighted(img, 1 + a, blur, -a, 0)`
- a UP: sharper, but halos appear and noise is boosted.

Gamma: `255 * (img / 255) ** g`
- g < 1: brighter, dark detail shows, but highlights wash out.
- g > 1: darker, bright detail shows, but shadows go black.

Log: `c * log(1 + r)`
- Expands dark values and compresses bright ones.

`cv2.equalizeHist(gray)`
- Global contrast goes up, but noise is boosted and the image can look unnatural.

`cv2.createCLAHE(clipLimit, tileGridSize)`
- clipLimit UP: more local contrast, but more noise.
- tileGridSize UP (more tiles): more local effect, but tile seams can appear.

`cv2.convertScaleAbs(img, alpha=a, beta=b)`
- a UP: more contrast, values clip at 255.
- b UP: brighter overall.

## Threshold
`cv2.threshold(gray, T, 255, cv2.THRESH_BINARY)`
- T UP: fewer white pixels, objects shrink or break.
- T DOWN: more white pixels, background leaks in.

`cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, C)`
- block UP: smoother, behaves more like a global threshold, small details lost.
- block DOWN: noisy, strokes break.
- C UP: less foreground, less speckle.
- block must be odd.

Otsu: `cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)`
- Picks T automatically. Fails if the histogram is not bimodal, the lighting is uneven, or the object is tiny.

`cv2.inRange(hsv, lo, hi)`
- Wider range: more pixels match, including false colors.
- S minimum UP: ignores gray/white pixels.
- V minimum UP: ignores dark pixels.

## Edges
`cv2.Canny(gray, low, high)`
- high UP: fewer edges start, so weak real edges are missed.
- low DOWN: more weak edges are connected, but noise edges join too.
- Blur before Canny: fewer noise edges, but edges shift and weak ones vanish.
- Typical ratio high:low is 2:1 to 3:1.

`cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize)`
- ksize UP: smoother, less noise, but thicker edges.
- Use CV_64F, otherwise negative gradients are lost with uint8.

Laplacian / LoG
- Very sensitive to noise. Sigma UP: only coarse edges remain.

Edge threshold on magnitude
- UP: thinner, fewer edges, gaps appear.

## Morphology
`cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))`
- k UP: stronger effect, but object shapes distort.

`cv2.erode`
- Removes small white noise, but objects shrink and thin parts break.

`cv2.dilate`
- Fills gaps, but objects grow and nearby objects merge.

`iterations=n`
- Same as using a bigger kernel.

Opening (`MORPH_OPEN`)
- Removes specks, keeps size, but thin parts are lost.

Closing (`MORPH_CLOSE`)
- Fills holes and gaps, but close objects can join.

## Corners / features
`cv2.cornerHarris(gray32, blockSize, ksize, k)`
- k UP: fewer corners (stricter).
- blockSize UP: larger-scale corners, positions less exact.
- Response threshold (0.01 * max) UP: only the strongest corners.

`cv2.goodFeaturesToTrack(gray, maxCorners, qualityLevel, minDistance)`
- qualityLevel UP: fewer, better corners.
- minDistance UP: corners spread out, clusters lost.

`cv2.FastFeatureDetector_create(threshold=t)`
- t UP: fewer keypoints, but more stable ones.

`cv2.ORB_create(nfeatures=n)`
- n UP: more matches, but slower and more outliers.

`cv2.SIFT_create(contrastThreshold=c)`
- c UP: fewer keypoints, but stronger ones.

Ratio test (0.75)
- DOWN (0.6): fewer but more correct matches.
- UP (0.9): more matches, more wrong ones.

`cv2.findHomography(src, dst, cv2.RANSAC, thr)`
- thr UP: more inliers accepted, including some wrong ones.
- thr DOWN: strict, may reject good points.

RANSAC iterations
- UP: more likely to find the right model, but slower.

HOG
- pixels_per_cell UP: shorter vector, less detail.
- orientations UP: finer angles, longer vector.
- cells_per_block: normalisation size (more robust to lighting).

LBP
- radius UP: coarser texture.
- n_points UP: more codes, more detail, slower.

## Hough
`cv2.HoughLines(edges, rho, theta, threshold)`
- threshold UP: fewer lines, only long ones.
- threshold DOWN: many false lines.
- rho / theta step UP: coarser, faster, less exact.

`cv2.HoughLinesP(..., minLineLength, maxLineGap)`
- minLineLength UP: short segments dropped.
- maxLineGap UP: broken lines are joined, but unrelated segments can join too.

`cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp, minDist, param1, param2, minRadius, maxRadius)`
- param2 DOWN: more circles, including false ones.
- param2 UP: misses faint circles.
- minDist DOWN: duplicate circles.
- minDist UP: neighbouring circles are missed.
- dp UP: coarser accumulator, faster, less exact.
- Set the radius range tightly: biggest effect on accuracy.

## Segmentation
Region growing threshold
- UP: region leaks into neighbours.
- DOWN: region stops early, holes appear.

Watershed sure-foreground ratio (`0.7 * dist.max()`)
- UP: seeds shrink and small objects are lost (under-detection).
- DOWN: seeds merge, so touching objects are not split (under-segmentation).
- Too much noise in the mask gives over-segmentation, so do an opening first.

`cv2.kmeans(data, K, ...)`
- K UP: more detail, but objects split into several segments.
- K DOWN: objects merge with the background.
- attempts UP: more stable result, slower.
- Adding (x, y) to the features: more compact regions.

GrabCut iterations
- UP: better borders, slower.
- A bad rectangle gives a bad result.

Snake (`active_contour`)
- alpha UP: the curve shrinks more.
- beta UP: smoother curve, misses sharp corners.
- gamma: step size.

SLIC
- n_segments UP: smaller superpixels.
- compactness UP: squarer shapes that follow edges less.

Mean shift
- sp / sr UP: flatter image, fewer regions.

## Geometry
`cv2.getRotationMatrix2D(c, angle, scale)`
- angle: positive is counter-clockwise.
- scale < 1 keeps the corners visible.
- dsize too small cuts the image.

`cv2.resize(img, (w, h), interpolation)`
- NEAREST: fast, blocky.
- LINEAR: default.
- CUBIC / LANCZOS4: smooth when enlarging, slower.
- AREA: best for shrinking (no aliasing).
- Shrinking without blur causes aliasing (moire patterns).

Homography
- Wrong point order gives a twisted result.
- Points must be TL, TR, BR, BL in both lists.

## Camera
Focal length f UP: narrower FOV (zoom in), objects look bigger, less perspective distortion.

Calibration
- More views at different angles: better K.
- Blurry or all-flat views: bad K.
- getOptimalNewCameraMatrix alpha 0: crops black borders, loses edge pixels.
- alpha 1: keeps every pixel, black corners appear.

Stereo baseline UP: better depth precision, but harder matching (more occlusion).

## Detection
Confidence threshold (`conf`)
- UP: fewer false positives, higher precision, but recall drops.
- DOWN: higher recall, more false boxes.

NMS IoU threshold (`iou`)
- DOWN: more boxes removed; overlapping real objects can be deleted.
- UP: duplicate boxes remain.

Image size (`imgsz`)
- UP: finds small objects, but slower.

Model size (n < s < m < l < x)
- Bigger: more accurate, slower, more memory.

Number of proposals (R-CNN)
- UP: better recall, slower.

Anchors
- More scales/ratios: better coverage, more computation.

Focal loss gamma
- UP: easy examples are down-weighted more (focus on hard ones).
- gamma 0 = plain cross entropy.

AP IoU threshold (0.5 vs 0.75)
- Stricter threshold gives lower AP.

## Training
Learning rate
- UP: faster, but unstable and can diverge.
- DOWN: slow, can get stuck.

Batch size
- UP: smoother gradients, more memory.

Epochs
- UP: fits better, then overfits.

Dropout / augmentation / weight decay
- UP: less overfitting, but too much gives underfitting.

Freezing layers
- Faster, needs less data, but adapts less to the new task.

Kernel size UP: larger receptive field, more parameters.

Stride UP: smaller output, faster, details lost.

Padding 'same': size kept, border effects.

## Frequency / wavelets
Low-pass cutoff D0
- DOWN: more blur.
- An ideal filter causes ringing; Gaussian does not.

High-pass cutoff
- UP: only the finest edges remain.

Butterworth order n
- UP: sharper cutoff, more ringing.

Wavelet threshold
- UP: smoother result, details lost.
- Soft threshold: smooth result, slight bias.
- Hard threshold: keeps edges, can leave artifacts.

Wavelet levels
- UP: coarser approximation, more compression.

Keeping fewer coefficients
- More compression, lower PSNR.

## Video
`createBackgroundSubtractorMOG2(history, varThreshold)`
- varThreshold UP: less sensitive, misses slow or small motion.
- history UP: adapts slowly to lighting changes.

Minimum contour area
- UP: ignores noise, but misses small objects.

Lucas-Kanade winSize UP / maxLevel UP: handles bigger motion, less exact.

Processing every Nth frame
- UP: faster, but fast objects are missed.
