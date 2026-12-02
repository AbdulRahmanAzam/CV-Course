# Lab 04 - Feature Extraction, Filtering & Edge Detection

## Files

- [Lab04_Feature_Extraction.ipynb](Lab04_Feature_Extraction.ipynb)
- [Lab 04 Manual.pdf](Lab%2004%20Manual.pdf)
- Data: None. The notebook uses the scikit-image `astronaut` sample image.

## Tasks

No separate task sheet was posted for Lab 04, so the notebook covers every topic of the manual:

1. Histogram-based features
   - HOG (Histogram of Oriented Gradients)
   - LBP (Local Binary Pattern)
   - Colour histogram
   - HED (Histogram of Edge Directions)
   - HIG (Histogram of Intensity Gradients)
   - Texture energy (Laws' masks) and contrast (GLCM)
2. Filtering and convolution: standard, valid (no padding), same (zero padding), valid with strides
3. Edge detection: Sobel, Prewitt, Roberts, Laplacian, Marr-Hildreth (LoG)
4. Canny edge detector: Gaussian smoothing, gradient, non-maximum suppression, hysteresis (sigma, T_high, T_low)
