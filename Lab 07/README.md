# Lab 07 - Transformations, Perspective Correction, Camera Calibration & COLMAP

## Files

- [Lab07_Tasks.ipynb](Lab07_Tasks.ipynb)
- [Lab 07 Manual.pdf](Lab%2007%20Manual.pdf)
- Data: images/task7_gutenberg_bible.jpg (book page for Q1/Q2), colmap_images/ (6 photos of a tree from the AliceVision monstree dataset), colmap_out/ (COLMAP sparse model `0/`, `points.ply` point cloud, `mesh.ply` Poisson mesh)

## Tasks

**Q1: Image Transformations**
- (a) Apply 2D transformations (translation, rotation, scaling, shearing) on any image and observe how its position and shape change.
- (b) Perform a 3D transformation to show how a shape changes when rotated or moved along the x, y and z axes.
- (c) Represent a 2D point using homogeneous coordinates and explain why the extra coordinate is used in computer vision.
- (d) Apply an affine transformation on an image and describe whether straight lines remain straight.
- (e) Use a projective transformation (homography) to correct the perspective of a tilted image, such as a slanted book.

**Q2: Perspective Correction (Unwarping)**
Modify the inputs of `apply_perspective_transform` to perform the inverse transformation: take the tilted view as the source and map it back to a rectangle.

**Q3: Undistort Live Camera Feed**
- Calibrate once and save the camera matrix and distortion coefficients.
- Open the webcam with `cv2.VideoCapture()`.
- Apply real-time undistortion with `cv2.undistort()`.

(Q3 needs a webcam and a printed 9x6 chessboard, so its calls are commented out in the notebook.)

**Q4: Build a 3D Model from Images Using COLMAP**
Detect features, match them across images, estimate camera poses, and construct a 3D scene (point cloud + mesh).
