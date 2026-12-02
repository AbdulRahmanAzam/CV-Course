# Lab 09 - Object Detection (YOLO, SSD, RetinaNet) & Pose Estimation

## Files

- [Lab09_Tasks.ipynb](Lab09_Tasks.ipynb)
- [Lab09_Tasks_Colab.ipynb](Lab09_Tasks_Colab.ipynb)
- [Lab 09 Manual.pdf](Lab%2009%20Manual.pdf)
- Data: None. `Lab09_Tasks.ipynb` runs locally with an OpenCV webcam window; `Lab09_Tasks_Colab.ipynb` is the Google Colab version (browser webcam through JavaScript).

> Outputs are not saved: the tasks use a live webcam.

## Tasks

1. Use any YOLO version with a live webcam to detect your lab assets.
2. Implement and run YOLOv3, SSD and RetinaNet on a common image/video dataset (or webcam feed) using pre-trained models (OpenCV, TensorFlow or PyTorch). Display bounding boxes, class labels and confidence scores.
3. Measure and record:
   - Detection speed (FPS) for each model
   - Accuracy / confidence scores on different object types
   - Model size and inference time per frame
4. Discuss which model performs best for real-time detection, small object recognition, and resource-limited (CPU-only) systems.
5. Real-time pose estimation from webcam: access the webcam with OpenCV, apply pose estimation frame by frame, draw skeletons in real time, and optionally show joint angles (e.g. elbow angle). Expected output: live video with a skeleton overlay and real-time coordinates.
