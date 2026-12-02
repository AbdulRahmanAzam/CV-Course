# Lab 08 - Object Detection using R-CNN

## Files

- [Lab08_RCNN.ipynb](Lab08_RCNN.ipynb)
- [Lab 08 Manual.pdf](Lab%2008%20Manual.pdf)
- Data: None. The notebook downloads the Penn-Fudan Pedestrian dataset.

> Outputs are not saved: run the notebook (locally or on Colab) to reproduce the results.

## Tasks

**6.1 Object Detection Using Regional Convolutional Neural Networks (R-CNN)**

Implement object detection using R-CNN on a dataset of your choice (not the BCCD dataset from the manual). R-CNN combines region proposal, feature extraction and object classification to find and localize objects in images.

Implementation (Penn-Fudan Pedestrian dataset):
1. Region proposals with Selective Search
2. Label proposals (IoU >= 0.5 person, IoU < 0.3 background)
3. CNN feature extraction (pre-trained ResNet-50)
4. Linear SVM classifier (person vs background)
5. Full R-CNN detection + NMS on test images
6. Evaluation on the test set (IoU >= 0.5)
