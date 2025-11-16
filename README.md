# Optical Flow and Violence Detection Project

This project combines optical flow algorithms with deep learning for video analysis and violence detection. It includes a from-scratch implementation of the Lucas-Kanade optical flow method and a 3D CNN fusion model that processes both RGB frames and optical flow data for violence detection in video sequences.

## Table of Contents
- [Overview](#overview)
- [Project Components](#project-components)
- [Features](#features)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Requirements](#requirements)

## Overview

The project is divided into three main components:
1. **Optical Flow Implementation**: Custom implementation of Lucas-Kanade algorithm with Harris corner detection
2. **Model Training**: 3D CNN fusion model training for violence detection
3. **Visualization**: Real-time violence detection with confidence scores visualization

## Project Components

### 1. Optical Flow Implementation (`Optical_flow_Enge.ipynb`)
- **Harris Corner Detection** (`goodFeaturesToTrack`): Custom implementation of corner detection algorithm
  - Image blurring with averaging filter
  - Gradient computation using Sobel operators
  - Harris response calculation
  - Corner selection based on quality threshold
- **Lucas-Kanade Optical Flow**: Sparse optical flow computation
  - Spatial and temporal gradient computation
  - Least squares solution for motion vectors
  - Motion vector visualization on video frames

### 2. Model Training (`Train.ipynb`)
Training pipeline for the 3D CNN fusion model that combines RGB and optical flow streams for violence detection.

### 3. Visualization (`visualization.ipynb`)
- Real-time violence detection on video sequences
- Probability visualization using bar chart race
- Frame-by-frame analysis with confidence scores

## Features

### Optical Flow
- Custom Harris corner detection without using built-in functions
- Lucas-Kanade sparse optical flow implementation
- Motion vector visualization
- Video output generation with optical flow overlays

### Violence Detection Model
- Two-stream 3D CNN architecture (RGB + Optical Flow)
- Fusion mechanism for combining spatial and temporal features
- Uniform temporal sampling (64 frames)
- Real-time inference on video sequences
- Softmax probability outputs for binary classification

## Model Architecture

### FusionModel (3D CNN)
The model employs a two-stream architecture that processes RGB and optical flow data separately before fusing them:

**RGB Stream:**
- Input: 3 channels (RGB)
- 4 blocks of 3D convolutions with spatial-temporal separability
- Each block: Conv3D → ReLU → Conv3D → ReLU → MaxPool3D

**Optical Flow Stream:**
- Input: 2 channels (flow in x and y directions)
- Similar architecture to RGB stream
- Captures motion information

**Fusion Layer:**
- Element-wise multiplication of RGB and optical flow features
- Captures correlation between appearance and motion

**Merging Block:**
- 3 blocks of 3D convolutions with progressive downsampling
- Feature dimensions: 32 → 64 → 128

**Classification Head:**
- Fully connected layers with dropout (p=0.2)
- Output: Binary classification (Violence/Non-Violence)

**Weight Initialization:** Kaiming normal initialization for Conv3D layers

## 📊 Results


### Loss Curve
Training and validation loss progression during model training:

![Loss Curve](Visualizations/loss%20curve.png)

### ROC-AUC Curve
Model performance evaluation using ROC-AUC metric:

![ROC-AUC Curve](Visualizations/ROC-AUC.png)

The model demonstrates strong performance in distinguishing between violent and non-violent video sequences.


### Demo: Real-time Violence Detection
Visualization of the model's real-time violence detection with confidence scores:

![Violence Detection Demo](Visualizations/Video%20Test.gif)


### Required Libraries
```bash
pip install opencv-python numpy matplotlib torch torchvision bar-chart-race pandas
```


## Requirements

- **OpenCV**: Video processing and optical flow computation
- **NumPy**: Numerical operations
- **Matplotlib**: Visualization
- **PyTorch**: Deep learning framework
- **bar-chart-race**: Dynamic probability visualization
- **Pandas**: Data manipulation

## Technical Details

### Optical Flow Processing
- **Window size**: 15x15 pixels for Lucas-Kanade
- **Max corners**: 100 features
- **Quality level**: 0.05-0.15
- **Block size**: 7x7 pixels

### Video Processing
- **Target frames**: 64 frames per clip (uniform sampling)
- **Frame size**: 224x224 pixels
- **Optical flow method**: Farneback (for model input)
- **Normalization**: Mean subtraction and standardization

### Model Training
- **Device**: CUDA GPU
- **Dropout**: 0.2
- **Output**: Softmax probabilities for 2 classes

## 👥 Authors

This project was developed as part of a Computer Vision academic assignment.
