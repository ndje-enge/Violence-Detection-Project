# Optical Flow and Violence Detection Project

This project combines optical flow algorithms with deep learning for video analysis and violence detection. It includes a from-scratch implementation of the Lucas-Kanade optical flow method and a 3D CNN fusion model that processes both RGB frames and optical flow data for violence detection in video sequences.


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


### Demo: Real-time Violence Detection
Visualization of the model's real-time violence detection with confidence scores:

![Violence Detection Demo](Visualizations/Video%20Test.gif)

### Loss Curve
Training and validation loss progression during model training:

![Loss Curve](Visualizations/loss%20curve.png)

### ROC-AUC Curve
Model performance evaluation using ROC-AUC metric:

![ROC-AUC Curve](Visualizations/ROC-AUC.png)

The model demonstrates strong performance in distinguishing between violent and non-violent video sequences.



### Required Libraries
```bash
pip install opencv-python numpy matplotlib torch torchvision bar-chart-race pandas
```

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

--

This project was developed as part of a Computer Vision academic assignment.
