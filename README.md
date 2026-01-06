# Traffic Analysis System

A comprehensive computer vision system for analyzing traffic videos, detecting violations, and tracking vehicles. The system supports both traffic light violation detection and lane crossing analysis.

## 🚦 System Overview

This system provides two main analysis pipelines:

1. **Traffic Light Violation Detection**: Detects red-light violations at crosswalks
2. **Lane Crossing Analysis**: Tracks vehicles and detects lane crossing events

## 📁 Project Structure

```
traffic/
├── app.py                          # Flask web application
├── main.py                         # Main pipeline orchestrator
├── track_and_flag.py              # Traffic light violation detection
├── lane_main.py                   # Lane crossing analysis
├── detect_and_save_lines.py       # Crosswalk line detection
├── lane_extraction.py             # Lane line extraction
├── video_overlay.py               # Video overlay utilities
├── utils.py                       # Utility functions
├── fix_video_files.py            # Video file validation/repair
├── cleanup_corrupted_files.py    # Corrupted file cleanup
├── CONTENT_LENGTH_FIX.md         # Content-Length header fix documentation
├── TRAFFIC_LIGHT_ORIENTATION.md  # Failed experimentation documentation
├── MODEL_TRAINING.md             # Crosswalk model training documentation
├── API_DOCUMENTATION.md          # Complete API reference
├── TROUBLESHOOTING.md            # Troubleshooting guide
├── requirements.txt               # Python dependencies
├── uploads/                       # Uploaded video files
├── processed/                     # Processed output videos
├── templates/                     # HTML templates
└── static/                        # Static web assets
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)
- OpenCV
- PyTorch
- SAHI (Slicing Aided Hyper Inference)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd traffic
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download required models**
   - `best_traffic_med_yolo_v8.pt` - Traffic light detection model
   - `yolo11m.pt` - Vehicle detection model
   - `Amazing crosswalk yolo model.pt` - Crosswalk detection model (trained by author)

4. **Run the web application**
   ```bash
   python app.py
   ```

5. **Access the web interface**
   - Open browser to `http://localhost:5000`
   - Upload a video file for analysis

## 🔧 System Architecture

### Pipeline Selection Logic

The system automatically determines which analysis pipeline to use:

```python
def main():
    # Check for traffic lights in the first 0.5 seconds
    traffic_light_detected = detect_traffic_lights(video_path)
    
    if traffic_light_detected:
        run_traffic_light_pipeline(video_path)
    else:
        run_lane_pipeline(video_path)
```

### Traffic Light Pipeline

1. **Crosswalk Detection**: Uses YOLO model to detect crosswalk lines
2. **Traffic Light Detection**: Detects red/yellow/green traffic lights
3. **Vehicle Tracking**: Tracks vehicles using DeepSort
4. **Violation Detection**: Flags vehicles crossing red lights

### Lane Analysis Pipeline

1. **Lane Extraction**: Uses YOLOPv2 to extract lane lines
2. **Line Clustering**: Groups and merges detected lines
3. **Vehicle Tracking**: Tracks vehicles across frames
4. **Crossing Detection**: Detects lane crossing events

## 🎯 Features

### Traffic Light Violation Detection

- **Multi-class Detection**: Red, yellow, green, and off traffic lights
- **Crosswalk Mapping**: Associates traffic lights with crosswalk lines
- **Violation Tracking**: Detects vehicles crossing during red lights
- **Visual Output**: Annotated video with violation flags

### Lane Crossing Analysis

- **Lane Detection**: Automatic lane line extraction
- **Vehicle Tracking**: Persistent vehicle tracking across frames
- **Crossing Events**: Detection of lane crossing violations
- **Visual Overlay**: Lane visualization with traffic flow arrows

### Web Interface

- **File Upload**: Drag-and-drop video upload
- **Real-time Processing**: Progress tracking during analysis
- **Video Preview**: Integrated video player with controls
- **Download Support**: Processed video download functionality

## 🔍 Technical Details

### Computer Vision Models

#### Traffic Light Detection
- **Model**: YOLOv8 custom trained on traffic light dataset
- **Model Source**: [Traffic-Light-Detection-Color-Classification](https://github.com/Syazvinski/Traffic-Light-Detection-Color-Classification/blob/main/models/best_traffic_med_yolo_v8.pt)
- **Model File**: `best_traffic_med_yolo_v8.pt`
- **Classes**: Red, yellow, green, off
- **Confidence Threshold**: 0.4
- **Device**: CUDA (GPU accelerated)

#### Vehicle Detection
- **Model**: YOLOv11m (YOLO v11 medium)
- **Classes**: Car, truck, motorcycle, bus
- **Confidence Threshold**: 0.4
- **Device**: CUDA (GPU accelerated)

#### Crosswalk Detection
- **Model**: Custom YOLO model for crosswalk lines
- **Model File**: `Amazing crosswalk yolo model.pt` (trained by author using 5 Roboflow datasets)
- **Training Dataset**: Merged dataset from 5 different crosswalk datasets
- **Dataset Sources**:
  - Zebra Crossing Dataset (raafey-azhar/zebracrossing-g9vao-zeuju)
  - Crosswalk Collection (raafey-azhar/crosswalk-collection-k8zty)
  - Zebra700 Dataset (raafey-azhar/zebra700)
  - Data Crossing Augment (gopdata-axf2f/data_crossing_augment)
  - Crosswalk Detection (mywork-jtc8c/crosswalkdetection-jioz3)
- **Training Configuration**:
  - Epochs: 30
  - Batch Size: 25
  - Save Period: Every 5 epochs
  - Base Model: Pre-trained YOLO weights
- **Confidence Threshold**: 0.3
- **Output**: Bounding boxes for crosswalk lines

#### Lane Detection
- **Model**: YOLOPv2
- **Task**: Road lane segmentation
- **Output**: Lane masks and line segments

### Model Training and Datasets

#### Crosswalk Detection Model Training

The crosswalk detection model (`Amazing crosswalk yolo model.pt`) was trained by the author on a comprehensive merged dataset combining 5 different crosswalk datasets from Roboflow:

**Dataset Sources**:
1. **Zebra Crossing Dataset** (`raafey-azhar/zebracrossing-g9vao-zeuju`)
   - Version: 1
   - Format: YOLOv8
   - Focus: General zebra crossing patterns

2. **Crosswalk Collection** (`raafey-azhar/crosswalk-collection-k8zty`)
   - Version: 1
   - Format: YOLOv8
   - Focus: Diverse crosswalk types and conditions

3. **Zebra700 Dataset** (`raafey-azhar/zebra700`)
   - Version: 1
   - Format: YOLOv8
   - Focus: High-quality zebra crossing annotations

4. **Data Crossing Augment** (`gopdata-axf2f/data_crossing_augment`)
   - Version: 7
   - Format: YOLOv8
   - Focus: Augmented crosswalk data with various lighting conditions

5. **Crosswalk Detection** (`mywork-jtc8c/crosswalkdetection-jioz3`)
   - Version: 2
   - Format: YOLOv8
   - Focus: Specialized crosswalk detection scenarios

**Training Process**:
```python
# Dataset merging and training pipeline
from roboflow import Roboflow
from ultralytics import YOLO

# Download and merge datasets
rf = Roboflow(api_key="your_api_key")
datasets = [
    rf.workspace("raafey-azhar").project("zebracrossing-g9vao-zeuju").version(1).download("yolov8"),
    rf.workspace("raafey-azhar").project("crosswalk-collection-k8zty").version(1).download("yolov8"),
    rf.workspace("raafey-azhar").project("zebra700").version(1).download("yolov8"),
    rf.workspace("gopdata-axf2f").project("data_crossing_augment").version(7).download("yolov8"),
    rf.workspace("mywork-jtc8c").project("crosswalkdetection-jioz3").version(2).download("yolov8")
]

# Merge datasets and train
model = YOLO("pretrained_weights.pt")
results = model.train(
    data="merged_dataset/data.yaml",
    epochs=30,
    batch=25,
    save_period=5
)
```

**Training Configuration**:
- **Base Model**: Pre-trained YOLO weights for transfer learning
- **Epochs**: 30 for comprehensive training
- **Batch Size**: 25 (optimized for GPU memory)
- **Save Period**: Every 5 epochs for checkpointing
- **Dataset Split**: Train/Validation/Test (standard YOLO format)
- **Classes**: 1 (crosswalk)
- **Augmentation**: Built-in YOLO augmentations applied

**Model Performance**:
- **Accuracy**: High detection rate across various lighting conditions
- **Robustness**: Handles different crosswalk styles and orientations
- **Speed**: Optimized for real-time video processing
- **Generalization**: Works well on unseen crosswalk patterns

### Tracking Algorithm

#### DeepSort Integration
```python
tracker = DeepSort(
    max_age=30,           # Maximum frames to keep lost tracks
    n_init=1,             # Frames needed to confirm track
    embedder="mobilenet"  # Feature extraction model
)
```

#### Intersection Detection
```python
def intersect(A, B, C, D):
    """Check if line segments AB and CD intersect"""
    def ccw(A, B, C):
        return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])
    
    return ccw(A, C, D) != ccw(B, C, D) and ccw(A, B, C) != ccw(A, B, D)
```

### Video Processing

#### Codec Configuration
- **Input**: Supports MP4, AVI, MOV, MKV
- **Output**: H.264 (avc1) for web compatibility
- **Resolution**: Maintains original video resolution
- **FPS**: Preserves original frame rate

#### Streaming Support
- **Range Requests**: Proper HTTP range request handling
- **Caching**: Browser-friendly caching headers
- **MIME Types**: Correct video MIME type detection

## 🚨 Error Handling

### Content-Length Header Issues

The system includes comprehensive fixes for HTTP header issues:

1. **Duplicate Headers**: Removed manual Content-Length header addition
2. **Corrupted Files**: Automatic detection and cleanup of corrupted videos
3. **Codec Compatibility**: H.264 codec for maximum browser support

### Video Validation

```python
def validate_video_file(file_path):
    """Validate video file integrity"""
    if os.path.getsize(file_path) < 1000:
        return False, "File too small"
    
    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        return False, "Cannot open video"
    
    cap.release()
    return True, "Valid video"
```

## 📊 Performance Optimization

### SAHI Integration
- **Slicing**: Divides large images into overlapping tiles
- **Overlap Ratio**: 20% overlap for better detection
- **Tile Size**: 512x512 pixels optimal for GPU memory

### GPU Acceleration
- **CUDA Support**: All models run on GPU when available
- **Batch Processing**: Efficient batch inference
- **Memory Management**: Automatic GPU memory cleanup

### Processing Pipeline
- **Frame Skipping**: Traffic light detection every 0.3 seconds
- **NMS**: Non-maximum suppression for duplicate detections
- **IOU Tracking**: Intersection over Union for object association

## 🔧 Configuration

### Environment Variables
```bash
# Flask configuration
FLASK_ENV=development
FLASK_DEBUG=True

# Video processing
MAX_CONTENT_LENGTH=500MB
UPLOAD_FOLDER=uploads
PROCESSED_FOLDER=processed
```

### Model Parameters
```python
# Traffic light detection
TL_CONFIDENCE_THRESHOLD = 0.4
TL_IOU_THRESHOLD = 0.5

# Vehicle detection
VEH_CONFIDENCE_THRESHOLD = 0.4
VEH_IOU_THRESHOLD = 0.3

# Tracking
MAX_MISS_FRAMES = 5
MAX_AGE = 50
```

## 🧪 Testing

### Video File Validation
```bash
python fix_video_files.py
```

### Corrupted File Cleanup
```bash
python cleanup_corrupted_files.py
```

### Debug Routes
- `/debug/video/<filename>` - Video file information
- `/test` - Flask app health check

## 📈 Results Analysis

### Violation Detection Metrics
- **Total Vehicles**: Number of unique vehicles tracked
- **Violations**: Count of red-light violations
- **Processing Time**: Total analysis duration
- **Frame Rate**: Processing speed (frames per second)

### Output Format
```
Processing complete!
Results: 15 vehicles tracked, 3 red-light violations detected
Output saved to: processed/output_flagged.mp4
```

## 🚧 Known Limitations

### Traffic Light Detection
- **Lighting Conditions**: Performance degrades in low-light scenarios
- **Occlusion**: Traffic lights partially hidden by objects
- **Distance**: Detection accuracy decreases with distance

### Vehicle Tracking
- **Occlusion**: Vehicles temporarily hidden from view
- **Similar Appearance**: Difficulty distinguishing similar vehicles
- **Camera Motion**: Performance affected by camera shake

### Lane Detection
- **Road Conditions**: Wet or damaged roads affect detection
- **Lighting**: Poor lighting reduces lane visibility
- **Curves**: Sharp curves may not be detected accurately

## 🔮 Future Improvements

### Planned Enhancements
1. **Multi-camera Support**: Synchronized multi-camera analysis
2. **Real-time Processing**: Live video stream analysis
3. **Advanced Analytics**: Traffic flow statistics and reporting
4. **Mobile App**: iOS/Android companion application

### Technical Roadmap
1. **Model Optimization**: Quantization for faster inference
2. **Edge Computing**: Deployment on edge devices
3. **Cloud Integration**: AWS/Azure cloud deployment
4. **API Development**: RESTful API for third-party integration

## 📚 References

### Research Papers
- [YOLOv8: You Only Look Once v8](https://arxiv.org/abs/2304.00501)
- [DeepSORT: Simple Online and Realtime Tracking](https://arxiv.org/abs/1602.00763)
- [SAHI: Slicing Aided Hyper Inference](https://arxiv.org/abs/2202.06934)

### Libraries and Tools
- [OpenCV](https://opencv.org/) - Computer vision library
- [PyTorch](https://pytorch.org/) - Deep learning framework
- [SAHI](https://github.com/obss/sahi) - Object detection enhancement
- [Flask](https://flask.palletsprojects.com/) - Web framework
- [Roboflow](https://roboflow.com/) - Dataset management platform
- [Ultralytics](https://github.com/ultralytics/ultralytics) - YOLOv8 implementation

### Models and Datasets
- [Traffic Light Detection Model](https://github.com/Syazvinski/Traffic-Light-Detection-Color-Classification/blob/main/models/best_traffic_med_yolo_v8.pt) - Pre-trained YOLOv8 model for traffic light detection
- [Crosswalk Datasets](MODEL_TRAINING.md) - Comprehensive crosswalk detection training data

### Documentation
- [Model Training Guide](MODEL_TRAINING.md) - Crosswalk model training process
- [API Documentation](API_DOCUMENTATION.md) - Complete API reference
- [Troubleshooting Guide](TROUBLESHOOTING.md) - Common issues and solutions
- [Traffic Light Orientation Experimentation](TRAFFIC_LIGHT_ORIENTATION.md) - Failed experimentation documentation

## 🤝 Contributing

### Development Setup
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

### Code Style
- Follow PEP 8 Python style guide
- Add docstrings for all functions
- Include type hints where appropriate
- Write comprehensive tests

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

### Common Issues
1. **CUDA Out of Memory**: Reduce batch size or image resolution
2. **Model Loading Errors**: Verify model file paths and permissions
3. **Video Playback Issues**: Check browser compatibility and codec support

### Getting Help
- Create an issue on GitHub
- Check the troubleshooting guide
- Review the documentation

---

**Note**: This system is designed for research and educational purposes. Always ensure compliance with local privacy and surveillance laws when deploying in production environments. 