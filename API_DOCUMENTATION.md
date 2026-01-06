# Traffic Analysis System - API Documentation

## 📋 Table of Contents

1. [Web API Endpoints](#web-api-endpoints)
2. [Core Functions](#core-functions)
3. [Video Processing Functions](#video-processing-functions)
4. [Computer Vision Functions](#computer-vision-functions)
5. [Utility Functions](#utility-functions)
6. [Data Structures](#data-structures)
7. [Error Handling](#error-handling)

## 🌐 Web API Endpoints

### Flask Application (`app.py`)

#### Base URL
```
http://localhost:5000
```

#### Endpoints

##### `GET /`
**Description**: Main application page with video upload interface

**Response**: HTML page with upload form

**Example**:
```bash
curl http://localhost:5000/
```

---

##### `POST /upload`
**Description**: Upload and process video file

**Request**:
- Method: `POST`
- Content-Type: `multipart/form-data`
- Body: Video file in `video` field

**Parameters**:
- `video`: Video file (MP4, AVI, MOV, MKV, max 500MB)

**Response**:
- Success: Redirect to results page
- Error: Flash message and redirect to index

**Example**:
```bash
curl -X POST -F "video=@input_video.mp4" http://localhost:5000/upload
```

---

##### `GET /view/<filename>`
**Description**: Stream video file with proper HTTP headers

**Parameters**:
- `filename`: Name of video file in processed directory

**Headers**:
- `Range`: Optional range request for video streaming
- `Accept-Ranges`: `bytes`
- `Content-Type`: `video/mp4`

**Response**:
- Success: Video stream with proper headers
- Error: 404 or 500 with error message

**Example**:
```bash
curl -H "Range: bytes=0-1023" http://localhost:5000/view/processed_video.mp4
```

---

##### `GET /download/<filename>`
**Description**: Download processed video file

**Parameters**:
- `filename`: Name of video file in processed directory

**Response**:
- Success: File download with `Content-Disposition: attachment`
- Error: 404 with flash message

**Example**:
```bash
curl -O http://localhost:5000/download/processed_video.mp4
```

---

##### `GET /debug/video/<filename>`
**Description**: Debug information for video file

**Parameters**:
- `filename`: Name of video file in processed directory

**Response**: HTML page with file information

**Example**:
```bash
curl http://localhost:5000/debug/video/processed_video.mp4
```

---

##### `GET /test`
**Description**: Health check endpoint

**Response**: Plain text "Flask app is working!"

**Example**:
```bash
curl http://localhost:5000/test
```

---

##### `GET /static/videos/<filename>`
**Description**: Static file serving for processed videos

**Parameters**:
- `filename`: Name of video file in processed directory

**Response**: Video file with `video/mp4` MIME type

**Example**:
```bash
curl http://localhost:5000/static/videos/processed_video.mp4
```

## 🔧 Core Functions

### Main Pipeline (`main.py`)

#### `detect_traffic_lights(video_path, model_path, seconds_to_analyze)`

**Description**: Detect presence of traffic lights in video

**Parameters**:
- `video_path` (str): Path to input video file
- `model_path` (str): Path to traffic light detection model
- `seconds_to_analyze` (float): Duration to analyze (default: 0.5)

**Returns**:
- `bool`: True if traffic lights detected, False otherwise

**Example**:
```python
traffic_lights = detect_traffic_lights("input.mp4", "model.pt", 0.5)
```

---

#### `run_traffic_light_pipeline(video_path)`

**Description**: Execute traffic light violation detection pipeline

**Parameters**:
- `video_path` (str): Path to input video file

**Returns**: None

**Example**:
```python
run_traffic_light_pipeline("input.mp4")
```

---

#### `run_lane_pipeline(video_path)`

**Description**: Execute lane crossing analysis pipeline

**Parameters**:
- `video_path` (str): Path to input video file

**Returns**: None

**Example**:
```python
run_lane_pipeline("input.mp4")
```

---

#### `main()`

**Description**: Main entry point for command-line execution

**Parameters**: None

**Returns**: None

**Example**:
```bash
python main.py input_video.mp4
```

## 🤖 Models and AI Components

### Traffic Light Detection Model

#### Model Information
- **Model Source**: [Traffic-Light-Detection-Color-Classification](https://github.com/Syazvinski/Traffic-Light-Detection-Color-Classification/blob/main/models/best_traffic_med_yolo_v8.pt)
- **Model File**: `best_traffic_med_yolo_v8.pt`
- **Architecture**: YOLOv8 Medium
- **Classes**: Red, yellow, green, off traffic lights
- **Confidence Threshold**: 0.4
- **Device**: CUDA (GPU accelerated)

#### Usage Example
```python
# In track_and_flag.py
tl_model_path = "best_traffic_med_yolo_v8.pt"
tl_model = AutoDetectionModel.from_pretrained(
    model_type='yolov8',
    model_path=tl_model_path,
    confidence_threshold=0.4,
    device='cuda'
)
```

### Crosswalk Detection Model

#### Model Information
- **Model File**: `Amazing crosswalk yolo model.pt`
- **Architecture**: YOLOv8 (custom trained)
- **Classes**: Crosswalk lines
- **Confidence Threshold**: 0.3
- **Training Data**: Merged dataset from 5 Roboflow datasets

#### Usage Example
```python
# In detect_and_save_lines.py
model_path = "Amazing crosswalk yolo model.pt"
line_model = AutoDetectionModel.from_pretrained(
    model_type="yolov8",
    model_path=model_path,
    confidence_threshold=0.3,
    device="cuda"
)
```

### Vehicle Detection Model

#### Model Information
- **Model File**: `yolo11m.pt`
- **Architecture**: YOLOv11 Medium
- **Classes**: Car, truck, motorcycle, bus
- **Confidence Threshold**: 0.4
- **Device**: CUDA (GPU accelerated)

#### Usage Example
```python
# In track_and_flag.py
veh_model_path = "yolo11m.pt"
veh_model = AutoDetectionModel.from_pretrained(
    model_type='yolov8',
    model_path=veh_model_path,
    confidence_threshold=0.4,
    device='cuda'
)
```

## 🎥 Video Processing Functions

### Traffic Light Detection (`track_and_flag.py`)

#### `track_and_flag_vehicles(video_path, lines_file, output_path)`

**Description**: Main function for traffic light violation detection

**Parameters**:
- `video_path` (str): Path to input video (default: "input_video.mp4")
- `lines_file` (str): Path to crosswalk lines file (default: "lines.npy")
- `output_path` (str): Path for output video (default: "processed/output_flagged.mp4")

**Returns**: None

**Example**:
```python
track_and_flag_vehicles("input.mp4", "lines.npy", "output.mp4")
```

---

### Lane Detection (`lane_main.py`)

#### `main(video_path)`

**Description**: Main function for lane crossing analysis

**Parameters**:
- `video_path` (str): Path to input video (default: "input_video.mp4")

**Returns**: None

**Example**:
```python
main("input.mp4")
```

---

### Crosswalk Detection (`detect_and_save_lines.py`)

#### `detect_and_save_lines(video_path, output_file)`

**Description**: Detect crosswalk lines and save to file

**Parameters**:
- `video_path` (str): Path to input video (default: "input_video.mp4")
- `output_file` (str): Path for output lines file (default: "lines.npy")

**Returns**: None

**Example**:
```python
detect_and_save_lines("input.mp4", "lines.npy")
```

---

### Lane Extraction (`lane_extraction.py`)

#### `extract_and_merge_lane_lines(video_path, seconds_to_analyze)`

**Description**: Extract and merge lane lines from video

**Parameters**:
- `video_path` (str): Path to input video (default: "input_video.mp4")
- `seconds_to_analyze` (int): Duration to analyze (default: 3)

**Returns**:
- `list`: List of merged lane lines as tuples of points

**Example**:
```python
lines = extract_and_merge_lane_lines("input.mp4", 3)
```

---

### Video Overlay (`video_overlay.py`)

#### `overlay_lane_lines_on_video(video_path, merged_lines, output_path)`

**Description**: Overlay lane lines on video and save

**Parameters**:
- `video_path` (str): Path to input video (default: "input_video.mp4")
- `merged_lines` (list): List of lane lines to overlay
- `output_path` (str): Path for output video (default: "processed/intermediate_lanes.mp4")

**Returns**: None

**Example**:
```python
overlay_lane_lines_on_video("input.mp4", lines, "output.mp4")
```

## 👁️ Computer Vision Functions

### Utility Functions (`utils.py`)

#### `compute_iou(box1, box2)`

**Description**: Compute Intersection over Union between two bounding boxes

**Parameters**:
- `box1` (tuple): First bounding box (x1, y1, x2, y2)
- `box2` (tuple): Second bounding box (x1, y1, x2, y2)

**Returns**:
- `float`: IoU value between 0 and 1

**Example**:
```python
iou = compute_iou((0, 0, 100, 100), (50, 50, 150, 150))
```

---

#### `non_max_suppression(detections, iou_threshold, label_priority)`

**Description**: Apply non-maximum suppression to detections

**Parameters**:
- `detections` (list): List of detection tuples (x1, y1, x2, y2, label, confidence)
- `iou_threshold` (float): IoU threshold for suppression (default: 0.4)
- `label_priority` (list): Priority order for labels (default: None)

**Returns**:
- `list`: Filtered detections after NMS

**Example**:
```python
filtered = non_max_suppression(detections, 0.4, ['red', 'yellow', 'green'])
```

---

#### `classify_edge_position(xc, yc, W, H, margin_ratio)`

**Description**: Classify position of object relative to image edges

**Parameters**:
- `xc` (int): X coordinate of object center
- `yc` (int): Y coordinate of object center
- `W` (int): Image width
- `H` (int): Image height
- `margin_ratio` (float): Margin ratio for classification (default: 0.2)

**Returns**:
- `str`: Position classification ('top', 'bottom', 'left', 'right', 'center')

**Example**:
```python
position = classify_edge_position(100, 200, 640, 480, 0.2)
```

---

#### `select_relevant_line(position, lines_with_orientation)`

**Description**: Select relevant line based on position

**Parameters**:
- `position` (str): Position classification
- `lines_with_orientation` (list): List of lines with orientation info

**Returns**:
- `tuple`: (selected_line, line_id) or (None, None)

**Example**:
```python
line, line_id = select_relevant_line('top', lines_with_orientation)
```

---

#### `point_side(line, pt)`

**Description**: Determine which side of a line a point is on

**Parameters**:
- `line` (tuple): Line coordinates (x1, y1, x2, y2)
- `pt` (tuple): Point coordinates (x, y)

**Returns**:
- `str`: Side classification ('top', 'bottom', 'left', 'right')

**Example**:
```python
side = point_side((0, 0, 100, 100), (50, 25))
```

## 🛠️ Utility Functions

### Video File Management

#### `check_video_file(file_path)` (`fix_video_files.py`)

**Description**: Check if video file is valid and can be opened

**Parameters**:
- `file_path` (str): Path to video file

**Returns**:
- `tuple`: (is_valid, message)

**Example**:
```python
is_valid, message = check_video_file("video.mp4")
```

---

#### `fix_video_file(input_path, output_path)` (`fix_video_files.py`)

**Description**: Attempt to fix corrupted video file by re-encoding

**Parameters**:
- `input_path` (str): Path to corrupted video file
- `output_path` (str): Path for fixed video file

**Returns**:
- `bool`: True if successful, False otherwise

**Example**:
```python
success = fix_video_file("corrupted.mp4", "fixed.mp4")
```

---

#### `process_video(video_path)` (`app.py`)

**Description**: Process video using main.py pipeline

**Parameters**:
- `video_path` (str): Path to video file

**Returns**:
- `tuple`: (success, message)

**Example**:
```python
success, message = process_video("input.mp4")
```

---

#### `allowed_file(filename)` (`app.py`)

**Description**: Check if file extension is allowed

**Parameters**:
- `filename` (str): Filename to check

**Returns**:
- `bool`: True if allowed, False otherwise

**Example**:
```python
is_allowed = allowed_file("video.mp4")
```

## 📊 Data Structures

### Detection Object
```python
detection = {
    'bbox': (x1, y1, x2, y2),      # Bounding box coordinates
    'label': 'red',                # Detection label
    'confidence': 0.95,            # Confidence score
    'category_id': 1               # Category ID
}
```

### Track Object
```python
track = {
    'id': 1,                       # Track ID
    'bbox': (x1, y1, x2, y2),     # Current bounding box
    'cent': (cx, cy),              # Center point
    'miss': 0,                     # Frames missed
    'crossed': False,              # Violation flag
    'line_id': 0,                  # Associated line ID
    'side': 'left'                 # Position relative to line
}
```

### Traffic Light Track
```python
traffic_light = {
    'id': 1,                       # Traffic light ID
    'bbox': (x1, y1, x2, y2),     # Bounding box
    'label': 'red',                # Light state
    'last_seen': 100,              # Last frame seen
    'position': 'top',             # Position classification
    'line_id': 0                   # Associated line ID
}
```

### Line Information
```python
line_info = {
    'box': (x1, y1, x2, y2),      # Line bounding box
    'orientation': 'horizontal',   # Line orientation
    'count': 5                     # Detection count
}
```

## ⚠️ Error Handling

### Exception Types

#### `FileNotFoundError`
**Description**: File not found error

**Handling**:
```python
try:
    process_video("nonexistent.mp4")
except FileNotFoundError as e:
    print(f"File not found: {e}")
```

#### `RuntimeError`
**Description**: Runtime processing error

**Handling**:
```python
try:
    track_and_flag_vehicles("input.mp4")
except RuntimeError as e:
    print(f"Processing error: {e}")
```

#### `ValueError`
**Description**: Invalid parameter or configuration error

**Handling**:
```python
try:
    cv2.VideoCapture("invalid_file")
except ValueError as e:
    print(f"Invalid value: {e}")
```

### Error Response Format

#### Web API Errors
```json
{
    "error": "Error message",
    "status": 500,
    "timestamp": "2024-01-01T12:00:00Z"
}
```

#### Processing Errors
```python
{
    "success": False,
    "message": "Error description",
    "details": "Additional error information"
}
```

## 🔧 Configuration

### Environment Variables
```bash
# Flask Configuration
FLASK_ENV=development
FLASK_DEBUG=True
SECRET_KEY=your-secret-key-here

# File Paths
UPLOAD_FOLDER=uploads
PROCESSED_FOLDER=processed

# Processing Limits
MAX_CONTENT_LENGTH=524288000  # 500MB
```

### Model Configuration
```python
# Traffic Light Detection
TL_CONFIDENCE_THRESHOLD = 0.4
TL_IOU_THRESHOLD = 0.5
TL_MAX_AGE = 50

# Vehicle Detection
VEH_CONFIDENCE_THRESHOLD = 0.4
VEH_IOU_THRESHOLD = 0.3
VEH_MAX_MISS = 5

# Tracking
TRACKER_MAX_AGE = 30
TRACKER_N_INIT = 1
```

## 📝 Usage Examples

### Basic Video Processing
```python
from main import main

# Process video with automatic pipeline selection
main("input_video.mp4")
```

### Traffic Light Detection
```python
from track_and_flag import track_and_flag_vehicles

# Detect traffic light violations
track_and_flag_vehicles(
    video_path="input.mp4",
    lines_file="lines.npy",
    output_path="output.mp4"
)
```

### Lane Analysis
```python
from lane_main import main as lane_main

# Analyze lane crossings
lane_main("input.mp4")
```

### Web API Usage
```python
import requests

# Upload video
with open("video.mp4", "rb") as f:
    response = requests.post(
        "http://localhost:5000/upload",
        files={"video": f}
    )

# Download processed video
response = requests.get("http://localhost:5000/download/processed_video.mp4")
with open("downloaded.mp4", "wb") as f:
    f.write(response.content)
```

---

*This API documentation provides comprehensive information about all functions, endpoints, and data structures in the Traffic Analysis System.* 