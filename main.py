from unittest import result
import cv2
import subprocess
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
import os

def detect_traffic_lights(video_path="input_video.mp4", model_path="best_traffic_med_yolo_v8.pt", seconds_to_analyze=0.5):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file {video_path} not found")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Traffic light model file {model_path} not found")

    # Load traffic light model
    try:
        print("Loading traffic light detection model...")
        tl_model = AutoDetectionModel.from_pretrained(
            model_type='yolov8',
            model_path=model_path,
            confidence_threshold=0.5,
            device='cuda'
        )
        print("Traffic light model loaded successfully")
    except Exception as e:
        raise RuntimeError(f"Failed to load YOLOv8 model: {e}")

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file {video_path}")

    FPS = cap.get(cv2.CAP_PROP_FPS)
    det_frames = int(FPS * seconds_to_analyze)
    frame_idx = 0
    traffic_light_detected = False

    print(f"Scanning first {seconds_to_analyze} seconds for traffic lights...")

    while frame_idx < det_frames:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        try:
            res = get_sliced_prediction(
                image=rgb,
                detection_model=tl_model,
                slice_height=512,
                slice_width=512,
                overlap_height_ratio=0.2,
                overlap_width_ratio=0.2
            )
        except Exception as e:
            print(f"Error processing frame {frame_idx}: {e}")
            continue

        for obj in res.object_prediction_list:
            if obj.category.name in ['red', 'yellow', 'green']:
                traffic_light_detected = True
                print(f"Traffic light detected: {obj.category.name}")
                break
        if traffic_light_detected:
            break
        frame_idx += 1

    cap.release()
    return traffic_light_detected

def run_traffic_light_pipeline(video_path="input_video.mp4"):
    print("Traffic lights detected! Running crosswalk detection and vehicle tracking pipeline...")
    try:
        # Import and run detect_and_save_lines
        print("Step 1: Detecting crosswalk lines...")
        import detect_and_save_lines
        if hasattr(detect_and_save_lines, "main"):
            detect_and_save_lines.main(video_path)
        else:
            print("Error: detect_and_save_lines.py does not have a main() function.")

        # Import and run track_and_flag
        print("Step 2: Tracking vehicles and flagging red-light violations...")
        import track_and_flag
        if hasattr(track_and_flag, "main"):
            track_and_flag.main(video_path)
        else:
            print("Error: track_and_flag.py does not have a main() function.")

        print("Crosswalk detection and vehicle tracking pipeline completed successfully!")
    except Exception as e:
        print(f"Error running traffic light pipeline: {e}")

def run_lane_pipeline(video_path="input_video.mp4"):
    print("No traffic lights detected. Running lane detection and vehicle tracking pipeline...")
    try:
        from lane_main import main as lane_main
        lane_main(video_path)
        print("Lane detection and vehicle tracking pipeline completed successfully!")
    except Exception as e:
        print(f"Error running lane pipeline: {e}")

def main():
    import sys
    
    # Check if video path is provided as command line argument
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    else:
        video_path = "0729.mp4"  # Default video path
    
    print("Starting Traffic Analysis Pipeline")
    print("=" * 50)
    try:
        traffic_light_detected = detect_traffic_lights(video_path)
        if traffic_light_detected:
            run_traffic_light_pipeline(video_path)
        else:
            run_lane_pipeline(video_path)
        print("=" * 50)
        print("Pipeline execution completed!")
    except Exception as e:
        print(f"Critical error in main pipeline: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()