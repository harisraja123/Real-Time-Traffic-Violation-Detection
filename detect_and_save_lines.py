import cv2
import numpy as np
import torch
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from shapely.geometry import box as shapely_box
import os

def merge_overlapping_boxes(preds, iou_thresh=0.1):
    boxes, scores, orig = [], [], []
    for p in preds:
        x1, y1, x2, y2 = p.bbox.to_xyxy()
        boxes.append([x1, y1, x2, y2])
        scores.append(p.score.value)
        orig.append(p)
    if not boxes:
        return []
    boxes_t = torch.tensor(boxes, dtype=torch.float32)
    scores_t = torch.tensor(scores, dtype=torch.float32)
    keep = torch.ops.torchvision.nms(boxes_t, scores_t, iou_thresh)
    return [orig[i] for i in keep]

def iou(b1, b2):
    r1, r2 = shapely_box(*b1), shapely_box(*b2)
    return r1.intersection(r2).area / r1.union(r2).area

def detect_and_save_lines(video_path="input_video.mp4", output_file="lines.npy"):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file {video_path} not found")
    model_path = "Amazing crosswalk yolo model.pt"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file {model_path} not found")

    try:
        print("Loading crosswalk detection model...")
        line_model = AutoDetectionModel.from_pretrained(
            model_type="yolov8",
            model_path=model_path,
            confidence_threshold=0.3,
            device="cuda"
        )
        print("Crosswalk detection model loaded successfully")
    except Exception as e:
        raise RuntimeError(f"Failed to load YOLOv11 model: {e}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file {video_path}")

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    FPS = cap.get(cv2.CAP_PROP_FPS)
    det_frames = int(FPS * 3)

    print(f"Video info: {W}x{H} @ {FPS:.1f} FPS")
    print(f"Analyzing first 3 seconds ({det_frames} frames) for crosswalk lines...")

    groups = []
    frame_idx = 0

    while frame_idx < det_frames:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        try:
            res = get_sliced_prediction(
                image=rgb, detection_model=line_model,
                slice_height=512, slice_width=512,
                overlap_height_ratio=0.2, overlap_width_ratio=0.2,
            )
        except Exception as e:
            print(f"Error processing frame {frame_idx}: {e}")
            continue

        small = [p for p in res.object_prediction_list
                 if (p.bbox.to_xywh()[2] < W / 2 and p.bbox.to_xywh()[3] < H / 2)]
        merged = merge_overlapping_boxes(small, iou_thresh=0.1)
        for p in merged:
            box = tuple(map(int, p.bbox.to_xyxy()))
            matched = False
            for g in groups:
                if iou(box, g["box"]) > 0.5:
                    g["count"] += 1
                    matched = True
                    break
            if not matched:
                groups.append({"box": box, "count": 1})
        frame_idx += 1

    min_count = det_frames // 2
    lines = [g["box"] for g in groups if g["count"] > min_count]

    print(f"Found {len(groups)} potential line groups, {len(lines)} meet confidence threshold")

    lines_with_orientation = []
    for box in lines:
        x1, y1, x2, y2 = box
        width = abs(x2 - x1)
        height = abs(y2 - y1)
        if width > height:
            orientation = "horizontal"
        elif height > width:
            orientation = "vertical"
        else:
            orientation = "diagonal"
        print(f"Line {len(lines_with_orientation)+1}: {orientation} ({width}x{height})")
        lines_with_orientation.append({"box": box, "orientation": orientation})

    np.save(output_file, np.array(lines))
    print(f"Saved {len(lines)} crosswalk line(s) to {output_file}")

    cap.release()

def main(video_path="input_video.mp4"):
    """Main function to run the crosswalk line detection pipeline."""
    detect_and_save_lines(video_path)

if __name__ == "__main__":
    main()