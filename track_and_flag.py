import cv2
import numpy as np
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from utils import compute_iou, non_max_suppression, classify_edge_position, select_relevant_line, point_side
import os

def track_and_flag_vehicles(video_path="input_video.mp4", lines_file="lines.npy", output_path="processed/output_flagged.mp4"):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file {video_path} not found")
    if not os.path.exists(lines_file):
        raise FileNotFoundError(f"Lines file {lines_file} not found")

    tl_model_path = "best_traffic_med_yolo_v8.pt"
    veh_model_path = "yolo11m.pt"
    if not os.path.exists(tl_model_path):
        raise FileNotFoundError(f"Traffic light model file {tl_model_path} not found")
    if not os.path.exists(veh_model_path):
        raise FileNotFoundError(f"Vehicle model file {veh_model_path} not found")

    # Ensure processed directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Load crosswalk lines
    try:
        print("Loading crosswalk line data...")
        raw = np.load(lines_file, allow_pickle=True)
        lines = [tuple(b) for b in raw]
        print(f"Loaded {len(lines)} crosswalk lines")
    except Exception as e:
        raise RuntimeError(f"Failed to load lines from {lines_file}: {e}")

    centers = [((b[0] + b[2]) // 2, (b[1] + b[3]) // 2) for b in lines]
    mean_x, mean_y = np.mean([c[0] for c in centers]), np.mean([c[1] for c in centers])
    lines_with_orientation = [(idx, b, 'horizontal' if abs(b[2] - b[0]) >= abs(b[3] - b[1]) else 'vertical',
                              'left' if ((b[0] + b[2]) // 2) < mean_x else 'right',
                              'top' if ((b[1] + b[3]) // 2) < mean_y else 'bottom')
                             for idx, b in enumerate(lines)]

    # Load models
    try:
        print("Loading traffic light detection model...")
        tl_model = AutoDetectionModel.from_pretrained(
            model_type='yolov8', model_path=tl_model_path,
            confidence_threshold=0.4, device='cuda'
        )
        print("Traffic light model loaded")
        
        print("Loading vehicle detection model...")
        veh_model = AutoDetectionModel.from_pretrained(
            model_type='yolov8', model_path=veh_model_path,
            confidence_threshold=0.4, device='cuda'
        )
        print("Vehicle detection model loaded")
    except Exception as e:
        raise RuntimeError(f"Failed to load models: {e}")

    # Video setup
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file {video_path}")

    FPS = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video: {W}x{H} @ {FPS:.1f} FPS ({total_frames} frames)")
    
    # Use H.264 codec for better web compatibility
    fourcc = cv2.VideoWriter_fourcc(*'avc1')  # Changed from 'mp4v' to 'avc1'
    out = cv2.VideoWriter(output_path, fourcc, FPS, (W, H))
    if not out.isOpened():
        cap.release()
        raise ValueError(f"Could not create output video file {output_path}")

    # State
    tl_tracks, veh_tracks = [], {}
    next_tl_id, next_veh_id = 0, 0
    iou_th, TL_IOU_TH = 0.3, 0.5
    MAX_MISS, max_age = 5, 50
    interval = int(FPS * 0.3)
    frame_idx = 0
    total_violations = 0  # Track all violations throughout the video

    print("Starting vehicle tracking and red-light violation detection...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Traffic light detection/update every interval
        if frame_idx % interval == 0:
            try:
                res = get_sliced_prediction(image=frame, detection_model=tl_model,
                                            slice_height=512, slice_width=512,
                                            overlap_height_ratio=0.2, overlap_width_ratio=0.2)
                raw_tl = [(*map(int, obj.bbox.to_xyxy()), obj.category.name, obj.score.value)
                          for obj in res.object_prediction_list]
                dets = non_max_suppression(raw_tl, iou_threshold=0.4,
                                           label_priority=['red', 'yellow', 'green'])
                
                # Debug: Print traffic light detections
                if dets:
                    print(f"Frame {frame_idx}: Detected {len(dets)} traffic lights")
                    for x1, y1, x2, y2, label, conf in dets:
                        print(f"   • {label} light (confidence: {conf:.2f}) at ({x1},{y1})-({x2},{y2})")
            except Exception as e:
                print(f"Error in traffic light detection at frame {frame_idx}: {e}")
                continue

            updated = set()
            for x1, y1, x2, y2, label, _ in dets:
                best_t = max((t for t in tl_tracks),
                             key=lambda t: compute_iou((x1, y1, x2, y2), t['bbox']),
                             default=None)
                if best_t and compute_iou((x1, y1, x2, y2), best_t['bbox']) >= TL_IOU_TH:
                    best_t.update({'bbox': (x1, y1, x2, y2), 'label': label, 'last_seen': frame_idx})
                    updated.add(best_t['id'])
                else:
                    tl_tracks.append({'id': next_tl_id, 'bbox': (x1, y1, x2, y2),
                                      'label': label, 'last_seen': frame_idx,
                                      'position': None, 'line_id': None})
                    updated.add(next_tl_id)
                    next_tl_id += 1

            tl_tracks = [t for t in tl_tracks if frame_idx - t['last_seen'] <= max_age]
            for t in tl_tracks:
                if t['position'] is None and frame_idx <= interval * 2:
                    x1, y1, x2, y2 = t['bbox']
                    pos = classify_edge_position((x1 + x2) // 2, (y1 + y2) // 2, W, H)
                    t['position'] = pos
                    _, lid = select_relevant_line(pos, lines_with_orientation)
                    t['line_id'] = lid
                    print(f"Traffic light {t['id']} ({t['label']}) assigned to line {lid} at position {pos}")

        # Vehicle detection/update every frame
        try:
            res_v = get_sliced_prediction(image=rgb, detection_model=veh_model,
                                          slice_height=512, slice_width=512,
                                          overlap_height_ratio=0.2, overlap_width_ratio=0.2)
            preds = [p for p in res_v.object_prediction_list if p.category.id in (2, 5, 7)]
            boxes = [tuple(map(int, p.bbox.to_xyxy())) for p in preds]
            cents = [((x1 + x2) // 2, (y1 + y2) // 2) for x1, y1, x2, y2 in boxes]
        except Exception as e:
            print(f"Error in vehicle detection at frame {frame_idx}: {e}")
            continue

        used = set()
        for cid, (box, cent) in enumerate(zip(boxes, cents)):
            best = max((vid for vid, tr in veh_tracks.items() if tr['miss'] < MAX_MISS),
                       key=lambda vid: compute_iou(box, veh_tracks[vid]['box']),
                       default=None)
            if best is not None and compute_iou(box, veh_tracks[best]['box']) > iou_th:
                tr = veh_tracks[best]
                old_cent = tr['cent']
                
                # Only check for violations if we have a valid line_id
                if tr['line_id'] is not None and tr['line_id'] < len(lines):
                    line = lines[tr['line_id']]
                    def ccw(A, B, C): return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])
                    def intersect(A, B, C, D):
                        return ccw(A, C, D) != ccw(B, C, D) and ccw(A, B, C) != ccw(A, B, D)

                    new_cent = cent
                    if not tr['crossed'] and intersect(old_cent, new_cent, (line[0], line[1]), (line[2], line[3])):
                        # Check if there's a red light or off light for this line
                        red_light_present = any(t['line_id'] == tr['line_id'] and t['label'] in ['red', 'off'] for t in tl_tracks)
                        if red_light_present:
                            tr['crossed'] = True
                            total_violations += 1
                            print(f"Vehicle {best} crossed red/off light at frame {frame_idx} (Line {tr['line_id']})")

                tr.update({'box': box, 'cent': cent, 'miss': 0})
                used.add(best)
            else:
                _, lid = select_relevant_line('center', lines_with_orientation)
                side = point_side(lines[lid], cent) if lid is not None else 'center'
                veh_tracks[next_veh_id] = {
                    'box': box,
                    'cent': cent,
                    'side': side,
                    'miss': 0,
                    'crossed': False,
                    'line_id': lid
                }
                used.add(next_veh_id)
                if lid is not None:
                    print(f"New vehicle {next_veh_id} assigned to line {lid} at position {side}")
                next_veh_id += 1

        for vid in list(veh_tracks):
            if vid not in used:
                veh_tracks[vid]['miss'] += 1
                if veh_tracks[vid]['miss'] > MAX_MISS:
                    del veh_tracks[vid]

        # Draw and write
        vis = frame.copy()
        
        # Draw traffic light bounding boxes
        for t in tl_tracks:
            x1, y1, x2, y2 = t['bbox']
            if t['label'] in ['red', 'off']:
                color = (0, 0, 255)  # Red for red lights and off lights
            else:
                color = (0, 255, 0)  # Green for yellow/green lights
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(vis, f"TL:{t['label']}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Draw crosswalk lines
        for idx, (x1, y1, x2, y2) in enumerate(lines):
            is_red = any(t['line_id'] == idx and t['label'] in ['red', 'off'] for t in tl_tracks)
            c = (0, 0, 255) if is_red else (0, 255, 0)
            cv2.line(vis, (x1, y1), (x2, y2), c, 2)
            cv2.putText(vis, f"L{idx}", ((x1 + x2) // 2, (y1 + y2) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
        
        # Draw vehicle bounding boxes
        for vid, tr in veh_tracks.items():
            x1, y1, x2, y2 = tr['box']
            col = (0, 0, 255) if tr['crossed'] else (255, 0, 0)
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            cv2.putText(vis, f"V{vid}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        out.write(vis)
        frame_idx += 1

        # Progress update every 100 frames
        if frame_idx % 100 == 0:
            progress = (frame_idx / total_frames) * 100
            print(f"Progress: {progress:.1f}% ({frame_idx}/{total_frames}) - Tracking {len(veh_tracks)} vehicles")

    cap.release()
    out.release()
    
    # Count violations - use the total_violations counter instead of counting at the end
    print(f"Processing complete!")
    print(f"Results: {len(veh_tracks)} vehicles tracked, {total_violations} red-light violations detected")
    print(f"Output saved to: {output_path}")
    
    # Debug summary
    print("\nDebug Summary:")
    print(f"   • Traffic lights detected: {len(tl_tracks)}")
    for t in tl_tracks:
        print(f"     - TL{t['id']}: {t['label']} light at line {t['line_id']} (position: {t['position']})")
    
    print(f"   • Crosswalk lines: {len(lines)}")
    for idx, (x1, y1, x2, y2) in enumerate(lines):
        print(f"     - Line {idx}: ({x1},{y1}) to ({x2},{y2})")
    
    print(f"   • Vehicles tracked: {len(veh_tracks)}")
    for vid, tr in veh_tracks.items():
        status = "VIOLATION" if tr['crossed'] else "OK"
        print(f"     - Vehicle {vid}: line {tr['line_id']}, {status}")

def main(video_path="input_video.mp4"):
    """Main function to run the vehicle tracking and flagging pipeline."""
    track_and_flag_vehicles(video_path)

if __name__ == "__main__":
    main()