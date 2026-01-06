import cv2
import numpy as np
from ikomia.dataprocess.workflow import Workflow
from skimage.morphology import skeletonize
from sklearn.cluster import DBSCAN
from sklearn.linear_model import RANSACRegressor
from scipy import stats
import os

def extract_and_merge_lane_lines(video_path="input_video.mp4", seconds_to_analyze=3):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file {video_path} not found")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_count_limit = int(fps * seconds_to_analyze)

    print(f"📹 Video info: {frame_width}x{frame_height} @ {fps:.1f} FPS")
    print(f"🔍 Analyzing first {seconds_to_analyze} seconds ({frame_count_limit} frames) for lane lines...")

    frame_lines = []
    lines_per_frame = []

    # Setup Ikomia Workflow with YOLOPv2
    try:
        print("🔄 Initializing YOLOPv2 lane detection model...")
        wf = Workflow()
        algo = wf.add_task(name="infer_yolop_v2", auto_connect=True)
        algo.set_parameters({
            "input_size": "640",
            "conf_thres": "0.2",
            "iou_thres": "0.45",
            "object": "False",
            "road_lane": "True"
        })
        print("✅ YOLOPv2 model initialized successfully")
    except Exception as e:
        cap.release()
        raise RuntimeError(f"Failed to initialize YOLOPv2 workflow: {e}")

    # Phase 1: Process frames to detect lines
    frame_num = 0
    print("🚗 Starting lane line detection...")

    while cap.isOpened() and frame_num < frame_count_limit:
        ret, frame = cap.read()
        if not ret:
            break

        frame_num += 1
        if frame_num % 10 == 0:  # Show progress every 10 frames
            progress = (frame_num / frame_count_limit) * 100
            print(f"📊 Processing frame {frame_num}/{frame_count_limit} ({progress:.1f}%)")

        try:
            wf.run_on(frame)
            seg_io = algo.get_output(2)
            mask = seg_io.get_mask()
            lane_mask = (mask == 2).astype(np.uint8)
        except Exception as e:
            print(f"⚠️ Error processing frame {frame_num}: {e}")
            continue

        skeleton = skeletonize(lane_mask > 0).astype(np.uint8) * 255

        lines = cv2.HoughLinesP(skeleton, 1, np.pi / 180, threshold=10,
                                minLineLength=20, maxLineGap=100)

        lines_per_frame.append(len(lines) if lines is not None else 0)

        if lines is not None:
            for line in lines:
                frame_lines.append(line[0])

    cap.release()

    print(f"✅ Processed {frame_num} frames successfully")
    print(f"📊 Detection statistics:")
    print(f"   • Average lines per frame: {np.mean(lines_per_frame):.2f}")
    print(f"   • Most frequent lines per frame: {stats.mode(lines_per_frame, keepdims=False).mode}")
    print(f"   • Total line segments detected: {len(frame_lines)}")

    # Clustering and Merging
    frame_lines = np.array(frame_lines)

    if frame_lines.ndim == 1 and frame_lines.size == 4:
        frame_lines = frame_lines.reshape(1, 4)
    elif frame_lines.size == 0:
        print("❌ No lane lines detected in the video")
        return []

    all_lines = frame_lines

    print("🔄 Clustering and merging lane lines...")

    centers = np.column_stack(((all_lines[:, 0] + all_lines[:, 2]) / 2,
                              (all_lines[:, 1] + all_lines[:, 3]) / 2))
    angles = np.arctan2(all_lines[:, 3] - all_lines[:, 1],
                        all_lines[:, 2] - all_lines[:, 0])

    features = np.column_stack((centers, angles))

    db = DBSCAN(eps=20, min_samples=5).fit(features)

    merged_lines = []
    cluster_count = len(np.unique(db.labels_)) - (1 if -1 in db.labels_ else 0)
    print(f"📊 Found {cluster_count} line clusters")

    for cluster_id in np.unique(db.labels_):
        if cluster_id == -1:
            continue

        cluster_lines = all_lines[db.labels_ == cluster_id]

        all_points = []
        for x1, y1, x2, y2 in cluster_lines:
            all_points.append([x1, y1])
            all_points.append([x2, y2])
        all_points = np.array(all_points)

        try:
            model_ransac = RANSACRegressor().fit(all_points[:, 0].reshape(-1, 1), all_points[:, 1])
            x_min = int(np.min(all_points[:, 0]))
            x_max = int(np.max(all_points[:, 0]))
            y_min = int(model_ransac.predict([[x_min]])[0])
            y_max = int(model_ransac.predict([[x_max]])[0])

            merged_lines.append(((x_min, y_min), (x_max, y_max)))
        except Exception as e:
            print(f"⚠️ Error in RANSAC fitting for cluster {cluster_id}: {e}")

    print(f"✅ Successfully merged {len(merged_lines)} lane lines")
    return merged_lines