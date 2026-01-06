import cv2
import numpy as np
import os

def overlay_lane_lines_on_video(video_path="input_video.mp4", merged_lines=None, output_path="processed/intermediate_lanes.mp4"):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file {video_path} not found")
    if not merged_lines:
        raise ValueError("No merged lines provided")

    # Ensure processed directory exists
    os.makedirs("processed", exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"📹 Video: {frame_width}x{frame_height} @ {fps:.1f} FPS ({total_frames} frames)")
    print(f"🎨 Adding {len(merged_lines)} lane lines to video...")

    fourcc = cv2.VideoWriter_fourcc(*'avc1')  # Changed from 'mp4v' to 'avc1' for better web compatibility
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
    if not out.isOpened():
        cap.release()
        raise ValueError(f"Could not create output video file {output_path}")

    def sort_line(pt1, pt2):
        return (pt1, pt2) if pt1[1] < pt2[1] else (pt2, pt1)

    def polygon_center(polygon):
        M = cv2.moments(polygon)
        if M['m00'] == 0:
            return (0, 0)
        return (int(M['m10'] / M['m00']), int(M['m01'] / M['m00']))

    if len(merged_lines) == 3:
        merged_lines_sorted = sorted(merged_lines, key=lambda line: (line[0][0] + line[1][0]) / 2)
        print("🛣️ Detected 3 lane lines - creating lane visualization")
    else:
        merged_lines_sorted = merged_lines
        print(f"🛣️ Detected {len(merged_lines)} lane lines")

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        for pt1, pt2 in merged_lines_sorted:
            cv2.line(frame, pt1, pt2, (0, 0, 255), 3)

        if len(merged_lines_sorted) == 3:
            line1 = sort_line(*merged_lines_sorted[0])
            line2 = sort_line(*merged_lines_sorted[1])
            line3 = sort_line(*merged_lines_sorted[2])

            road1_poly = np.array([line1[0], line1[1], line2[1], line2[0]], dtype=np.int32)
            road2_poly = np.array([line2[0], line2[1], line3[1], line3[0]], dtype=np.int32)

            overlay = frame.copy()
            cv2.fillPoly(overlay, [road1_poly], color=(0, 255, 0))
            cv2.fillPoly(overlay, [road2_poly], color=(255, 0, 0))
            frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)

            center1 = polygon_center(road1_poly)
            center2 = polygon_center(road2_poly)
            cv2.putText(frame, "Left Lane", center1, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 100, 0), 3)
            cv2.putText(frame, "Right Lane", center2, cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 0, 0), 3)

            mid_top, mid_bottom = line2
            vec = np.array([mid_top[0] - mid_bottom[0], mid_top[1] - mid_bottom[1]])
            if np.linalg.norm(vec) != 0:
                unit = vec / np.linalg.norm(vec)
                arrow_len = 100
                start_right = center2
                end_right = (int(center2[0] + unit[0]*arrow_len),
                             int(center2[1] + unit[1]*arrow_len))
                start_left = center1
                end_left = (int(center1[0] - unit[0]*arrow_len),
                            int(center1[1] - unit[1]*arrow_len))
                cv2.arrowedLine(frame, start_right, end_right, (0, 255, 0), 4, tipLength=0.3)
                cv2.arrowedLine(frame, start_left, end_left, (0, 0, 255), 4, tipLength=0.3)

        out.write(frame)
        frame_idx += 1
        if frame_idx % 50 == 0:
            progress = (frame_idx / total_frames) * 100
            print(f"📊 Progress: {progress:.1f}% ({frame_idx}/{total_frames} frames processed)")

    cap.release()
    out.release()
    print(f"✅ Video processing complete!")
    print(f"🎬 Output saved to: {os.path.abspath(output_path)}")