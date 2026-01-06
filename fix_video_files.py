#!/usr/bin/env python3
"""
Script to check and fix corrupted video files in the processed directory.
This helps resolve Content-Length header issues by ensuring video files are properly formatted.
"""

import os
import cv2
import shutil
from pathlib import Path

def check_video_file(file_path):
    """Check if a video file is valid and can be opened"""
    try:
        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            return False, "Could not open video file"
        
        # Get basic video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        cap.release()
        
        if fps <= 0 or width <= 0 or height <= 0 or frame_count <= 0:
            return False, f"Invalid video properties: fps={fps}, size={width}x{height}, frames={frame_count}"
        
        return True, f"Valid video: {width}x{height} @ {fps:.1f}fps, {frame_count} frames"
        
    except Exception as e:
        return False, f"Error checking video: {str(e)}"

def fix_video_file(input_path, output_path):
    """Attempt to fix a corrupted video file by re-encoding it"""
    try:
        print(f"Attempting to fix: {input_path}")
        
        # Open the input video
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print(f"Could not open input video: {input_path}")
            return False
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create output video writer with H.264 codec
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            print(f"Could not create output video: {output_path}")
            cap.release()
            return False
        
        # Read and write frames
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            out.write(frame)
            frame_count += 1
            
            if frame_count % 100 == 0:
                print(f"Processed {frame_count} frames...")
        
        cap.release()
        out.release()
        
        print(f"Successfully re-encoded video: {frame_count} frames")
        return True
        
    except Exception as e:
        print(f"Error fixing video: {str(e)}")
        return False

def main():
    """Main function to check and fix video files"""
    processed_dir = Path("processed")
    
    if not processed_dir.exists():
        print("Processed directory not found!")
        return
    
    print("Checking video files in processed directory...")
    print("=" * 50)
    
    video_files = list(processed_dir.glob("*.mp4"))
    print(f"Found {len(video_files)} video files")
    
    corrupted_files = []
    valid_files = []
    
    for video_file in video_files:
        print(f"\nChecking: {video_file.name}")
        is_valid, message = check_video_file(str(video_file))
        
        if is_valid:
            print(f"✅ {message}")
            valid_files.append(video_file)
        else:
            print(f"❌ {message}")
            corrupted_files.append(video_file)
    
    print("\n" + "=" * 50)
    print(f"Valid files: {len(valid_files)}")
    print(f"Corrupted files: {len(corrupted_files)}")
    
    if corrupted_files:
        print("\nAttempting to fix corrupted files...")
        print("=" * 50)
        
        for corrupted_file in corrupted_files:
            backup_path = corrupted_file.with_suffix('.mp4.backup')
            fixed_path = corrupted_file.with_name(f"fixed_{corrupted_file.name}")
            
            # Create backup
            shutil.copy2(corrupted_file, backup_path)
            print(f"Created backup: {backup_path}")
            
            # Attempt to fix
            if fix_video_file(str(corrupted_file), str(fixed_path)):
                # Replace original with fixed version
                shutil.move(fixed_path, corrupted_file)
                print(f"✅ Fixed: {corrupted_file.name}")
            else:
                print(f"❌ Failed to fix: {corrupted_file.name}")
                # Remove failed attempt
                if fixed_path.exists():
                    fixed_path.unlink()
    
    print("\nVideo file check complete!")

if __name__ == "__main__":
    main() 