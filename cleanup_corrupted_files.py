#!/usr/bin/env python3
"""
Script to safely remove corrupted video files that are causing Content-Length header issues.
"""

import os
from pathlib import Path

def main():
    """Remove corrupted video files"""
    processed_dir = Path("processed")
    
    # List of corrupted files identified by the fix script
    corrupted_files = [
        "01c80193-1c4d-47fa-941f-1ba1a43feeb9_output.mp4",
        "790d0d52-8bf1-4858-9134-932c4a3afd5f_output.mp4", 
        "c234abc2-810e-4472-a06c-0ca54a7ad39f_output.mp4"
    ]
    
    print("Removing corrupted video files...")
    print("=" * 50)
    
    for filename in corrupted_files:
        file_path = processed_dir / filename
        if file_path.exists():
            try:
                # Check file size first
                file_size = file_path.stat().st_size
                print(f"Removing: {filename} (size: {file_size} bytes)")
                
                # Remove the file
                file_path.unlink()
                print(f"✅ Removed: {filename}")
                
            except Exception as e:
                print(f"❌ Error removing {filename}: {e}")
        else:
            print(f"File not found: {filename}")
    
    print("\nCleanup complete!")
    print("The Content-Length header issues should now be resolved.")

if __name__ == "__main__":
    main() 