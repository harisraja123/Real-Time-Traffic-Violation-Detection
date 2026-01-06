# Troubleshooting Guide

## 🚨 Common Issues and Solutions

### Video Processing Issues

#### 1. **Content-Length Header Errors**

**Error Message**:
```
Failed to load resource: net::ERR_RESPONSE_HEADERS_MULTIPLE_CONTENT_LENGTH
```

**Cause**: Duplicate Content-Length headers in HTTP response

**Solution**:
1. Run the cleanup script:
   ```bash
   python cleanup_corrupted_files.py
   ```

2. Check for corrupted video files:
   ```bash
   python fix_video_files.py
   ```

3. Restart the Flask application

**Prevention**: The system now includes automatic validation to prevent corrupted files

---

#### 2. **Video File Not Found**

**Error Message**:
```
FileNotFoundError: Video file input_video.mp4 not found
```

**Cause**: Video file doesn't exist or path is incorrect

**Solution**:
1. Verify file exists:
   ```bash
   ls -la input_video.mp4
   ```

2. Check file permissions:
   ```bash
   chmod 644 input_video.mp4
   ```

3. Use absolute path if needed

---

#### 3. **Model Files Missing**

**Error Message**:
```
FileNotFoundError: Model file best_traffic_med_yolo_v8.pt not found
```

**Cause**: Required model files are not present

**Solution**:
1. Download required models:
   - `best_traffic_med_yolo_v8.pt` - Traffic light detection
   - `yolo11m.pt` - Vehicle detection
   - `Amazing crosswalk yolo model.pt` - Crosswalk detection

2. Place models in the project root directory

3. Verify model file integrity

---

#### 4. **CUDA Out of Memory**

**Error Message**:
```
RuntimeError: CUDA out of memory
```

**Cause**: GPU memory insufficient for model inference

**Solution**:
1. Reduce batch size in model configuration
2. Use CPU instead of GPU:
   ```python
   device = 'cpu'  # Instead of 'cuda'
   ```
3. Close other GPU-intensive applications
4. Reduce video resolution

---

#### 5. **Processing Timeout**

**Error Message**:
```
Processing timed out (took longer than 5 minutes)
```

**Cause**: Video processing takes too long

**Solution**:
1. Reduce video resolution
2. Process shorter video segments
3. Increase timeout limit in `app.py`:
   ```python
   timeout=600  # 10 minutes instead of 300
   ```

---

### Web Interface Issues

#### 6. **Flask App Won't Start**

**Error Message**:
```
Address already in use
```

**Cause**: Port 5000 is already occupied

**Solution**:
1. Find and kill the process:
   ```bash
   lsof -ti:5000 | xargs kill -9
   ```

2. Use a different port:
   ```python
   app.run(debug=True, host='0.0.0.0', port=5001)
   ```

---

#### 7. **Upload Fails**

**Error Message**:
```
File too large
```

**Cause**: File exceeds size limit

**Solution**:
1. Increase file size limit in `app.py`:
   ```python
   app.config['MAX_CONTENT_LENGTH'] = 1000 * 1024 * 1024  # 1GB
   ```

2. Compress video before upload

---

#### 8. **Video Won't Play in Browser**

**Error Message**:
```
Video format not supported
```

**Cause**: Browser doesn't support video codec

**Solution**:
1. Check video codec compatibility
2. Convert to H.264 codec:
   ```bash
   ffmpeg -i input.mp4 -c:v libx264 output.mp4
   ```

3. Use different browser

---

### Model and Detection Issues

#### 9. **No Traffic Lights Detected**

**Symptoms**: System always uses lane pipeline

**Cause**: Traffic light detection model not working properly

**Solution**:
1. Check model file integrity
2. Verify confidence threshold:
   ```python
   confidence_threshold=0.3  # Lower threshold
   ```

3. Check video quality and lighting

---

#### 10. **Poor Detection Accuracy**

**Symptoms**: Many false positives or missed detections

**Cause**: Model parameters not optimized for video

**Solution**:
1. Adjust confidence thresholds:
   ```python
   TL_CONFIDENCE_THRESHOLD = 0.5  # Increase for fewer false positives
   VEH_CONFIDENCE_THRESHOLD = 0.5
   ```

2. Tune IoU thresholds:
   ```python
   TL_IOU_THRESHOLD = 0.6
   VEH_IOU_THRESHOLD = 0.4
   ```

3. Check video quality and resolution

---

#### 11. **Tracking Issues**

**Symptoms**: Vehicle IDs change frequently

**Cause**: Tracking parameters not optimal

**Solution**:
1. Adjust tracking parameters:
   ```python
   max_age=50        # Increase for longer tracking
   n_init=3          # Increase for more stable tracks
   ```

2. Improve detection accuracy first

---

### System Performance Issues

#### 12. **Slow Processing**

**Symptoms**: Video processing takes too long

**Cause**: Insufficient computational resources

**Solution**:
1. Use GPU acceleration
2. Reduce video resolution
3. Process shorter segments
4. Close other applications

---

#### 13. **High Memory Usage**

**Symptoms**: System becomes unresponsive

**Cause**: Memory leaks or large video files

**Solution**:
1. Monitor memory usage:
   ```bash
   htop
   ```

2. Process smaller video files
3. Restart application periodically

---

### Installation and Dependencies

#### 14. **Import Errors**

**Error Message**:
```
ModuleNotFoundError: No module named 'sahi'
```

**Cause**: Missing Python dependencies

**Solution**:
1. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```

2. Create virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   venv\Scripts\activate     # Windows
   ```

---

#### 15. **OpenCV Issues**

**Error Message**:
```
cv2.error: OpenCV(4.x.x) error
```

**Cause**: OpenCV installation problems

**Solution**:
1. Reinstall OpenCV:
   ```bash
   pip uninstall opencv-python
   pip install opencv-python
   ```

2. Install additional OpenCV modules:
   ```bash
   pip install opencv-contrib-python
   ```

---

#### 16. **CUDA Issues**

**Error Message**:
```
CUDA not available
```

**Cause**: CUDA not properly installed or configured

**Solution**:
1. Check CUDA installation:
   ```bash
   nvidia-smi
   ```

2. Install CUDA-compatible PyTorch:
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

3. Use CPU fallback if CUDA unavailable

---

### File System Issues

#### 17. **Permission Denied**

**Error Message**:
```
PermissionError: [Errno 13] Permission denied
```

**Cause**: Insufficient file permissions

**Solution**:
1. Check directory permissions:
   ```bash
   ls -la uploads/ processed/
   ```

2. Fix permissions:
   ```bash
   chmod 755 uploads/ processed/
   chmod 644 *.mp4
   ```

---

#### 18. **Disk Space Issues**

**Error Message**:
```
OSError: [Errno 28] No space left on device
```

**Cause**: Insufficient disk space

**Solution**:
1. Check disk space:
   ```bash
   df -h
   ```

2. Clean up old files:
   ```bash
   rm -rf processed/*.mp4
   rm -rf uploads/*.mp4
   ```

3. Increase disk space

---

### Network and Connectivity

#### 19. **Web Interface Not Accessible**

**Symptoms**: Can't access http://localhost:5000

**Cause**: Network configuration issues

**Solution**:
1. Check if Flask is running:
   ```bash
   ps aux | grep python
   ```

2. Check firewall settings
3. Try different host:
   ```python
   app.run(debug=True, host='127.0.0.1', port=5000)
   ```

---

#### 20. **Upload Timeout**

**Symptoms**: Upload fails after some time

**Cause**: Network timeout or large file

**Solution**:
1. Increase timeout in web server
2. Use smaller video files
3. Check network stability

---

## 🔧 Diagnostic Tools

### Video File Analysis

```bash
# Check video properties
ffprobe input_video.mp4

# Validate video file
python fix_video_files.py

# Check file integrity
file input_video.mp4
```

### System Diagnostics

```bash
# Check GPU status
nvidia-smi

# Monitor system resources
htop

# Check disk space
df -h

# Check memory usage
free -h
```

### Application Logs

```bash
# Check Flask logs
tail -f app.log

# Check Python errors
python -c "import cv2; print(cv2.__version__)"
python -c "import torch; print(torch.cuda.is_available())"
```

## 📞 Getting Help

### Before Asking for Help

1. **Check this troubleshooting guide**
2. **Run diagnostic tools**
3. **Check application logs**
4. **Verify system requirements**

### Information to Provide

When reporting issues, include:

1. **Error message** (exact text)
2. **System information**:
   - OS version
   - Python version
   - GPU model (if applicable)
   - Available memory

3. **Video file information**:
   - Format and codec
   - Resolution and duration
   - File size

4. **Steps to reproduce**:
   - Exact commands used
   - Input files
   - Expected vs actual behavior

### Support Channels

1. **GitHub Issues**: Create detailed issue reports
2. **Documentation**: Check README and API docs
3. **Community**: Search existing discussions

---

*This troubleshooting guide covers the most common issues. For specific problems, check the error logs and system diagnostics.* 