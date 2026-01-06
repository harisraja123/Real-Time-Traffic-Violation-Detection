from flask import Flask, render_template, request, redirect, url_for, flash, send_file, Response
import os
import shutil
from werkzeug.utils import secure_filename
import subprocess
import sys
from datetime import datetime
import re

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'  # Change this to a secure secret key

# Get the directory where app.py is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Configuration
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
PROCESSED_FOLDER = os.path.join(BASE_DIR, 'processed')
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}

# Create directories if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['PROCESSED_FOLDER'] = PROCESSED_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size

# Add static file serving for processed videos
@app.route('/static/videos/<filename>')
def static_video(filename):
    """Serve video files as static content"""
    try:
        file_path = os.path.join(app.config['PROCESSED_FOLDER'], filename)
        if not os.path.exists(file_path):
            return "File not found", 404
        
        return send_file(file_path, mimetype='video/mp4')
    except Exception as e:
        return f"Error: {str(e)}", 500

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def process_video(video_path):
    """Process video using the main.py pipeline"""
    try:
        print(f"Processing video: {video_path}")
        # Run the main.py script with the video path
        result = subprocess.run([sys.executable, 'main.py', video_path], 
                              capture_output=True, text=True, timeout=500)  # 5 minute timeout
        
        print(f"Process result: {result.returncode}")
        print(f"Process stdout: {result.stdout}")
        print(f"Process stderr: {result.stderr}")
        
        if result.returncode == 0:
            return True, result.stdout
        else:
            return False, f"Error: {result.stderr}"
    except subprocess.TimeoutExpired:
        return False, "Processing timed out (took longer than 5 minutes)"
    except Exception as e:
        return False, f"Processing error: {str(e)}"

@app.route('/')
def index():
    print("Index route accessed")
    return render_template('index.html')

@app.route('/test')
def test():
    return "Flask app is working!"

@app.route('/debug/video/<filename>')
def debug_video(filename):
    """Debug route to check video file information"""
    try:
        file_path = os.path.join(app.config['PROCESSED_FOLDER'], filename)
        if not os.path.exists(file_path):
            return f"File not found: {file_path}", 404
        
        file_size = os.path.getsize(file_path)
        file_info = {
            'filename': filename,
            'path': file_path,
            'size_bytes': file_size,
            'size_mb': round(file_size / (1024 * 1024), 2),
            'exists': True,
            'readable': os.access(file_path, os.R_OK)
        }
        
        return f"""
        <h2>Video File Debug Info</h2>
        <pre>{file_info}</pre>
        <p><a href="/view/{filename}">Try viewing video</a></p>
        <p><a href="/download/{filename}">Download video</a></p>
        """
    except Exception as e:
        return f"Error: {str(e)}", 500

@app.route('/upload', methods=['POST'])
def upload_file():
    print("Upload route accessed")
    print(f"Request method: {request.method}")
    print(f"Request files: {list(request.files.keys()) if request.files else 'No files'}")
    print(f"Request form: {list(request.form.keys()) if request.form else 'No form data'}")
    
    if 'video' not in request.files:
        print("No video file in request")
        flash('No video file selected')
        return redirect(url_for('index'))
    
    file = request.files['video']
    print(f"File object: {file}")
    print(f"File filename: {file.filename}")
    print(f"File content type: {file.content_type}")
    
    if file.filename == '':
        print("Empty filename")
        flash('No video file selected')
        return redirect(url_for('index'))
    
    print(f"Processing file: {file.filename}")
    
    if file and allowed_file(file.filename):
        # Create a unique filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = secure_filename(file.filename)
        name, ext = os.path.splitext(filename)
        unique_filename = f"{name}_{timestamp}{ext}"
        
        # Save uploaded file
        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        print(f"Saving file to: {upload_path}")
        file.save(upload_path)
        
        print(f"File saved successfully to: {upload_path}")
        flash(f'Video uploaded successfully: {filename}')
        
        # Process the video
        flash('Processing video... This may take a few minutes.')
        print(f"Starting video processing for: {upload_path}")
        success, message = process_video(upload_path)
        print(f"Processing completed. Success: {success}")
        print(f"Processing message: {message}")
        
        if success:
            # Check if output file exists in multiple possible locations
            possible_output_paths = [
                os.path.join(app.config['PROCESSED_FOLDER'], 'output_flagged.mp4'),  # processed folder
            ]
            
            print(f"Checking for output file in these locations: {possible_output_paths}")
            output_path = None
            for path in possible_output_paths:
                if os.path.exists(path):
                    output_path = path
                    print(f"Found output file at: {path}")
                    break
            
            if output_path:
                # Verify the output file is valid before copying
                try:
                    # Check if file exists and has reasonable size
                    if os.path.exists(output_path):
                        file_size = os.path.getsize(output_path)
                        if file_size < 1000:  # Less than 1KB is suspicious
                            print(f"Warning: Output file is very small ({file_size} bytes), may be corrupted")
                            flash('Processing completed but output file appears to be corrupted')
                            return render_template('result.html', 
                                                 original_video=unique_filename,
                                                 processed_video=None,
                                                 processing_log=message)
                        
                        # Try to open the video to verify it's valid
                        import cv2
                        cap = cv2.VideoCapture(output_path)
                        if not cap.isOpened():
                            print(f"Warning: Output file cannot be opened as video")
                            flash('Processing completed but output file is not a valid video')
                            return render_template('result.html', 
                                                 original_video=unique_filename,
                                                 processed_video=None,
                                                 processing_log=message)
                        cap.release()
                        
                        # Copy the output to processed folder with unique name
                        processed_filename = f"processed_{name}_{timestamp}.mp4"
                        processed_path = os.path.join(app.config['PROCESSED_FOLDER'], processed_filename)
                        shutil.copy2(output_path, processed_path)
                        
                        print(f"Processing successful, output: {processed_path}")
                        flash('Video processed successfully!')
                        return render_template('result.html', 
                                             original_video=unique_filename,
                                             processed_video=processed_filename,
                                             processing_log=message)
                    else:
                        print(f"Output file does not exist: {output_path}")
                        flash('Processing completed but output file not found')
                        return render_template('result.html', 
                                             original_video=unique_filename,
                                             processed_video=None,
                                             processing_log=message)
                        
                except Exception as e:
                    print(f"Error verifying output file: {e}")
                    flash('Processing completed but output file verification failed')
                    return render_template('result.html', 
                                         original_video=unique_filename,
                                         processed_video=None,
                                         processing_log=message)
            else:
                print(f"Output file not found in any of these locations: {possible_output_paths}")
                # List all files in current directory and processed folder for debugging
                print(f"Files in current directory: {os.listdir('.')}")
                if os.path.exists(app.config['PROCESSED_FOLDER']):
                    print(f"Files in processed folder: {os.listdir(app.config['PROCESSED_FOLDER'])}")
                flash('Processing completed but output file not found')
                return render_template('result.html', 
                                     original_video=unique_filename,
                                     processed_video=None,
                                     processing_log=message)
        else:
            print(f"Processing failed: {message}")
            flash(f'Processing failed: {message}')
            return render_template('result.html', 
                                 original_video=unique_filename,
                                 processed_video=None,
                                 processing_log=message)
    else:
        print(f"Invalid file type: {file.filename}")
        flash('Invalid file type. Please upload a video file (mp4, avi, mov, mkv)')
        return redirect(url_for('index'))

@app.route('/download/<filename>')
def download_file(filename):
    """Download processed video file"""
    try:
        return send_file(os.path.join(app.config['PROCESSED_FOLDER'], filename),
                        as_attachment=True)
    except FileNotFoundError:
        flash('File not found')
        return redirect(url_for('index'))

@app.route('/view/<filename>')
def view_file(filename):
    """View video file with proper streaming support"""
    try:
        file_path = os.path.join(app.config['PROCESSED_FOLDER'], filename)
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
            flash('File not found')
            return redirect(url_for('index'))
        
        print(f"Serving video file: {file_path}")
        file_size = os.path.getsize(file_path)
        print(f"File size: {file_size} bytes")
        
        # Check if file is empty or corrupted
        if file_size == 0:
            print(f"Warning: File {filename} is empty")
            flash('Video file is empty or corrupted')
            return redirect(url_for('index'))
        
        # Set proper MIME type for video files
        mime_type = 'video/mp4'
        if filename.lower().endswith('.avi'):
            mime_type = 'video/x-msvideo'
        elif filename.lower().endswith('.mov'):
            mime_type = 'video/quicktime'
        elif filename.lower().endswith('.mkv'):
            mime_type = 'video/x-matroska'
        
        print(f"Using MIME type: {mime_type}")
        
        # Check if this is a range request
        range_header = request.headers.get('Range', None)
        
        if range_header:
            # Handle range requests for better streaming
            try:
                byte1, byte2 = 0, None
                m = re.search('bytes=(\d+)-(\d*)', range_header)
                groups = m.groups()
                
                if groups[0]:
                    byte1 = int(groups[0])
                if groups[1]:
                    byte2 = int(groups[1])
                
                if byte2 is None:
                    byte2 = file_size - 1
                
                length = byte2 - byte1 + 1
                
                with open(file_path, 'rb') as f:
                    f.seek(byte1)
                    data = f.read(length)
                
                response = Response(data, 206, mimetype=mime_type, direct_passthrough=True)
                response.headers.add('Accept-Ranges', 'bytes')
                response.headers.add('Content-Range', f'bytes {byte1}-{byte2}/{file_size}')
                response.headers.add('Content-Length', str(length))
                response.headers.add('Cache-Control', 'public, max-age=3600')
                
                return response
                
            except Exception as e:
                print(f"Error handling range request: {e}")
                # Fall back to regular file serving
                pass
        
        # Regular file serving for non-range requests
        response = send_file(file_path, mimetype=mime_type)
        response.headers.add('Accept-Ranges', 'bytes')
        response.headers.add('Cache-Control', 'public, max-age=3600')
        
        return response
        
    except FileNotFoundError:
        print(f"FileNotFoundError for: {filename}")
        flash('File not found')
        return redirect(url_for('index'))
    except Exception as e:
        print(f"Error serving video {filename}: {str(e)}")
        flash(f'Error viewing file: {str(e)}')
        return redirect(url_for('index'))

if __name__ == '__main__':
    print("Starting Flask app...")
    print(f"Upload folder: {UPLOAD_FOLDER}")
    print(f"Processed folder: {PROCESSED_FOLDER}")
    app.run(debug=True, host='0.0.0.0', port=5000)