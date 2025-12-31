from flask import Flask, render_template, request, send_file, Response, url_for
import os
import cv2
import numpy as np
from datetime import datetime
import io
from werkzeug.utils import secure_filename
import json

app = Flask(__name__)

# Folder to store uploads
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ------------------------------
# Helper function: Pencil Sketch
# ------------------------------
def pencil_sketch(image, intensity=21, enhance_edges=True):
    """Convert image to pencil sketch using OpenCV."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Smooth the image
    gray_blur = cv2.GaussianBlur(gray, (intensity, intensity),0)
    
    # Divide gray by blurred image
    sketch = cv2.divide(gray, gray_blur, scale=256)
    
    if enhance_edges:
        edges = cv2.Canny(gray, 50, 150)
        sketch = cv2.addWeighted(sketch, 0.8, edges, 0.2, 0)
    
    return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)

# Home Page
# ------------------------------
@app.route('/', methods=['GET', 'POST'])
def index():
    uploaded_image = None
    if request.method == 'POST':
        if 'image' not in request.files:
            return render_template('index.html', uploaded_image=None)
        
        file = request.files['image']
        if file.filename == '':
            return render_template('index.html', uploaded_image=None)
        
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            uploaded_image = filename
    
    return render_template('index.html', uploaded_image=uploaded_image)

# Process Image for Sketch
# ------------------------------
@app.route('/process_image/<filename>')
def process_image(filename):
    intensity = int(request.args.get('intensity', 21))
    edges = request.args.get('edges', 'true') == 'true'

    img_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(img_path):
        return "Image not found", 404

    image = cv2.imread(img_path)
    sketch = pencil_sketch(image, intensity=intensity, enhance_edges=edges)

    _, buffer = cv2.imencode('.jpg', sketch)
    return Response(buffer.tobytes(), mimetype='image/jpeg')

# Crop Image (POST)
# ------------------------------
@app.route('/crop_image', methods=['POST'])
def crop_image():
    data = request.get_json()
    filename = data.get('filename')
    x, y, w, h = map(int, [data.get('x'), data.get('y'), data.get('w'), data.get('h')])
    intensity = int(data.get('intensity', 21))
    edges = str(data.get('edges')).lower() == 'true'

    img_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(img_path):
        return "File not found", 404

    image = cv2.imread(img_path)

    # Safe cropping (avoid out of bounds)
    h_img, w_img = image.shape[:2]
    x = max(0, min(x, w_img))
    y = max(0, min(y, h_img))
    w = min(w, w_img - x)
    h = min(h, h_img - y)

    cropped = image[y:y+h, x:x+w]
    sketch = pencil_sketch(cropped, intensity=intensity, enhance_edges=edges)

    # Return processed image as blob
    _, buffer = cv2.imencode('.jpg', sketch)
    return Response(buffer.tobytes(), mimetype='image/jpeg')

if __name__ == '__main__':
    app.run(debug=True)
