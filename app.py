
from flask import Flask, render_template, request, send_file
import cv2
import numpy as np
import os
from datetime import datetime

app = Flask(__name__)
UPLOAD_FOLDER = 'static/output'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

def apply_sketch_effect(img, style, blur_intensity):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur_value = int(blur_intensity)
    if blur_value % 2 == 0:
        blur_value += 1
    if blur_value < 3:
        blur_value = 3

    if style == 'light':
        inv = 255 - gray
        blur = cv2.GaussianBlur(inv, (blur_value, blur_value), 0)
        sketch = cv2.divide(gray, 255 - blur, scale=256)
        sketch = cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)
    elif style == 'classic':
        inv = 255 - gray
        blur = cv2.GaussianBlur(inv, (blur_value, blur_value), 0)
        sketch = cv2.divide(gray, blur, scale=256)
        sketch = cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)
    elif style == 'dark':
        inv = 255 - gray
        blur = cv2.GaussianBlur(inv, (blur_value, blur_value), 0)
        sketch = cv2.divide(gray, blur, scale=128)
        sketch = cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)
    elif style == 'color':
        # Slightly enhance contrast
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        cl = clahe.apply(l)
        enhanced = cv2.merge((cl, a, b))
        sketch = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    elif style == 'charcoal':
        blur = cv2.medianBlur(gray, blur_value)
        edges = cv2.Laplacian(blur, cv2.CV_8U, ksize=5)
        _, sketch = cv2.threshold(edges, 100, 255, cv2.THRESH_BINARY_INV)
        sketch = cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)
    elif style == 'canny':
        edges = cv2.Canny(gray, 50, 150)
        sketch = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    elif style == 'cartoon':
        # cartoon effect with edge enhancement
        gray_blur = cv2.medianBlur(gray, 7)
        edges = cv2.adaptiveThreshold(gray_blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                      cv2.THRESH_BINARY, 9, 9)
        color = cv2.bilateralFilter(img, 9, 300, 300)
        sketch = cv2.bitwise_and(color, color, mask=edges)
    else:
        sketch = img
    return sketch

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    file = request.files['image']
    style = request.form['style']
    blur_intensity = request.form['blur']
    if file:
        img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
        sketch = apply_sketch_effect(img, style, blur_intensity)

        filename = datetime.now().strftime('%Y%m%d%H%M%S') + '.png'
        path = os.path.join(UPLOAD_FOLDER, filename)
        cv2.imwrite(path, sketch)
        return {'filename': filename}
    return {'error': 'No file uploaded'}

@app.route('/download/<filename>')
def download(filename):
    return send_file(os.path.join(UPLOAD_FOLDER, filename), as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True)
