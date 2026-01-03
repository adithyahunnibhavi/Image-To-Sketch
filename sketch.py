import cv2

def generate_sketch(input_path, output_path, style='classic', blur_intensity=21):
    image = cv2.imread(input_path)
    if image is None:
        raise ValueError("Image could not be read. Check file path.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if style == 'classic':
        sketch = apply_classic_sketch(gray, blur_intensity)
    elif style == 'light':
        sketch = apply_classic_sketch(gray, 11)
    elif style == 'dark':
        sketch = apply_classic_sketch(gray, blur_intensity + 10)
        sketch = cv2.convertScaleAbs(sketch, alpha=1.3, beta=-30)
    elif style == 'color':
        sketch = cv2.stylization(image, sigma_s=60, sigma_r=0.07)
    elif style == 'cartoon':
        sketch = cartoon_effect(image)
    elif style == 'canny':
        sketch = cv2.Canny(gray, 50, 150)
    elif style == 'charcoal':
        inverted = 255 - gray
        blurred = cv2.GaussianBlur(inverted, (blur_intensity, blur_intensity), 0)
        inverted_blur = 255 - blurred
        sketch = cv2.divide(inverted, inverted_blur, scale=256.0)
    else:
        sketch = apply_classic_sketch(gray, blur_intensity)

    cv2.imwrite(output_path, sketch)

def apply_classic_sketch(gray, blur_intensity):
    inverted = 255 - gray
    blurred = cv2.GaussianBlur(inverted, (blur_intensity, blur_intensity), 0)
    inverted_blur = 255 - blurred
    return cv2.divide(gray, inverted_blur, scale=256.0)

def cartoon_effect(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.medianBlur(gray, 7)
    edges = cv2.adaptiveThreshold(gray_blur, 255,
                                  cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY, 9, 9)
    color = cv2.bilateralFilter(image, 9, 250, 250)
    return cv2.bitwise_and(color, color, mask=edges)
