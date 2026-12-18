import cv2
import numpy as np
from PIL import Image, ImageOps
from torchvision import transforms

INPUT_SIZE = 512
normalize_transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
def letterbox(image, size=INPUT_SIZE, is_mask=False):
    width, height = image.size
    scale = min(size / width, size / height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    if is_mask:
        interpolation = Image.Resampling.NEAREST
        fill = 0
    else:
        interpolation = Image.Resampling.BILINEAR
        image = image.convert('RGB')
        fill = (0, 0, 0)
    resized = image.resize((new_width, new_height), interpolation)
    left = (size - new_width) // 2
    top = (size - new_height) // 2
    right = size - new_width - left
    bottom = size - new_height - top
    padded = ImageOps.expand(resized, border=(left, top, right, bottom), fill=fill)
    return padded
def preprocess_image(image, size=INPUT_SIZE):
    image = letterbox(image, size=size)
    image_tensor = normalize_transform(image)
    return image_tensor
def detect_orientation_from_image(image, upright_template, inverted_template, margin_threshold=0.05):
    gray = np.array(image.convert('L'))
    gray = cv2.resize(gray, (320, 240), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    upright_match = cv2.matchTemplate(gray, upright_template, cv2.TM_CCOEFF_NORMED)
    inverted_match = cv2.matchTemplate(gray, inverted_template, cv2.TM_CCOEFF_NORMED)
    upright_score = float(upright_match.max())
    inverted_score = float(inverted_match.max())
    margin = abs(upright_score - inverted_score)
    if margin < margin_threshold:
        orientation = 'Uncertain'
    elif upright_score > inverted_score:
        orientation = 'Upright'
    else:
        orientation = 'Inverted'
    return (orientation, margin)
