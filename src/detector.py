# src/detector.py

import os
import cv2
import torch
import numpy as np

# --- THE MONKEY PATCH ---
# Modern PyTorch removed 'model_urls'. We inject the exact URL CRAFT is looking for
# so it can successfully download its base VGG16 brain without crashing.
import torchvision.models.vgg
if not hasattr(torchvision.models.vgg, 'model_urls'):
    torchvision.models.vgg.model_urls = {
        "vgg16_bn": "https://download.pytorch.org/models/vgg16_bn-6c64b313.pth"
    }
# ------------------------

from craft_text_detector import Craft

def setup_detector():
    """Initializes the CRAFT Neural Network."""
    # Automatically use your RTX GPU if PyTorch installed correctly
    use_cuda = torch.cuda.is_available()
    print(f"Initializing CRAFT Text Detector (CUDA Enabled: {use_cuda})...")
    
    # Load the model
    craft = Craft(output_dir="data/temp", crop_type="box", cuda=use_cuda)
    return craft

def detect_and_crop_lines(craft, image_path, output_folder):
    """Finds handwriting and slices it into individual cropped images."""
    os.makedirs(output_folder, exist_ok=True)
    
    print(f"Reading image: {os.path.basename(image_path)}")
    image = cv2.imread(image_path)
    
    if image is None:
        print(f"✗ Error: Could not load image at {image_path}")
        return []

    # Run the neural network to find text
    print("Detecting handwriting regions...")
    prediction_result = craft.detect_text(image_path)
    
    # CRAFT returns coordinates for bounding boxes
    boxes = prediction_result["boxes"]
    print(f"✓ Found {len(boxes)} text regions. Cropping now...")
    
    crop_paths = []
    
    for i, box in enumerate(boxes):
        # Convert the dynamic polygon into a straight rectangle
        box = np.array(box).astype(int)
        x_min, x_max = np.min(box[:, 0]), np.max(box[:, 0])
        y_min, y_max = np.min(box[:, 1]), np.max(box[:, 1])
        
        # Add a 5-pixel padding so we don't cut off cursive loops
        padding = 5
        y_min = max(0, y_min - padding)
        y_max = min(image.shape[0], y_max + padding)
        x_min = max(0, x_min - padding)
        x_max = min(image.shape[1], x_max + padding)
        
        # Slice the image
        crop = image[y_min:y_max, x_min:x_max]
        
        # Save the slice
        crop_filename = f"crop_{i:02d}.jpg"
        crop_path = os.path.join(output_folder, crop_filename)
        cv2.imwrite(crop_path, crop)
        crop_paths.append(crop_path)
        
    return crop_paths

if __name__ == "__main__":
    # Define our paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, ".."))
    
    test_image = os.path.join(project_root, "data", "rx_05.jpg")
    output_crops_folder = os.path.join(project_root, "data", "crops")
    
    # Run Phase 1
    if os.path.exists(test_image):
        craft_model = setup_detector()
        saved_crops = detect_and_crop_lines(craft_model, test_image, output_crops_folder)
        
        print("\nPhase 1 Complete! Check the 'data/crops' folder.")
    else:
        print(f"Please put your test image at: {test_image}")