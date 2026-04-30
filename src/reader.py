# src/reader.py

import os
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

def setup_reader():
    """Downloads and loads the Microsoft TrOCR Handwriting model."""
    print("Loading TrOCR Processor & Model (This may take a minute on first run)...")
    
    # We use the 'base' handwritten model. It's the perfect balance of speed and accuracy.
    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
    model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")
    
    # Push the heavy model to your RTX GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"✓ TrOCR Model loaded successfully on: {device.type.upper()}")
    
    return processor, model, device

def read_cropped_images(processor, model, device, crops_folder):
    """Loops through the cropped images and reads the cursive text."""
    if not os.path.exists(crops_folder):
        print(f"✗ Error: Crops folder not found at {crops_folder}")
        return []
        
    crop_files = sorted([f for f in os.listdir(crops_folder) if f.endswith(('.jpg', '.png'))])
    
    if not crop_files:
        print("✗ No cropped images found to read.")
        return []

    print(f"\nFound {len(crop_files)} image crops. Starting handwriting recognition...\n")
    print("-" * 50)
    
    extracted_text_lines = []
    
    for crop_file in crop_files:
        img_path = os.path.join(crops_folder, crop_file)
        
        # 1. Load the image and convert to standard RGB
        image = Image.open(img_path).convert("RGB")
        
        # 2. Prepare the image for the neural network
        pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)
        
        # 3. Generate the text prediction
        generated_ids = model.generate(pixel_values)
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        # Format and save
        clean_text = generated_text.strip()
        extracted_text_lines.append(clean_text)
        
        print(f"👁️ {crop_file}  ->  '{clean_text}'")
        
    print("-" * 50)
    return extracted_text_lines

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, ".."))
    
    crops_folder = os.path.join(project_root, "data", "crops")
    
    # Run Phase 2
    processor, model, device = setup_reader()
    results = read_cropped_images(processor, model, device, crops_folder)
    
    print("\nPhase 2 Complete! Here is the combined raw text:")
    print(" ".join(results))