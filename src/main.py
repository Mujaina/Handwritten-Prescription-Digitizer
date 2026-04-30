import os
import cv2
import json
import torch
import numpy as np
import spacy
import re
from PIL import Image

# --- THE MONKEY PATCH ---
import torchvision.models.vgg
if not hasattr(torchvision.models.vgg, 'model_urls'):
    torchvision.models.vgg.model_urls = {
        "vgg16_bn": "https://download.pytorch.org/models/vgg16_bn-6c64b313.pth"
    }

from craft_text_detector import Craft
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

def initialize_models():
    """Boots up Vision and NLP models (No Database)."""
    print("\n[BOOT SEQUENCE] Initializing Master Pipeline...")
    
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    
    print(" 1. Loading CRAFT Text Detector (Vision)...")
    craft = Craft(output_dir="data/temp", crop_type="box", cuda=use_cuda)
    
    print(" 2. Loading TrOCR Handwriting Reader (Vision)...")
    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
    reader_model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten").to(device)
    
    print(" 3. Loading SciSpaCy Medical Entity Recognizer (NLP)...")
    nlp = spacy.load("en_core_sci_sm")
    
    print("[BOOT COMPLETE] All systems ready.\n")
    return craft, processor, reader_model, nlp, device

def phase_1_and_2_vision(image_path, craft, processor, reader_model, device):
    """Detects and reads text entirely in RAM."""
    print(f"\n{'='*70}")
    print(f"PROCESSING: {os.path.basename(image_path)}")
    print(f"{'='*70}")
    
    print("[1/2] Running Visual Detection & Recognition (CRAFT + TrOCR)...")
    image = cv2.imread(image_path)
    if image is None:
        return []

    prediction_result = craft.detect_text(image_path)
    boxes = prediction_result["boxes"]
    
    extracted_text_lines = []
    
    for box in boxes:
        box = np.array(box).astype(int)
        x_min, x_max = np.min(box[:, 0]), np.max(box[:, 0])
        y_min, y_max = np.min(box[:, 1]), np.max(box[:, 1])
        
        p = 5
        y_min, y_max = max(0, y_min - p), min(image.shape[0], y_max + p)
        x_min, x_max = max(0, x_min - p), min(image.shape[1], x_max + p)
        
        crop_array = image[y_min:y_max, x_min:x_max]
        rgb_image = cv2.cvtColor(crop_array, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)
        
        pixel_values = processor(pil_image, return_tensors="pt").pixel_values.to(device)
        generated_ids = reader_model.generate(pixel_values, max_new_tokens=50) 
        text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        clean_text = text.strip()
        extracted_text_lines.append(clean_text)
        print(f"  👁️ Saw: {clean_text}")

    return extracted_text_lines

def phase_3_ner_extraction(extracted_lines, nlp):
    """Final NLP pipeline with Human-in-the-Loop (HITL) schema."""
    print("\n[2/2] Extracting Data (Regex Whitelist + SciSpaCy NER)...")
    
    final_results = []
    line_num = 1
    
    # The Unbreakable Fingerprint
    dosage_pattern = re.compile(r'\d+\s*(mg|ml|mcg|g|tab|cap|drop|puff|iu|bid|tid|wks|weeks|days)', re.IGNORECASE)
    
    for line in extracted_lines:
        
        # Rule A: The Ultimate Filter
        if not dosage_pattern.search(line):
            continue
            
        # Rule B: Let the NLP Brain read the mathematically verified line
        doc = nlp(line)
        
        if doc.ents:
            extracted_entity = doc.ents[0].text
            
            # Smart Slice to remove accidental numbers
            match = re.search(r'\d', extracted_entity)
            if match:
                extracted_entity = extracted_entity[:match.start()].strip()
                
            if len(extracted_entity) < 3:
                continue
            
            # The dosage is whatever is left in the line
            dosage = line.replace(extracted_entity, "", 1).strip()
            if dosage.startswith("-") or dosage.startswith(",") or dosage.startswith("x"):
                dosage = dosage[1:].strip()
                
            print(f"  ✓ Extracted: '{extracted_entity}' | Dosage: '{dosage}'")
            
            # THE NEW SAFETY-FIRST HITL SCHEMA
            final_results.append({
                "line_number": line_num,
                "medicine_name": extracted_entity,
                "dosage_instructions": dosage if dosage else "Unknown",
                "is_verified_correct": False,
                "user_corrected_medicine": "",
                "user_corrected_dosage": ""
            })
            line_num += 1
            
    return final_results

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, ".."))
    test_image = os.path.join(project_root, "data", "rx_05.jpg")
    
    if os.path.exists(test_image):
        craft, processor, reader_model, nlp, device = initialize_models()
        raw_lines = phase_1_and_2_vision(test_image, craft, processor, reader_model, device)
        final_verified_data = phase_3_ner_extraction(raw_lines, nlp)
        
        print(f"\n{'='*70}")
        print("FINAL PRODUCTION JSON OUTPUT")
        print(f"{'='*70}")
        print(json.dumps(final_verified_data, indent=2))
    else:
        print(f"✗ Test image not found at {test_image}")