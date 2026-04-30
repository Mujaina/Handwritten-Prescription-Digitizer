# api.py
import os
import tempfile
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# Import your existing AI backend
from src.main import initialize_models, phase_1_and_2_vision, phase_3_ner_extraction

app = FastAPI(title="AI Rx Digitizer API")

# Allow the frontend to talk to this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models globally so they only boot once
print("Booting AI Models...")
craft, processor, reader_model, nlp, device = initialize_models()
print("Models Ready!")

@app.post("/api/extract")
async def extract_prescription(file: UploadFile = File(...)):
    """Receives an image, runs TrOCR + NLP, and returns pure JSON."""
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        # Run your AI Pipeline
        raw_lines = phase_1_and_2_vision(tmp_path, craft, processor, reader_model, device)
        extracted_data = phase_3_ner_extraction(raw_lines, nlp)

        # Clean up
        os.remove(tmp_path)

        return {"status": "success", "data": extracted_data}
    
    except Exception as e:
        return {"status": "error", "message": str(e)}
    
from fastapi.responses import HTMLResponse

# This tells Python to automatically serve your frontend!
@app.get("/")
async def serve_frontend():
    try:
        with open("front/index.html", "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read(), status_code=200)
    except FileNotFoundError:
        return HTMLResponse(content="<h1>Error: Could not find front/index.html</h1>", status_code=404)

if __name__ == "__main__":
    # Run the server on port 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)