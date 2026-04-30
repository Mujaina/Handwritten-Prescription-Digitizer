# 💊 Handwritten Prescription Digitizer

> **A Multi-Stage Deep Learning Pipeline with Human-in-the-Loop (HITL) Authority**

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co)

---

## 📖 Project Overview

Handwritten medical prescriptions are a leading cause of medication errors due to poor legibility and unconstrained cursive styles. **Handwritten Prescription Digitizer** implements a high-reliability digitization pipeline that bridges the gap between raw AI extraction and clinical safety.

By integrating **Computer Vision** (CRAFT + TrOCR) with **Medical NLP** (scispaCy) and a mandatory **Human-in-the-Loop (HITL)** verification layer, this system achieves a safely deployable **96.9% clinical accuracy rate**.

---

## 🏗️ Technical Architecture

The system utilizes a modular, decoupled architecture to process unstructured medical documents.

```
Raw Prescription Image
        │
        ▼
┌───────────────────┐
│  CRAFT Detection  │  ← Spatial localization via heatmaps
│  (IoU: 0.92)      │
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  TrOCR Transcribe │  ← Vision Transformer OCR
│  (CER: 8.9%)      │
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  scispaCy NER     │  ← Medical entity extraction
│  (Precision: 91.2%)│
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  HITL Dashboard   │  ← Mandatory human verification
│  (Final: 96.9%)   │
└───────────────────┘
```

### 1. Visual Extraction & Spatial Localization

**CRAFT** (Character Region Awareness for Text Detection) uses heatmap-based spatial localization to isolate unconstrained cursive loops.

- **Metric:** Achieved a **0.92 IoU score**, significantly outperforming traditional heuristic bounding algorithms.

### 2. Neural Transcription

**TrOCR** (Vision Transformer) transcribes isolated pixel matrices into text using a Transformer-based OCR model.

- **Metric:** Achieved a **Character Error Rate (CER) of 8.9%**, compared to >25% in standard OCR systems.

### 3. Semantic Filtering — Medical NER

**scispaCy** is a specialized NLP module that extracts drug names and dosages while rejecting clinical "noise" (stamps, addresses, etc.).

- **Metric:** Achieved **91.2% Precision**, ensuring pharmacological entities are rarely hallucinated.

### 4. Human-in-the-Loop (HITL) Verification

A stateful dashboard where all high-confidence extractions are held for final manual approval. This mandatory human checkpoint is the system's **Safety Firewall**, pushing end-to-end reliability to **96.9%**.

---

## 📊 Evaluation — Ablation Study

| Architectural Configuration              | Clinical Accuracy |
|------------------------------------------|:-----------------:|
| Baseline (Vision Transformer Only)       | 49.4%             |
| + CRAFT Spatial Localization             | 72.5%             |
| + NLP Filtering & HITL Verification      | **96.9%**         |

> Each stage contributes meaningfully to the final accuracy, validating the multi-stage design.

---

## 🛠️ Tech Stack

| Layer         | Technology                              |
|---------------|-----------------------------------------|
| Deep Learning | PyTorch, HuggingFace Transformers       |
| Vision        | CRAFT Text Detector, OpenCV             |
| NLP           | scispaCy (Medical NER)                  |
| Backend       | FastAPI / Python 3.10                   |
| Frontend      | Streamlit (HITL Dashboard)              |

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/amrin-km/Prescription-Digitizer.git
cd Prescription-Digitizer

# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Running the System

**1. Launch the API:**
```bash
python api.py
```

---

## 👤 Author
**Mujaina Begum A K**
Chennai, India

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://linkedin.com)
[![Portfolio](https://img.shields.io/badge/Portfolio-000000?style=flat-square&logo=vercel&logoColor=white)](https://portfolio.com)