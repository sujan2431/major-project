# AI-Based Pneumonia Detection from Chest X-Ray with Confidence Percentage Using Deep Learning

## Introduction
Pneumonia is an inflammatory lung infection primarily affecting the microscopic air sacs (alveoli). Early diagnosis is crucial to prevent severe complications. Radiologists diagnose pneumonia by analyzing chest X-ray (CXR) images. However, manual interpretation requires time and expertise, which can be scarce in underprivileged areas.

This Artificial Intelligence (AI) system automates chest X-ray screening by classifying images into **three categories**:
1. **Normal**
2. **Bacterial Pneumonia**
3. **Viral Pneumonia**

The system provides a **confidence percentage** and generates a downloadable **PDF Patient Report** with tailored clinical impressions and medical disclaimers.

Example output:
- **Bacterial Pneumonia Detected – 94.32% Confidence**
- **Viral Pneumonia Detected – 89.47% Confidence**
- **Normal – 97.18% Confidence**

---

## Dataset & Data Preprocessing

The model uses the **Kermany Chest X-Ray Dataset** (5,863 images). While top-level folders split images into `NORMAL` and `PNEUMONIA`, the pneumonia images embed the cause (`bacteria` vs `virus`) in their filenames (e.g. `person1_bacteria_1.jpeg`, `person1_virus_6.jpeg`).

### Preprocessing Script (`prepare_kermany_dataset.py`)
To prepare the 3-class directory structure, run the automated preprocessing script:

```python
# prepare_kermany_dataset.py snippet
import os, shutil
from pathlib import Path

def organize_3_classes(split_path):
    pneu_dir = split_path / "PNEUMONIA"
    bac_dir = pneu_dir / "BACTERIA"
    vir_dir = pneu_dir / "VIRUS"
    bac_dir.mkdir(exist_ok=True)
    vir_dir.mkdir(exist_ok=True)

    for img in pneu_dir.glob("*.*"):
        if img.is_file():
            if "bacteria" in img.name.lower():
                shutil.move(str(img), str(bac_dir / img.name))
            elif "virus" in img.name.lower():
                shutil.move(str(img), str(vir_dir / img.name))
```

To execute dataset extraction and 3-class sorting:
```bash
python prepare_kermany_dataset.py
```

Resulting directory structure:
```text
dataset/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
│       ├── BACTERIA/
│       └── VIRUS/
├── test/
└── val/
```

---

## System Architecture
```text
Input Chest X-ray Image + Patient Info Form
                ↓
Image Preprocessing (224x224, Normalization)
                ↓
CNN Deep Learning Model (MobileNetV2 / Multi-Class Engine)
                ↓
Classification (Normal / Bacterial Pneumonia / Viral Pneumonia)
                ↓
Output Result + Confidence Percentage + Downloadable PDF Patient Report
```

---

## Technologies Used
- **Programming Language**: Python 3.10+
- **Deep Learning**: TensorFlow / Keras (CNN)
- **Web Backend**: Flask 3.x
- **PDF Report Engine**: ReportLab
- **Image Processing**: OpenCV, Pillow, NumPy
- **Frontend**: HTML5, Vanilla CSS (Dark Glassmorphism design), JavaScript

---

## Installation & Usage

1. **Clone repository**:
   ```bash
   git clone https://github.com/sujan2431/pneumonia-detection-using-ai.git
   cd pneumonia-detection-using-ai
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare Dataset**:
   ```bash
   python prepare_kermany_dataset.py
   ```

4. **Train Model** (Optional):
   ```bash
   python train_multiclass_model.py
   ```

5. **Run Web Application**:
   ```bash
   python app.py
   ```
   Open **http://127.0.0.1:5000** in your browser.

---

## Patient PDF Report Feature
The web app includes an integrated **Patient Form** collecting:
- Patient Name, Patient ID, Age, Gender, Date
- Generates a clinical **PDF Report** featuring:
  - Patient & AI Analysis tables
  - Embedded submitted X-ray image
  - Class-tailored Impression & Recommendation
  - Mandatory Medical Disclaimer box

---

## Medical Disclaimer
> **Notice:** This AI-generated report and prediction system is intended strictly for research and educational decision support. It does **NOT** constitute a medical diagnosis. All outputs must be reviewed by a qualified doctor or radiologist.