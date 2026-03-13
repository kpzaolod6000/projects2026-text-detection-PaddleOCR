# Text Detection FUA — PaddleOCR

OCR pipeline for **FUA** (Formato Único de Atención) forms from Peru's **Seguro Integral de Salud (SIS)** health system. Uses [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) running inside Docker with full GPU acceleration to detect and extract text from scanned medical forms.

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Input / Output Comparison](#input--output-comparison)
- [JSON Output Format](#json-output-format)
- [Configuration](#configuration)
- [Tech Stack](#tech-stack)

---

## Overview

The FUA form is the official medical attention record used across Peruvian public health facilities. This project provides a containerized OCR pipeline that:

1. Takes a scanned FUA image (`.jpg` / `.png`) as input
2. Runs PaddleOCR to detect all text regions (bounding polygons)
3. Saves an **annotated image** with detection boxes drawn over the original
4. Saves a **JSON file** with all polygon coordinates, recognized text strings, and confidence scores

---

## Project Structure

```
text-detection-fua-paddleocr/
├── data/
│   ├── input/                        # Drop source images here
│   │   ├── FUA-YELLOW.jpg            # FUA form — horizontal scan
│   │   ├── FUA-YELLOW-VERTICAL.jpg   # FUA form — vertical / portrait scan
│   │   └── text_normal.png           # Generic text sample
│   └── output/                       # Results written here (auto-created)
│       ├── FUA-YELLOW_ocr_res_img.jpg
│       ├── FUA-YELLOW_res.json
│       ├── FUA-YELLOW-VERTICAL_ocr_res_img.jpg
│       └── FUA-YELLOW-VERTICAL_res.json
├── main.py                           # Entry-point script
├── Dockerfile                        # GPU-enabled PaddleOCR image
├── docker-compose.yml                # Service definition with volume mounts
└── LAUNCH_CHECKLIST.md               # Step-by-step environment checklist
```

---

## Prerequisites

| Requirement | Check |
|---|---|
| Docker | `docker --version` |
| Docker Compose | `docker compose version` |
| NVIDIA Container Toolkit | `nvidia-ctk --version` |
| GPU visible to Docker | `docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 nvidia-smi` |
| Disk space | ~6 GB (CUDA base image) |

> Tested with an **NVIDIA RTX 4050 Laptop GPU** — CUDA 12.6, compute capability 8.9.

---

## Quick Start

```bash
# 1. Build the Docker image
docker compose build

# 2. Start the container (detached)
docker compose up -d

# 3. Verify it is running
docker compose ps

# 4. Open a shell inside the container
docker compose exec paddleocr bash

# 5. Run OCR
python main.py

# 6. Stop the container
docker compose down
```

Results appear in `./data/output/` on the **host** (volume-mounted).

---

## Usage

Edit `main.py` to point at any image inside `./data/input/`:

```python
from paddleocr import PaddleOCR

ocr = PaddleOCR(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)

result = ocr.predict(input="./data/input/FUA-YELLOW-VERTICAL.jpg")

for res in result:
    res.print()                       # Print detections to stdout
    res.save_to_img("./data/output")  # Save annotated image
    res.save_to_json("./data/output") # Save JSON with polygons + text
```

> **Tip:** For best accuracy, use the **vertically-oriented** (portrait) scan. The horizontal version may produce garbled text because PaddleOCR's default models expect upright text.

---

## Input / Output Comparison

### FUA-YELLOW-VERTICAL — Portrait scan (recommended)

| Input | Output |
|:---:|:---:|
| ![FUA-YELLOW-VERTICAL input](data/input/FUA-YELLOW-VERTICAL.jpg) | ![FUA-YELLOW-VERTICAL output](data/output/FUA-YELLOW-VERTICAL_ocr_res_img.jpg) |

The portrait-oriented scan produces accurate, readable extractions. Sample of recognized text:

```
FORMATO UNICO
DE
ATENCION-FUA
Ministerio de Salud
PERU
Seguro Integral de Salud
NUMERO DE FORMATO: 00002421
HOSPITAL DE QUILLABAMBA
APELLIDO PATERNO: CAVIEDES
APELLIDO MATERNO: MESAHUANCA
PRIMER NOMBRE: HERNAN
...
```

---

### FUA-YELLOW — Landscape / rotated scan

| Input | Output |
|:---:|:---:|
| ![FUA-YELLOW input](data/input/FUA-YELLOW.jpg) | ![FUA-YELLOW output](data/output/FUA-YELLOW_ocr_res_img.jpg) |

The landscape orientation shows the model still detecting text regions correctly (bounding boxes drawn), but the recognized strings are largely garbled because the text is rotated 90° relative to what the recognition model expects.
**Recommendation:** rotate the image to portrait before processing, or enable `use_doc_orientation_classify=True`.

---

## JSON Output Format

Each run produces a `.json` file alongside the annotated image:

```json
{
  "input_path": "./data/input/FUA-YELLOW-VERTICAL.jpg",
  "page_index": null,
  "model_settings": {
    "use_doc_preprocessor": false,
    "use_textline_orientation": false
  },
  "dt_polys": [
    [[x1,y1],[x2,y2],[x3,y3],[x4,y4]],
    ...
  ],
  "rec_texts": [
    "FORMATO UNICO",
    "DE",
    "ATENCION-FUA",
    ...
  ],
  "rec_scores": [0.998, 0.995, ...]
}
```

| Field | Description |
|---|---|
| `dt_polys` | Quadrilateral bounding polygons — 4 `[x, y]` corners per detection |
| `rec_texts` | Recognized text string for each polygon |
| `rec_scores` | Confidence score `[0–1]` for each recognized text |

---

## Configuration

| Parameter | Default | Description |
|---|---|---|
| `use_doc_orientation_classify` | `False` | Auto-detect page rotation |
| `use_doc_unwarping` | `False` | Correct perspective distortion |
| `use_textline_orientation` | `False` | Per-line orientation correction |

Enable all three for noisy, skewed, or rotated real-world scans:

```python
ocr = PaddleOCR(
    use_doc_orientation_classify=True,
    use_doc_unwarping=True,
    use_textline_orientation=True,
)
```

---

## Tech Stack

| Component | Version / Details |
|---|---|
| **PaddleOCR** | Latest (PyPI) |
| **PaddlePaddle** | 3.3.0 GPU |
| **Base image** | `paddlepaddle/paddle:3.3.0-gpu-cuda12.6-cudnn9.5` |
| **CUDA** | 12.6 |
| **cuDNN** | 9.5 |
| **Python packages** | `paddleocr`, `paddlenlp`, `opencv-python-headless`, `Pillow` |
| **GPU tested** | NVIDIA RTX 4050 Laptop (compute 8.9) |
| **OS** | Ubuntu (Docker), WSL2 host |
