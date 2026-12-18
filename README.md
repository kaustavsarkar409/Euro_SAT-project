# Satellite-Based Environmental Monitoring

Automated deforestation and urbanization detection from **Sentinel-2** satellite imagery using a fine-tuned **ResNet18** deep learning model and macro-group change detection.

## Problem Statement
Rapid urbanization, deforestation, and climate change are continuously transforming natural ecosystems. Monitoring these land-cover changes manually across large satellite archives is slow and unscalable. This project automates top-down satellite image classification and flags significant environmental shifts.

## Proposed Solution
1. **Land-Use Classification:** A fine-tuned ResNet18 CNN classifies Sentinel-2 satellite image tiles into **10 land-cover classes**.
2. **Macro-Group Mapping:** Groups the 10 classes into 3 environmental categories:
   - **Natural:** `Forest`, `HerbaceousVegetation`, `River`, `SeaLake`
   - **Agriculture:** `AnnualCrop`, `PermanentCrop`, `Pasture`
   - **Urban:** `Residential`, `Industrial`, `Highway`
3. **Before-vs-After Change Detection:** Compares two satellite images of the same region across time (T1 vs. T2) and triggers automated risk alerts:
   - `Natural -> Urban` : **HIGH RISK** — Rapid Urbanization / Deforestation Detected
   - `Natural -> Agriculture` : **MODERATE RISK** — Land Clearing for Agriculture
   - `Agriculture -> Urban` : **MODERATE RISK** — Urban Expansion
   - Same group : **STABLE** — No Major Environmental Damage

## Dataset
- **Name:** [EuroSAT (RGB)](https://www.kaggle.com/datasets/apollo2506/eurosat-dataset) — sourced from Sentinel-2 satellite imagery
- **Size:** 27,000 labeled, geo-referenced patches (`64 x 64` px, 10 m/px spatial resolution)
- **Split:** 80% Training / 20% Validation
- **Preprocessing:** Resized to `224 x 224` with standard ImageNet normalization

## AI/ML Approach & Results
Trained on **Kaggle Notebooks (NVIDIA GPU T4 x 2)** using a **two-stage transfer learning** strategy:

| Stage | Description | Validation Accuracy |
| :--- | :--- | :---: |
| **Stage 1 (Baseline)** | Frozen ResNet18 backbone + custom 10-class linear head | **92.28%** |
| **Stage 2 (Final)** | Full fine-tuning (`AdamW`, `lr = 1e-4`, `weight_decay = 1e-2`, Cosine Annealing LR scheduler) | **[INSERT FINAL ACCURACY]%** |

## Tech Stack
- **Language:** Python
- **Deep Learning:** PyTorch, Torchvision (`ResNet18`)
- **Data Science & Visualization:** Scikit-learn, NumPy, Matplotlib, tqdm
- **Environment:** Kaggle Notebooks (GPU T4 x 2), GitHub

## Future Scope
- Integrate all **13 Sentinel-2 multispectral bands** (NDVI & NDBI indices) for improved vegetation and built-up area differentiation.
- Connect live satellite data feeds (e.g., **ISRO Bhoonidhi**).
- Deploy as a real-time interactive web monitoring dashboard.

## Links
- **Kaggle Notebook:** https://www.kaggle.com/code/keshavmsarkar/ml-model
- **GitHub Repository:** https://github.com/kaustavsarkar409/Euro_SAT-project

## Author
**Kaustav Sarkar** — B.Tech CSE (IoT), University of Engineering & Management, Kolkata
