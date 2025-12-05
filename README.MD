# Predictive Maintenance – Bearing Fault Classification (CWRU Dataset)

This project implements a complete machine learning pipeline for vibration-based fault diagnosis using the CWRU Bearing Dataset. The workflow includes signal loading, preprocessing, windowing, feature engineering, classical ML modeling (RF), evaluation, and interpretation.

## Project Overview
This project simulates a real predictive maintenance (PdM) pipeline:

1. Load raw vibration signals from CWRU `.mat` files  
2. Preprocess: DC removal + basic signal sanity checks  
3. Windowing: segment signals into uniform 2048-sample windows  
4. Feature Engineering (time + frequency domain)  
5. Model Training: Random Forest classifier  
6. Evaluation: confusion matrix + feature importance  
7. One-page PDF summary included

The result is a clean, fully explainable ML system suitable for baseline PdM applications.

## Folder Structure
bearing_pdm_project/
├── data/ # Raw CWRU .mat files
├── eda.ipynb # Time-domain & FFT exploration notebook
├── feature_extraction.py # Feature extraction
├── preprocess.py # Preprocessing, windowing 
├── train_rf.py # Random Forest training
├── features.npz # Cached features matrix (800x13)
└── README.md

##  Dataset Description
- Source: Case Western Reserve University Bearing Data Center  
- Sampling rate: 12,000 Hz  
- 4 classes:
  - Normal  
  - Inner race fault  
  - Ball fault  
  - Outer race fault  
- Loads: 0, 1, 2, 3 horsepower  
- 16 total recordings, windowed into 800 samples (2048 points each)  
- Balanced dataset: 200 samples per class

##  Preprocessing Pipeline
Each recording undergoes:
- Mean removal (DC offset)
- Sanity checks (mean, std, amplitude range)
- Windowing into fixed 2048-sample segments  
- Per-file window limit which ensures balanced dataset

Dataset after preprocessing:
X shape: (800, 2048)
y shape: (800,)

##  Feature Engineering

### Time-Domain Features
- mean  
- std  
- RMS  
- peak-to-peak  
- skewness  
- kurtosis  
- crest factor  

### Frequency-Domain Features
- total spectral power  
- spectral centroid  
- spectral entropy  
- band power ratios:
  - 0–1 kHz  
  - 1–3 kHz  
  - >3 kHz  

Final feature matrix:
X_feat shape: (800, 13)

##  Model Training — Random Forest
A Random Forest classifier is trained using stratified 80/20 splitting.

Model configuration:
n_estimators = 300
max_depth = None
min_samples_split = 2
min_samples_leaf = 1

Train/test split:
80% train / 20% test
Stratified by class

##  Results

### ✔ Accuracy
Accuracy: 100.00%

### ✔ Confusion Matrix
Perfect 4-class separation across:
- normal  
- inner race fault  
- ball fault  
- outer race fault  

### ✔ Feature Importance
Most discriminative features:
- kurtosis  
- RMS  
- peak-to-peak amplitude  
- high-frequency band energy  
- spectral centroid  

These align with real-world vibration physics: faults increase impulsiveness and high-frequency content.

##  Running the Project

###  Preprocess raw signals
python preprocess.py

###  Generate feature matrix
python features.py

###  Train the Random Forest model
python train_rf.py

###  Save the trained model
python save_model.py

###  Run inference
python inference.py


##  Next Steps (Optional Enhancements)
- Add other baselines
- Build API or real-time dashboard for deployment
- Add streaming inference pipeline

##  Tools & Libraries
- Python  
- NumPy, SciPy  
- scikit-learn  
- Matplotlib  
- ReportLab  
- Jupyter Notebook  

##  About This Project
This repository demonstrates a complete classical-ML predictive maintenance workflow with interpretable, physics-aware features. The project provides a baseline for industrial vibration monitoring and diagnostic systems.

## Limitations

This project is based on the CWRU bearing dataset, which is collected under controlled laboratory conditions with artificially machined faults and minimal background noise. As a result, models trained on this dataset will likely perform better than they would on real industrial vibration data, where operating conditions, noise levels, and fault characteristics are more variable.


