# Brain Tumour Classification from Digital Histopathology using Explainable Deep Learning

**Master's Thesis (TFM) — María Pons Calderón**

Supervisors: Elíes Fuster i García, Víctor Montosa Micó

---

## Overview

This repository contains the complete code pipeline developed for the Master's Thesis *"Clasificación de diagnósticos tumorales cerebrales en histopatología digital mediante modelos de deep learning explicables"* (Classification of brain tumour diagnoses in digital histopathology using explainable deep learning models).

The project implements an end-to-end system for automatic brain tumour classification from H&E-stained Whole Slide Images (WSI) using **Attention-based Multiple Instance Learning (MIL)**. It compares two feature extractors (**ResNet18** pretrained on ImageNet vs. **RetCCL** pretrained on histopathology), evaluates models through cross-validation, provides visual explainability via attention maps, performs morphological clustering analysis on high-attention tiles, and explores hierarchical classification strategies aligned with clinical reasoning.

### Key contributions

- Classification of **17 tumour diagnoses** from 1,549 WSIs (EBRAINS Digital Brain Tumour Atlas)
- Comparison of domain-general (ResNet18) vs. domain-specific (RetCCL) feature extractors
- 5-fold stratified cross-validation with statistical comparison
- Attention-based explainability: heatmaps, overlays, and quantitative attention metrics
- Morphological clustering of high-attention tiles using K-Means, HDBSCAN, and Gaussian Mixture Models
- Two hierarchical classification approaches (detailed 6-level and simplified 3-level) with error propagation analysis

## Dataset

The dataset used is the **EBRAINS Digital Brain Tumour Atlas** (Roetzer-Pejrimovsky et al., 2022), which contains digitised H&E-stained histopathological slides of brain tumours in NDPI format. After applying inclusion/exclusion criteria, a subset of **1,549 WSIs across 17 diagnostic classes** was used.

> **Note:** The dataset is not included in this repository. Access must be requested through the [EBRAINS platform](https://www.ebrains.eu/).

### Tumour diagnoses included

The 17 classes span a wide range of brain tumour entities, including glioblastoma (IDH-wildtype), diffuse astrocytoma, oligodendroglioma, pilocytic astrocytoma, meningioma subtypes, schwannoma, and other CNS tumour types, selected based on a minimum representation threshold of 50 cases.

## Repository Structure

The code is organised in **10 sequentially numbered folders**, reflecting the experimental workflow:

```
SCRIPTS/
│
├── 1. Prepare data/
│   └── PREPARE_CSV_DIAGNOSIS.py          # Clean annotations, filter diagnoses, match with WSI files
│
├── 2. Extract tiles/
│   └── EXTRACT_TILES.py                  # Extract 256px tiles at 10x with Otsu QC and Reinhard normalisation
│
├── 3. Train MIL-RESNET 17 classes/
│   ├── TRAIN_MIL_RESNET.py               # Train Attention MIL with ResNet18 feature bags
│   ├── GENERATE_PREDICTIONS_RESNET.py    # Generate predictions on train/val/test splits
│   ├── GRAFICAS_MIL_RESNET.py            # Confusion matrices, ROC curves, per-class metrics
│   ├── VISUALIZE_ATTENTION_HEATMAPS_RESNET.py  # Attention heatmaps (jet colormap)
│   └── VISUALIZE_ATTENTION_OVERLAY2_RESNET.py  # Smooth attention overlays on WSI thumbnails
│
├── 4. Train MIL-RETCCL 17 classes/
│   ├── TRAIN_MIL_RETCCL.py               # Train Attention MIL with RetCCL feature bags
│   ├── GENERATE_PREDICTIONS_RETCCL.py    # Generate predictions for RetCCL model
│   └── GRAFICAS_MIL_RETCCL.py            # Performance visualisation for RetCCL model
│
├── 5. Train MIL-RESNET CV/
│   ├── TRAIN_MIL_RESNET_CV.py            # 5-fold cross-validation with ResNet18
│   ├── GENERATE_PREDICTIONS_RESNET_CV.py # Per-fold predictions
│   └── GRAFICAS_MIL_RESNET_CV.py         # CV metrics, boxplots, aggregated confusion matrices
│
├── 6. Train MIL RETCCL CV/
│   ├── TRAIN_MIL_RETCCL_CV.py            # 5-fold cross-validation with RetCCL
│   ├── GENERATE_PREDICTIONS_RETCCL_CV.py # Per-fold predictions
│   ├── GRAFICAS_MIL_RETCCL_CV.py         # CV metrics and comparative analysis
│   ├── MEGA_ANALYSIS_AHM_RETCCL_CV.py    # Quantitative attention metrics (entropy, Gini, focality)
│   ├── VISUALIZE_AHM_RETCCL_CV.py        # Attention heatmaps across folds
│   ├── VISUALIZE_AHM_OVERLAY_RETCCL_CV.py  # Smooth attention overlays (diverging colormap)
│   └── VISUALIZE_AHM_SHARP_RETCCL_CV.py    # Sharp attention overlays for comparison
│
├── 7. Clustering RETCCL CV/
│   ├── CLUSTERING_GMB_KMEANS.py          # K-Means clustering on GBM tile embeddings
│   ├── CLUSTERING_GMB_HDBSCAN.py         # HDBSCAN density-based clustering on GBM tiles
│   ├── CLUSTERING_3D.py                  # Multi-diagnosis HDBSCAN (GBM + Schwannoma + Meningioma)
│   ├── CLUSTERING_GMM_3D.py              # Gaussian Mixture Model on multi-diagnosis tiles
│   └── CLUSTERING_GMM_3D_VISUAL.py       # Tile grid visualisation per GMM component
│
├── 8. Top slides and tiles for clustering/
│   ├── EXTRACT_TOP_SLIDES.py             # Select high-confidence GBM slides
│   ├── EXTRACT_TOP_TILES.py              # Extract top-attention tiles + RetCCL embeddings
│   ├── EXTRACT_TOP_SLIDES_3D.py          # Select slides for 3-diagnosis clustering
│   └── EXTRACT_TOP_TILES_3D.py           # Extract tiles + embeddings for 3 diagnoses
│
├── 9. Clasificacion jerarquica/
│   ├── JERARQUICO_PREPARE_DATASET.py     # Build 6-level glioma hierarchy CSVs
│   ├── JERARQUICO_TRAIN.py               # Train per-level binary classifiers (5-fold CV)
│   ├── JERARQUICO_GENERA_PREDICCIONES.py # Generate per-level predictions
│   ├── JERARQUICO_EVALUACION.py          # End-to-end hierarchical accuracy evaluation
│   └── JERARQUICO_GRAFICAS.py            # Sankey diagrams, decision trees, confusion matrices
│
└── 10. Clasificación jerárquica simplificada/
    ├── JERARQUICO2_PREPARAR_DATASET.py   # Simplified 3-level hierarchy (merge rare classes)
    ├── JERARQUICO2_TRAIN.py              # Train simplified hierarchy classifiers
    ├── JERARQUICO2_GENERAR_PREDICCIONES.py # Generate predictions
    ├── JERARQUICO2_EVALUACION.py         # Evaluate with error propagation analysis
    └── JERARQUICO2_GRAFICAS.py           # Visualisations for simplified hierarchy
```

## Methodology

The experimental pipeline follows these stages:

### 1. Data Preparation
The raw EBRAINS annotation CSV is cleaned: rows with missing diagnoses are removed, diagnoses with fewer than 50 cases are excluded, and slide identifiers are matched against physically available NDPI files.

### 2. Tile Extraction
WSIs are divided into **256 x 256 px tiles at 10x magnification** using [Slideflow](https://github.com/jamesdolezal/slideflow). Quality control is applied via Otsu thresholding, and colour normalisation uses the Reinhard method.

### 3. Feature Extraction & MIL Training
Each tile is transformed into a feature vector using a pretrained extractor:
- **ResNet18** (ImageNet pretrained, 512-dim vectors)
- **RetCCL** (histopathology pretrained via contrastive clustering, 2048-dim vectors)

Feature bags are aggregated by the **Attention MIL** model, which learns tile-level attention weights and produces slide-level predictions across 17 diagnostic classes. Training uses weighted cross-entropy loss to handle class imbalance.

### 4. Evaluation
- **Single split** (70/15/15): initial comparison of extractors
- **5-fold stratified cross-validation**: robust comparison with statistical testing (paired t-test)
- Metrics: accuracy, macro F1-score, macro AUC, per-class precision/recall/F1/AUC, confusion matrices, ROC curves

### 5. Explainability
Attention weights are visualised as heatmaps overlaid on WSI thumbnails. Quantitative attention metrics (entropy, Gini coefficient, focality, sparsity) are computed to characterise model behaviour on correctly vs. incorrectly classified slides.

### 6. Morphological Clustering
High-attention tiles from RetCCL are analysed through unsupervised clustering:
- **Intra-class** (glioblastoma): K-Means and HDBSCAN to identify morphological subpatterns
- **Multi-diagnosis** (GBM + Schwannoma + Meningioma): HDBSCAN and Gaussian Mixture Models to assess embedding separability and diagnostic purity

Dimensionality reduction uses PCA + UMAP, and results are visualised via 2D projections, tile montages, and cluster purity matrices.

### 7. Hierarchical Classification
Two hierarchical strategies are evaluated for glioma subtyping:
- **Detailed hierarchy** (6 levels): BRAF-altered vs IDH-tested → molecular subtypes → specific diagnoses
- **Simplified hierarchy** (3 levels): merged rare classes (e.g., GBM + Gliosarcoma → "High-grade glioma")

Error propagation is analysed at each decision node to quantify cascading misclassification.

## Requirements

### Software
- Python 3.10
- [Slideflow](https://github.com/jamesdolezal/slideflow) v3.0.2
- PyTorch
- scikit-learn
- UMAP-learn
- HDBSCAN
- matplotlib, seaborn
- pandas, numpy
- OpenCV (cv2)
- Pillow (PIL)
- scipy
- plotly (for Sankey diagrams)

### Hardware (used in this work)
- 2x Intel Xeon Gold 5220R (48 cores, 96 threads)
- 502 GB RAM
- 8x NVIDIA Tesla V100-SXM2 (32 GB each)

## How to Use

The scripts are designed to be executed **sequentially** following the folder numbering. Each stage produces outputs consumed by subsequent stages.

1. Place WSI files (.ndpi) and the annotations CSV in the appropriate project directory
2. Configure paths at the top of each script to match your local setup
3. Run scripts in order: data preparation → tile extraction → training → prediction → visualisation

> **Important:** Paths in the scripts are configured for the original server environment. You will need to update directory paths before running.

## Citation

If you use this code in your research, please cite:

```
Pons Calderón, M. (2025). Clasificación de diagnósticos tumorales cerebrales en histopatología 
digital mediante modelos de deep learning explicables. Trabajo Fin de Máster, 
Universitat Politècnica de València.
```

## License

This project is released for academic and research purposes. The dataset (EBRAINS Digital Brain Tumour Atlas) is subject to its own access and usage conditions.

## Acknowledgements

- EBRAINS / Digital Brain Tumour Atlas (Roetzer-Pejrimovsky et al., 2022)
- [Slideflow](https://github.com/jamesdolezal/slideflow) (Dolezal et al., 2024)
- [RetCCL](https://github.com/Xiyue-Wang/RetCCL) (Wang et al., 2023)
