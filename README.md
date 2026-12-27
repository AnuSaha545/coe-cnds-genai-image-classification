# AI-Generated Image Detection

This project explores the detection of authentic and AI-generated or AI-edited images using pretrained vision models and ensemble learning.

## Project Overview

Developed as part of the **CoE-CNDS GenAI Internship Qualification Challenge**.

The objective is to classify images as:
- `0` – Authentic
- `1` – AI-generated or AI-edited

Evaluation metric: ROC-AUC.

## Models Used

- **DINOv3** – Visual feature extraction using CLS embeddings.
- **SigLIP** – Image representation with test-time augmentation.
- **OpenFake** – Pretrained image detector used for inference.

## Methodology

1. Dataset exploration and preprocessing.
2. Image feature extraction using pretrained vision models.
3. Training SVM classifiers on extracted features.
4. Group-aware evaluation using Leave-One-Group-Out (LOGO) validation.
5. Experimentation with different feature extraction and ensemble approaches.
6. Combining model predictions using a weighted ensemble.

## Experiments

The notebooks document:
- Initial model experiments.
- Generalization and leakage-aware validation.
- DINOv3 feature extraction and classification.
- SigLIP test-time augmentation.
- OpenFake inference.
- Ensemble experiments and comparison of approaches.

## Repository Structure

```text
├── notebooks/
│   ├── GenAI_Competition_V2.ipynb
│   ├── GenAI_Competition_V3_Generalization_Analysis.ipynb
│   └── GenAI_Competition_V4_DINOv3_Experiment.ipynb
│
└── README.md
```

## Reproducibility

The notebooks contain the implementation, experiments, evaluation methodology, and final prediction-generation workflow.

Pretrained model checkpoints and the competition dataset must be obtained from their respective sources. They are not included in this repository.

## Technologies

- Python
- PyTorch
- timm
- Hugging Face Transformers
- Scikit-learn
- NumPy
- Pandas
- PIL
- Kaggle Notebooks
