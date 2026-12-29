# AIDER: Disaster Image Classification

An end-to-end computer vision project for classifying disaster-related images using deep learning and transfer learning.

## Project Overview

Natural disasters such as earthquakes, floods and fires can cause significant damage to communities and infrastructure. Rapid identification and classification of disaster-related imagery can support disaster monitoring and situational awareness.

This project develops an image classification model using the AIDER dataset to distinguish between four categories:

- **Earthquake**
- **Fire**
- **Flood**
- **Normal**

The project explores image preprocessing, data augmentation, transfer learning, model evaluation and deployment using a containerised prediction API.

## Objectives

- Develop a deep learning model for disaster image classification.
- Apply transfer learning using MobileNetV2.
- Evaluate model performance across four image categories.
- Investigate classification errors, particularly the detection of earthquake imagery.
- Develop a reproducible training pipeline.
- Deploy the trained model through a Docker-based API.

## Dataset

The project uses the AIDER disaster image dataset.

The dataset is organised into three subsets:

| Split | Purpose |
|---|---|
| Training | Model training |
| Validation | Hyperparameter tuning and model selection |
| Testing | Final model evaluation |

The four classification labels are Earthquake, Fire, Flood and Normal.

### Dataset preparation

Data preparation included:

- Inspection of class distributions.
- Identification and removal of exact duplicate images.
- Removal of duplicate copies across dataset splits.
- Verification of class labels.
- Resizing images to 224 × 224 pixels.

The cleaned dataset contains:

| Split | Images |
|---|---:|
| Training | 13,378 |
| Validation | 1,664 |
| Testing | 1,648 |
| **Total** | **16,690** |

## Methodology

### 1. Image preprocessing

Images are resized to 224 × 224 pixels and converted into tensors.

ImageNet normalisation is applied using:

- Mean: `[0.485, 0.456, 0.406]`
- Standard deviation: `[0.229, 0.224, 0.225]`

### 2. Data augmentation

Training augmentation is used to improve model generalisation. The final training configuration is documented in the training pipeline.

### 3. Model architecture

**MobileNetV2** is used as the primary classification architecture.

Transfer learning is applied using pretrained ImageNet weights. The original classification head is replaced with a four-class classifier.

Model configuration:

| Parameter | Value |
|---|---|
| Architecture | MobileNetV2 |
| Input size | 224 × 224 |
| Output classes | 4 |
| Dropout | 0.1 |
| Learning rate | 0.001 |
| Batch size | 32 |
| Training epochs | 10 |
| Optimiser | Adam |
| Loss function | CrossEntropyLoss |

### 4. Model evaluation

Performance is assessed using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

Particular attention is given to class-level performance and the misclassification of disaster imagery as Normal.

## Results

### MobileNetV2 test performance

The model achieved the following results on the cleaned test dataset:

| Metric | Result |
|---|---:|
| Test accuracy | 93.33% |
| Correct predictions | 1,538 |
| Incorrect predictions | 110 |
| Total test images | 1,648 |

### Class-level recall

| Class | Recall |
|---|---:|
| Earthquake | 90.8% |
| Fire | 93.8% |
| Flood | 93.3% |
| Normal | 94.1% |

Earthquake was the weakest-performing class, with 22 misclassified images out of 239.

### Error analysis

The confusion matrix and misclassified images were examined to understand model limitations.

One area of interest was the classification of disaster images as Normal. This highlights the challenge of distinguishing between visibly damaged infrastructure, less obvious structural damage and scenes with limited visual evidence of disaster impact.

## Technology Stack

- Python
- PyTorch
- Torchvision
- NumPy
- Scikit-learn
- Matplotlib
- Pillow
- FastAPI
- Docker
- GitHub Codespaces
- Cloud deployment

## Project Structure

```text
aider-disaster-classifier/
│
├── train.py
├── app.py
├── requirements.txt
├── Dockerfile
├── README.md
├── .gitignore
│
├── models/
│   └── mobilenetv2_best_model.pth
│
└── data/
    ├── train/
    ├── val/
    └── test/
```

The dataset and trained model weights should be stored outside the Git repository when appropriate, rather than committing large files directly.

## Deployment

The project is designed around a containerised inference service.

Planned deployment workflow:

1. Train the model using the AIDER dataset.
2. Save the best-performing model checkpoint.
3. Load the checkpoint in a FastAPI application.
4. Expose an image prediction endpoint.
5. Package the application using Docker.
6. Deploy the container to a cloud hosting platform.

## Limitations and Future Improvements

- Improve recall for the Earthquake category.
- Investigate false negatives and subtle structural damage.
- Explore additional architectures and hyperparameter configurations.
- Assess model generalisation on external disaster imagery.
- Introduce explainability methods such as Grad-CAM.
- Evaluate inference speed and deployment performance.

## Reproducibility

The training pipeline is provided in `train.py`. Configuration details, preprocessing and model checkpoint information are documented to support reproducibility.

## Disclaimer

This model is an experimental image classification system. It is not a substitute for professional disaster assessment, emergency response or verified damage evaluation.

---

**Project focus:** Computer Vision | Deep Learning | Transfer Learning | Disaster Risk Analytics | Model Deployment