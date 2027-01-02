# AIDER: Disaster Image Classification

An end-to-end computer vision project for classifying disaster-related images using deep learning and transfer learning.

## Project Overview

This project explores the application of deep learning to aerial image classification for emergency response and disaster management, with a particular focus on images captured by Unmanned Aerial Vehicles (UAVs), commonly known as drones. UAVs equipped with camera sensors can capture aerial imagery in remote, inaccessible or restricted areas. These images can provide valuable situational awareness to emergency responders, supporting activities such as disaster assessment, damage identification and search-and-rescue operations. The project aims to develop an efficient aerial image classification model capable of identifying disaster-related scenes from UAV imagery. The objective is to explore the potential of lightweight deep learning architectures for deployment in resource-constrained environments, including drone-based applications.

The project is motivated by the research paper EmergencyNet: Efficient Aerial Image Classification for Drone-Based Emergency Monitoring Using Atrous Convolutional Feature Fusion.[[https://ieeexplore.ieee.org/abstract/document/9050881]]


This project develops an image classification model using the AIDER dataset to distinguish between four categories:

- **Earthquake**
- **Fire**
- **Flood**
- **Normal**

The project explores image preprocessing, data augmentation, transfer learning, model evaluation and deployment using a containerised prediction API.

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
|   └── mobilenetv2_baseline.pth
│   └── mobilenetv2_best_model.pth
|    └── mobilenetv2_best_model.onnx
│
```

The dataset and trained model weights should be stored outside the Git repository when appropriate, rather than committing large files directly.

## Objectives

- Develop a deep learning model for disaster image classification.
- Apply transfer learning using MobileNetV2.
- Evaluate model performance across four image categories.
- Investigate classification errors, particularly the detection of earthquake imagery.
- Develop a reproducible training pipeline.
- Deploy the trained model through a Docker-based API and Cloud deployment.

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
The AIDERv2 (Aerial Image Dataset for Emergency Response Applications) dataset is used, comprising four image classes: Earthquake, Fire, Flood and Normal. Images were collected from open-source databases and extracted from YouTube videos. The dataset is too large to upload to github, here is the raw data: https://zenodo.org/records/10891054 to download from.

Data preparation included:

- Inspection of class distributions.
- Identification and removal of exact duplicate images (I use two notebooks, one for de-duplication, and saved the cleaned dataset so I dont have to re-run it each time). See notebook folder (for aider-cleaning and main notebook is aider-notebook-cleaned).
- Original dataset:

| Class       | Train  | Validation | Test | Total  |
|:------------|-------:|-----------:|-----:|-------:|
| Earthquake  | 1,927  | 239        | 239  | 2,405  |
| Flood       | 4,063  | 505        | 502  | 5,070  |
| Fire        | 3,509  | 439        | 436  | 4,384  |
| Normal      | 3,900  | 487        | 477  | 4,864  |
| **Total**   | **13,399** | **1,670** | **1,654** | **16,723** |

- Removal of duplicate copies across dataset splits.
- Verification of class labels.

The cleaned dataset contains the following after de-duplication. 

| Class | Class Name  | Train Count | Train % | Val Count | Val % | Test Count | Test % | Total Count |
|------:|:------------|------------:|--------:|----------:|------:|-----------:|-------:|------------:|
| 0     | Earthquake  | 1,927       | 14.40%  | 239       | 14.36% | 239        | 14.50% | 2,405       |
| 1     | Fire        | 3,509       | 26.23%  | 439       | 26.38% | 436        | 26.46% | 4,384       |
| 2     | Flood       | 4,042       | 30.21%  | 499       | 29.99% | 496        | 30.10% | 5,037       |
| 3     | Normal      | 3,900       | 29.15%  | 487       | 29.27% | 477        | 28.94% | 4,864       |
|       | **Total**   | **13,378**  | **100%** | **1,664**  | **100%** | **1,648** | **100%** | **16,690** |


### Implications:
- The dataset exhibits a moderate degree of class imbalance, primarily due to the underrepresentation of the Earthquake class compared with the other three categories. Earthquake images account for approximately 14.4% of the training dataset, whereas Fire, Flood and Normal account for approximately 26.2%, 30.2% and 29.2%, respectively.
- Potential prediction bias: The model may become more biased towards the majority classes (particularly Flood and Normal), as these categories contribute more training examples.
- - Accuracy limitations: Overall accuracy may conceal weaker performance on the underrepresented Earthquake class. Therefore, relying on accuracy alone could overestimate the model's effectiveness.
- Evaluation considerations: Class-specific precision, recall and F1-scores, alongside a confusion matrix and macro-averaged metrics, are important for assessing whether the model performs consistently across all four categories.
- Given that earthquakes are time-critical for search and rescue missions, this should be communicated to end users to ensure that limitations are understood and that information is triangulated with other sources.
  
## Environment and Requirements

Model training and ONNX conversion were performed in Kaggle Notebooks, using a GPU-enabled environment.

Hardware

- GPU: NVIDIA Tesla T4 (Kaggle GPU accelerator).

- RAM: Approximately 31 GB.

- CUDA-enabled PyTorch environment.

A GPU is recommended for model training and fine-tuning to reduce training time. However, GPU acceleration is not essential for ONNX inference or API deployment, as CPU inference is also supported.

Software Requirements

- Python

- PyTorch and Torchvision

- ONNX and ONNX Runtime

- FastAPI and Uvicorn

- Docker

- Kubernetes (kind)

- AWS CLI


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

<img width="532" height="401" alt="Screenshot 2027-01-02 at 12 22 45 pm" src="https://github.com/user-attachments/assets/b5de6355-8878-4b87-b2e8-c6d66d2fa305" />

- Potential issue with earthquake damage/collapsed building also some images had fire which predicted fire when it was an earthquake, therefore there is a lower recall due to overlapping impacts of each disaster
- This is also due to the slightly lower representation of earthquake class in the dataset, this could be improved for future work.


### ONNX Model Conversion

The best-performing MobileNetV2 model was converted from PyTorch to **ONNX (Open Neural Network Exchange)** to enable framework-independent inference and facilitate deployment.

### Conversion Configuration

| Parameter | Value |
|---|---|
| Model | MobileNetV2 |
| Input shape | `(1, 3, 224, 224)` |
| Number of classes | 4 |
| ONNX opset | 18 |
| Output file | `mobilenetv2.onnx` |

### Validation

Following conversion, the ONNX model was:
- Validated using `onnx.checker`.
- Loaded and tested using ONNX Runtime.
- Compared against the original PyTorch model to verify prediction consistency.

The ONNX model achieved **93.33% test accuracy**, consistent with the original PyTorch model (1,538 correct predictions out of 1,648 test images).

### Outcome

The conversion produced a portable model that can be served using ONNX Runtime without requiring PyTorch, making it suitable for integration into the FastAPI application and subsequent Docker and cloud deployment.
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



## Deployment

The AIDER disaster classification model is deployed as a containerised FastAPI application. The deployment workflow used Docker for containerisation, Kubernetes for orchestration and Amazon Web Services(AWS) for container image storage.
1. Docker container and local API deployment
2. Kubernetes deployment using Kind cluster
3. AWS ECR integration to store and distribute docker image


### 1. Docker containerisation:
   `docker build -t aider-disaster-api:latest .`

Run this container:

   `docker run -d \
  --name aider-disaster-api \
  -p 8000:8000 \
  aider-disaster-api:latest`

  API is exposed in 8000, allowing HTTP requests to be processed by Fast API application

  verify running the containerL
  `docker ps`

  Verify the API health point and traine model has loaded succesfully 
  `curl http://localhost:8000/health`

  
Response:
`
  {
  "status": "healthy",
  "model_loaded": true
}`

### 2. Kubernetes Deployment
Kubernetes was used to orchestrate the containerised application. A local Kubernetes cluster was created using kind (Kubernetes in Docker).

Create the cluster:

`kind create cluster --name aider-cluster`

The Docker image was then loaded directly into the local Kubernetes cluster:

`kind load docker-image aider-disaster-api:latest \
  --name aider-cluster`

A Kubernetes Deployment manifest (deployment.yaml) was created to configure the application.

The deployment specified:

- Deployment name: aider-api

- Container image: aider-disaster-api:latest

- Replicas: 1

- Container port: 8000

- Readiness and liveness probes using the /health endpoint.

Apply the Kubernetes configuration:

`kubectl apply -f deployment.yaml`

Verify the deployment:

`kubectl get deployments
kubectl get pods
kubectl get services`

The application was successfully deployed with one running replica.

Access the API through port forwarding:

`kubectl port-forward service/aider-api 8000:8000`

The API was then accessible at:

`http://localhost:8000`

The health endpoint returned a successful response, confirming that the model was loaded within the Kubernetes-managed container.

### 3. AWS Deployment and Container Registry
The AWS ECR was used as the container image repository. Follow steps on how to configure AWS account and then set up aws on your terminal using `aws configure`. See details here: https://docs.aws.amazon.com/cli/v1/userguide/cli-authentication-user.html.


First create ECR repo:
`aws ecr create-repository \
  --repository-name aider-disaster-api \
  --region eu-west-2`

Second, authenticate Docker with AWS ECR:
`aws ecr get-login-password \
  --region {your-region} | docker login \
  --username AWS \
  --password-stdin \
  085462181590.dkr.ecr.{your-region}.amazonaws.com`

Third, tag the Docker image:
`docker tag aider-disaster-api:latest \
  085462181590.dkr.ecr.{your-region}.amazonaws.com/aider-disaster-api:latest`

Fourth, Push image to AWS ECR:

`docker push \
  085462181590.dkr.ecr.{your-region}.amazonaws.com/aider-disaster-api:latest`


<img width="1916" height="1025" alt="Screenshot 2026-12-31 at 12 27 57 pm" src="https://github.com/user-attachments/assets/24419a58-787d-4130-a220-c9ddeab0bccc" />


<img width="1830" height="901" alt="Screenshot 2026-12-31 at 12 23 13 pm" src="https://github.com/user-attachments/assets/3d7da7be-e6a0-4796-be26-d6e0b4dd364c" />

<img width="1640" height="1047" alt="Screenshot 2026-12-31 at 12 25 07 pm" src="https://github.com/user-attachments/assets/54c05c8a-21e9-4f91-be4d-0ad9745fe1cc" />

<img width="1745" height="1037" alt="Screenshot 2026-12-31 at 12 25 14 pm" src="https://github.com/user-attachments/assets/9949b37a-bdbe-46f2-a2ea-853cf8d9a860" />

Currently, the cloud deployment is not active but above are the screenshots of the exposed API deployment, tested on a random image of an earthquake and its output prediction. 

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

This model is an experimental image classification system. It is not a substitute for professional disaster assessment, emergency response or verified damage evaluation and human verification is still needed.

---

**Project focus:** Computer Vision | Deep Learning | Transfer Learning | Disaster Risk Analytics | Model Deployment
