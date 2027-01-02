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



<img width="1830" height="901" alt="Screenshot 2026-12-31 at 12 23 13 pm" src="https://github.com/user-attachments/assets/3d7da7be-e6a0-4796-be26-d6e0b4dd364c" />

<img width="1640" height="1047" alt="Screenshot 2026-12-31 at 12 25 07 pm" src="https://github.com/user-attachments/assets/54c05c8a-21e9-4f91-be4d-0ad9745fe1cc" />

<img width="1745" height="1037" alt="Screenshot 2026-12-31 at 12 25 14 pm" src="https://github.com/user-attachments/assets/9949b37a-bdbe-46f2-a2ea-853cf8d9a860" />

Currently the cloud deployment is not active but above are the screenshots of the exposed API deployment, tested on a random image of an earthquake and its output prediction. 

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
