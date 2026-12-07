ECR_URL=849110176444.dkr.ecr.eu-north-1.amazonaws.com
REPO_URL=${ECR_URL}/churn-prediction-lamda
REMOTE_IMAGE_TAG="${REPO_URL}:v1"


LOCAL_IMAGE=churn-prediction-lambda

docker build -t ${LOCAL_IMAGE} .

aws ecr get-login-password --region eu-north-1 | docker login --username AWS --password-stdin 849110176444.dkr.ecr.eu-north-1.amazonaws.com



docker build -t ${LOCAL_IMAGE} .



docker build -t ${LOCAL_IMAGE} .
docker tag ${LOCAL_IMAGE} ${REMOTE_IMAGE_TAG}
docker push ${REMOTE_IMAGE_TAG}

echo "Done"