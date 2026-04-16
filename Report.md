# MLOps Practice 6, week 9: Kubernetes Orchestration & Model Serving

**Course:** MLOps Fundamentals  
**Module:** Practice Session 6 (Orchestration)

## 1. Objective
The goal of this practice session was to deploy an end-to-end Machine Learning lifecycle onto a Kubernetes cluster. This encompasses training a regression model on a month's worth of data, logging the experiment to MLflow, establishing an API to serve the model's predictions, and configuring Ingress routing. 

## 2. Architecture & Implementation
To satisfy all assignment requirements, the following architecture was implemented:

1. **Dataset Selection & Preparation**: We utilized the New York City *Green Taxi Trip Data* (January 2023). The target variable was the trip `duration` in minutes, derived from pickup and drop-off datetimes. The features chosen were `trip_distance`, `PULocationID`, and `DOLocationID`.
2. **Kubernetes Cluster Setup**: The entire ecosystem was deployed locally via Docker Desktop Kubernetes using individual YAML manifests.
3. **MLflow Tracking**: An MLflow Tracking Server was deployed (`mlflow-deploy`) as an isolated Kubernetes Service to centrally track model metrics, parameters, and metadata. 
4. **Model Training Job**: A distinct Kubernetes Job (`ml-training-job`) was containerized and executed. It retrieved the Parquet dataset, ran a `RandomForestRegressor`, evaluated the Mean Squared Error (MSE) and R2 score, and securely logged the model to the MLflow backend. 
5. **Prediction Application (FastAPI)**: A FastAPI application (`ml-serving-deploy`) was built to intercept `POST /predict` HTTP requests. Upon deployment startup, the app connects to the MLflow Tracking Server and statically caches the logged Random Forest production model for fast inference. 
6. **Ingress Configuration**: An NGINX Ingress controller mapping (`ingress.yaml`) was established to securely link the FastAPI service output to a custom local domain mapping (`ml-serving.local`).

## 3. Results & Visual Proofs

* **image A: Cluster Health:** Shows `kubectl get pods` demonstrating that the Serving API, Training Job, and MLflow pods correctly deployed and ran.
![Running Pods](running_pods.png)

* **image B: Training Phase:** Shows `kubectl logs job/ml-training-job`, demonstrating that the Training job evaluated the model on the Green Taxi dataset and logged MSE and R2 to MLflow. 
![Training Logs](log_training_jobs.png)

* **image C: MLflow Dashboard**: Shows the MLflow UI (`http://localhost:5000`) successfully registering the run and the hyper-parameters.
![MLflow Dashboard](mlflow_screenshot.png)


### Codebase Structure
The submitted ZIP file contains the Kubernetes deployment configurations (`k8s/`), Dockerfiles for containerization, and the backend Python logic (`src/app.py`, `src/train.py`, `src/requirements.txt`).
