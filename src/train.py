import mlflow
import mlflow.sklearn
import pandas as pd
import urllib.request
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Configure MLFlow to connect to a tracking server
mlflow_tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
mlflow.set_tracking_uri(mlflow_tracking_uri)
mlflow.set_experiment("Green Taxi Duration Prediction")

def prepare_data():
    # Use one month of data as instructed
    url = "https://d37ci6vzurychx.cloudfront.net/trip-data/green_tripdata_2023-01.parquet"
    filename = "green_tripdata_2023-01.parquet"
    
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, filename)
        
    print("Loading data...")
    df = pd.read_parquet(filename)
    
    # Calculate duration in minutes (target variable)
    df['duration'] = df['lpep_dropoff_datetime'] - df['lpep_pickup_datetime']
    df['duration'] = df['duration'].dt.total_seconds() / 60
    
    # Filter anomalous durations to train a cleaner model (1 minute to 1 hour)
    df = df[(df['duration'] >= 1) & (df['duration'] <= 60)]
    
    # Select features
    features = ['PULocationID', 'DOLocationID', 'trip_distance']
    target = 'duration'
    
    X = df[features]
    y = df[target]
    
    return X, y

def train_model():
    X, y = prepare_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    with mlflow.start_run():
        print("Training Random Forest Regressor...")
        # Using fewer estimators and depth so training is quick within Minikube/Docker
        model = RandomForestRegressor(n_estimators=10, max_depth=10, random_state=42)
        model.fit(X_train, y_train)

        print("Evaluating model...")
        predictions = model.predict(X_test)
        mse = mean_squared_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        print(f"MSE: {mse}")
        print(f"R2 : {r2}")

        # Logging to MLflow
        mlflow.log_param("n_estimators", 10)
        mlflow.log_param("max_depth", 10)
        mlflow.log_metric("mse", mse)
        mlflow.log_metric("r2", r2)
        
        # Log the model
        mlflow.sklearn.log_model(model, "model")
        print("Model and metrics logged to MLFlow.")

if __name__ == "__main__":
    train_model()
