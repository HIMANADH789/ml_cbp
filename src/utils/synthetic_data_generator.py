"""
synthetic_data_generator.py
Generates synthetic test data similar to the training data for evaluation purposes.
"""
import numpy as np

def generate_synthetic_data(num_samples=1000, num_features=10, anomaly_ratio=0.05, random_seed=42):
    np.random.seed(random_seed)
    # Generate normal data
    X_normal = np.random.normal(loc=0, scale=1, size=(int(num_samples * (1 - anomaly_ratio)), num_features))
    y_normal = np.zeros((X_normal.shape[0],))
    # Generate anomalies
    X_anomaly = np.random.normal(loc=5, scale=1.5, size=(int(num_samples * anomaly_ratio), num_features))
    y_anomaly = np.ones((X_anomaly.shape[0],))
    # Combine
    X = np.vstack([X_normal, X_anomaly])
    y = np.concatenate([y_normal, y_anomaly])
    # Shuffle
    idx = np.random.permutation(X.shape[0])
    return X[idx], y[idx]

if __name__ == "__main__":
    X, y = generate_synthetic_data()
    print("Synthetic data shape:", X.shape, y.shape)
