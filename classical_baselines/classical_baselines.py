import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score
from sklearn.cluster import KMeans
import argparse
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from Data.processData import run_pipeline

def get_confusion_stats(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        # Handle cases where only one class is present
        tn = cm[0, 0] if cm.shape[0] > 0 else 0
        fp = cm[0, 1] if cm.shape[1] > 1 else 0
        fn = cm[1, 0] if cm.shape[0] > 1 else 0
        tp = cm[1, 1] if cm.shape[1] > 1 else 0
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    return tn, fp, fn, tp, bal_acc

def create_isolation_forest(test, train):
    X_test = test[:, :-2]  # shape (n_samples, 20)
    y_true = test[:, -1].astype(int)  # shape (n_samples,)
    X_train = train[:, :-1].astype(np.float64)  # shape (n_train, 20)

    start_time = time.time()
    iso = IsolationForest(n_estimators=100, contamination='auto', random_state=42)
    iso.fit(X_train)
    y_pred = iso.predict(X_test)
    execution_time = time.time() - start_time

    results = []
    y_pred = (y_pred == -1).astype(int)  # 1 = anomaly, 0 = normal
    report = {}
    report = classification_report(y_true, y_pred, labels=[0, 1], target_names=["Normal", "Anomaly"], output_dict=True)
    tn, fp, fn, tp, bal_acc = get_confusion_stats(y_true, y_pred)
    report.update({
        "baseline": "isolation_forest",
        "machine_id": "all_machines",
        "TN": tn, "FP": fp, "FN": fn, "TP": tp, "balanced_accuracy": bal_acc,
        "execution_time_seconds": execution_time
    })
    results.append(report)

    for machine_id in np.unique(test[:, -2].astype(int)):
        indices = np.where(test[:, -2].astype(int) == machine_id)[0]
        if len(indices) > 0:
            report_machine = {}
            y_true_machine = y_true[indices]
            X_test_machine = X_test[indices]
            y_pred_machine = iso.predict(X_test_machine)
            y_pred_machine = (y_pred_machine == -1).astype(int)
            report_machine = classification_report(y_true_machine, y_pred_machine, labels=[0, 1], target_names=["Normal", "Anomaly"], output_dict=True)
            tn, fp, fn, tp, bal_acc = get_confusion_stats(y_true_machine, y_pred_machine)
            report_machine.update({
                "baseline": "isolation_forest",
                "machine_id": f"machine-{machine_id}",
                "TN": tn, "FP": fp, "FN": fn, "TP": tp, "balanced_accuracy": bal_acc,
                "execution_time_seconds": execution_time
            })
            results.append(report_machine)

    print("Isolation Forest Results:")
    print("Number of anomalies detected:", np.sum(y_pred))
    print("Number of normal points detected:", len(y_pred) - np.sum(y_pred))
    print("Classification Report:\n")
    print(report)

    return results
    

def create_clusters(test, train):
    y_true = test[:, -1].astype(int)
    test_without_Y = test[:, :-1]

    start_time = time.time()
    k = 2
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(train)
    y_pred = kmeans.predict(test_without_Y)
    execution_time = time.time() - start_time

    results = []
    tn, fp, fn, tp, bal_acc = get_confusion_stats(y_true, y_pred)
    report = classification_report(y_true, y_pred, labels=[0, 1],target_names=["Normal", "Anomaly"], output_dict=True)
    report.update({
        "baseline": "kmeans",
        "machine_id": "all_machines",
        "TN": tn, "FP": fp, "FN": fn, "TP": tp, "balanced_accuracy": bal_acc,
        "execution_time_seconds": execution_time
    })
    results.append(report)

    for machine_id in np.unique(test[:, -2].astype(int)):
        indices = np.where(test[:, -2].astype(int) == machine_id)[0]
        if len(indices) > 0:
            y_true_machine = y_true[indices]
            X_test_machine = test_without_Y[indices]
            y_pred_machine = kmeans.predict(X_test_machine)
            tn, fp, fn, tp, bal_acc = get_confusion_stats(y_true_machine, y_pred_machine)
            report_machine = classification_report(y_true_machine, y_pred_machine, labels=[0, 1],target_names=["Normal", "Anomaly"], output_dict=True)
            report_machine.update({
                "baseline": "kmeans",
                "machine_id": f"machine-{machine_id}",
                "TN": tn, "FP": fp, "FN": fn, "TP": tp, "balanced_accuracy": bal_acc,
                "execution_time_seconds": execution_time
            })
            results.append(report_machine)

    print("KMeans Clustering Results:")
    print("Classification Report:\n")
    print(report)
    return results

def create_distance_based_clusters(test, train):
    # Extract labels and machine IDs from test data
    y_true = test[:, -1].astype(int)           # Last column is y_true
    machine_ids = test[:, -2].astype(int)      # Second-to-last column is machine_id
    test_without_Y = test[:, :-2]              # Remove both y_true and machine_id for features
    
    # Prepare training data - remove last column (labels)
    # Assuming training data has features followed by label, but no machine ID
    train_without_Y = train[:, :-1]

    start_time = time.time()
    k = 2
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(train_without_Y)
    
    # Calculate distances and threshold for anomaly detection
    distances = kmeans.transform(test_without_Y).min(axis=1)
    threshold = np.percentile(distances, 95)
    anomaly_pred = (distances > threshold).astype(int)
    execution_time = time.time() - start_time

    results = []

    tn, fp, fn, tp, bal_acc = get_confusion_stats(y_true, anomaly_pred)
    report = classification_report(y_true, anomaly_pred, labels=[0, 1],target_names=["Normal", "Anomaly"], output_dict=True)
    report.update({
        "baseline": "distance_kmeans",
        "machine_id": "all_machines",
        "TN": tn, "FP": fp, "FN": fn, "TP": tp, "balanced_accuracy": bal_acc,
        "execution_time_seconds": execution_time
    })
    results.append(report)

    for machine_id in np.unique(machine_ids):
        indices = np.where(machine_ids == machine_id)[0]
        if len(indices) > 0:
            y_true_machine = y_true[indices]
            distances_machine = distances[indices]
            anomaly_pred_machine = (distances_machine > threshold).astype(int)
            tn, fp, fn, tp, bal_acc = get_confusion_stats(y_true_machine, anomaly_pred_machine)
            report_machine = classification_report(y_true_machine, anomaly_pred_machine, labels=[0, 1], target_names=["Normal", "Anomaly"], output_dict=True)
            report_machine.update({
                "baseline": "distance_kmeans",
                "machine_id": f"machine-{machine_id}",
                "TN": tn, "FP": fp, "FN": fn, "TP": tp, "balanced_accuracy": bal_acc,
                "execution_time_seconds": execution_time
            })
            results.append(report_machine)

    print("Distance based KMeans Clustering Results:")
    print("Classification Report:\n")
    print(report)
    return results


def create_random_classifier(test):
    y_true = test[:, -1].astype(int)

    start_time = time.time()
    y_pred = np.random.choice([0, 1], size=len(y_true))
    execution_time = time.time() - start_time

    results = []
    tn, fp, fn, tp, bal_acc = get_confusion_stats(y_true, y_pred)
    report = classification_report(y_true, y_pred, labels=[0, 1], target_names=["Normal", "Anomaly"], output_dict=True)
    report.update({
        "baseline": "random",
        "machine_id": "all_machines",
        "TN": tn, "FP": fp, "FN": fn, "TP": tp, "balanced_accuracy": bal_acc,
        "execution_time_seconds": execution_time
    })
    results.append(report)

    machine_ids = test[:, -2].astype(int)
    for machine_id in np.unique(machine_ids):
        indices = np.where(machine_ids == machine_id)[0]
        if len(indices) > 0:
            y_true_machine = y_true[indices]
            y_pred_machine = y_pred[indices]
            tn, fp, fn, tp, bal_acc = get_confusion_stats(y_true_machine, y_pred_machine)
            report_machine = classification_report(y_true_machine, y_pred_machine, labels=[0, 1], target_names=["Normal", "Anomaly"], output_dict=True)
            report_machine.update({
                "baseline": "random",
                "machine_id": f"machine-{machine_id}",
                "TN": tn, "FP": fp, "FN": fn, "TP": tp, "balanced_accuracy": bal_acc,
                "execution_time_seconds": execution_time
            })
            results.append(report_machine)

    print("Random Classifier Results:")
    print("Classification Report:\n")
    print(report)
    return results

def create_always_normal_classifier(test):
    y_true = test[:, -1].astype(int)
    
    start_time = time.time()
    y_pred = np.zeros_like(y_true)
    execution_time = time.time() - start_time

    results = []

    tn, fp, fn, tp, bal_acc = get_confusion_stats(y_true, y_pred)
    report = classification_report(y_true, y_pred, labels=[0, 1], target_names=["Normal", "Anomaly"], output_dict=True, zero_division=0)
    report.update({
        "baseline": "always_normal",
        "machine_id": "all_machines",
        "TN": tn, "FP": fp, "FN": fn, "TP": tp, "balanced_accuracy": bal_acc,
        "execution_time_seconds": execution_time
    })
    results.append(report)

    machine_ids = test[:, -2].astype(int)
    for machine_id in np.unique(machine_ids):
        indices = np.where(machine_ids == machine_id)[0]
        if len(indices) > 0:
            y_true_machine = y_true[indices]
            y_pred_machine = y_pred[indices]
            tn, fp, fn, tp, bal_acc = get_confusion_stats(y_true_machine, y_pred_machine)
            report_machine = classification_report(y_true_machine, y_pred_machine, labels=[0, 1], target_names=["Normal", "Anomaly"], output_dict=True, zero_division=0)
            report_machine.update({
                "baseline": "always_normal",
                "machine_id": f"machine-{machine_id}",
                "TN": tn, "FP": fp, "FN": fn, "TP": tp, "balanced_accuracy": bal_acc,
                "execution_time_seconds": execution_time
            })
            results.append(report_machine)

    print("Always Normal Classifier Results:")
    print("Classification Report:\n")
    print(report)
    return results

def create_always_anomaly_classifier(test):
    y_true = test[:, -1].astype(int)
    
    start_time = time.time()
    y_pred = np.ones_like(y_true)
    execution_time = time.time() - start_time

    results = []
    tn, fp, fn, tp, bal_acc = get_confusion_stats(y_true, y_pred)
    report = classification_report(y_true, y_pred, labels=[0, 1], target_names=["Normal", "Anomaly"], output_dict=True, zero_division=0)
    report.update({
        "baseline": "always_anomaly",
        "machine_id": "all_machines",
        "TN": tn, "FP": fp, "FN": fn, "TP": tp, "balanced_accuracy": bal_acc,
        "execution_time_seconds": execution_time
    })
    results.append(report)

    machine_ids = test[:, -2].astype(int)
    for machine_id in np.unique(machine_ids):
        indices = np.where(machine_ids == machine_id)[0]
        if len(indices) > 0:
            y_true_machine = y_true[indices]
            y_pred_machine = y_pred[indices]
            tn, fp, fn, tp, bal_acc = get_confusion_stats(y_true_machine, y_pred_machine)
            report_machine = classification_report(y_true_machine, y_pred_machine, labels=[0, 1], target_names=["Normal", "Anomaly"], output_dict=True, zero_division=0)
            report_machine.update({
                "baseline": "always_anomaly",
                "machine_id": f"machine-{machine_id}",
                "TN": tn, "FP": fp, "FN": fn, "TP": tp, "balanced_accuracy": bal_acc,
                "execution_time_seconds": execution_time
            })
            results.append(report_machine)

    print("Always Anomaly Classifier Results:")
    print("Classification Report:\n")
    print(report)
    return results

def flatten_result(result_dict):
    flat = {}
    flat['baseline'] = result_dict.get('baseline', 'unknown')
    flat['machine_id'] = result_dict.get('machine_id', 'unknown')
    flat['accuracy'] = result_dict.get('accuracy', None)
    flat['TN'] = result_dict.get('TN', None)
    flat['FP'] = result_dict.get('FP', None)
    flat['FN'] = result_dict.get('FN', None)
    flat['TP'] = result_dict.get('TP', None)
    flat['balanced_accuracy'] = result_dict.get('balanced_accuracy', None)
    flat['execution_time_seconds'] = result_dict.get('execution_time_seconds', None)
    for key in ['Normal', 'Anomaly', 'macro avg', 'weighted avg']:
        for metric, value in result_dict.get(key, {}).items():
            flat[f'{key}_{metric}'] = value
    return flat

def save_results(results, file_name):
    flattened_results = [flatten_result(result) for result in results]

    # Convert to DataFrame
    df = pd.DataFrame(flattened_results)

    # Ensure the directory exists
    os.makedirs("./Classical_Baselines/results", exist_ok=True)
    # Save to CSV
    df.to_csv("./Classical_Baselines/results/" + file_name, index=False)

if __name__ == "__main__":
    baselines = ['classic', 'naive', 'all']

    # parser = argparse.ArgumentParser(description="Process data with sliding windows.")
    # parser.add_argument("--file_name", type=str, required=True, help="File name to process")
    # parser.add_argument("--baseline", type=str, choices=baselines, required=True, help="Baseline method to use")
    # #naive or classic
    # args = parser.parse_args()

    parser = argparse.ArgumentParser(description="Process data with sliding windows and compute pipelines")
    parser.add_argument("--window_size", type=int, default=100, help="Size of the sliding window")
    parser.add_argument("--stride", type=int, default=50, help="Stride of the sliding window")
    parser.add_argument("--num_features", type=int, default=20, help="Number of features to use")
    parser.add_argument("--type", type=int, default=1, help="Type of feature transformation")
    parser.add_argument("--cluster", type=int, default=1, help="Cluster number (1, 2, or 3)")
    parser.add_argument("--num_machines", type=int, default=8, help="Number of machines in the cluster (1-8 for cluster 1, 1-9 for cluster 2, 1-11 for cluster 3)")
    parser.add_argument("--baseline", type=str, choices=baselines, default='classic', help="Baseline method to use")
    args = parser.parse_args()

    WINDOW_SIZE = args.window_size
    WINDOW_STRIDE = args.stride
    NUM_FEATURES = args.num_features
    TYPE = args.type
    CLUSTER = args.cluster
    NUM_MACHINES = args.num_machines

    file_name=run_pipeline(WINDOW_SIZE, WINDOW_STRIDE, NUM_FEATURES, TYPE, CLUSTER, NUM_MACHINES) #potential problem if file has already been created
    file_name=file_name.replace('_train.npy', '').replace('_test.npy', '')


    FILE = file_name
    BASELINE = args.baseline

    if not FILE:
        raise ValueError("Please provide a file name using --file_name argument.")
    

    train_data = np.load('./Data/processed/vectors/' + FILE + '_train.npy')
    test_data = np.load('./Data/processed/vectors/' + FILE + '_test.npy')

    if BASELINE in ['classic', 'all']:
        iso_results = create_isolation_forest(test_data, train_data)
        save_results(iso_results, FILE + '_isolation_forest.csv')
        kmeans_results = create_clusters(test_data, train_data)
        save_results(kmeans_results, FILE + '_kmeans.csv')
        dist_kmeans_results = create_distance_based_clusters(test_data, train_data)
        save_results(dist_kmeans_results, FILE + '_distance_kmeans.csv')
    if BASELINE in ['naive','all']:
        random_results = create_random_classifier(test_data)
        save_results(random_results, FILE + '_random.csv')
        always_normal_results = create_always_normal_classifier(test_data)
        save_results(always_normal_results, FILE + '_always_normal.csv')
        always_anomaly_results = create_always_anomaly_classifier(test_data)
        save_results(always_anomaly_results, FILE + '_always_anomaly.csv')