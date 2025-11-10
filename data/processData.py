import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
import json
import pandas as pd
import numpy as np
import argparse
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import joblib
import umap.umap_ as umap
from collections import Counter

from utils.logger import Logger


# This script will be used for our executable pipeline
COLUMN_NAMES = [
    "cpu_r", "load_1", "load_5", "load_15", "mem_shmem", "mem_u", "mem_u_e", "total_mem",
    "disk_q", "disk_r", "disk_rb", "disk_svc", "disk_u", "disk_w", "disk_wa", "disk_wb",
    "si", "so", "eth1_fi", "eth1_fo", "eth1_pi", "eth1_po",
    "tcp_tw", "tcp_use", "active_opens", "curr_estab", "in_errs", "in_segs",
    "listen_overflows", "out_rsts", "out_segs", "passive_opens", "retransegs",
    "tcp_timeouts", "udp_in_dg", "udp_out_dg", "udp_rcv_buf_errs", "udp_snd_buf_errs"
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
logger = Logger(log_dir="logs", experiment_name="data_processing")

def process_directory(directory, machine_cluster, num_machines):
    start_time = time.time()
    if machine_cluster == 1:
        if num_machines > 8 or num_machines < 1:
            raise ValueError("Cluster 1 requires 1-8 machines.")
    if machine_cluster == 2:
        if num_machines > 9 or num_machines < 1:
            raise ValueError("Cluster 2 requires 1-9 machines.")
    if machine_cluster == 3:
        if num_machines > 11 or num_machines < 1:
            raise ValueError("Cluster 3 requires 1-11 machines.")
    
    return_df = pd.DataFrame()
    dir_cluster = directory + "cluster-" + str(machine_cluster) + "/"
    for machine in range(1, num_machines + 1):
        filename = f"machine-{machine_cluster}-{machine}.csv"
        if not os.path.exists(os.path.join(dir_cluster, filename)):
            print(f"Skipping File {filename} does not exist in {dir_cluster}")
            continue
        print(f"Processing file: {filename} in directory: {dir_cluster}")
        df = pd.read_csv(os.path.join(dir_cluster, filename))
        df = df.drop(columns=["Unnamed: 0"])
        df["machine_id"] = machine  # Add machine id column
        return_df = pd.concat([return_df, df], ignore_index=True)
    print(f"Processed {len(return_df)} rows from cluster {machine_cluster} with {num_machines} machines.")
    duration = time.time() - start_time
    logger.log_epoch(epoch=1, metrics={
        "directory_processing_time": duration,
        "rows_processed": len(return_df),
        "cluster": machine_cluster,
        "num_machines": num_machines
    })
    return return_df

def process_cluster(machine_cluster):
    start_time = time.time()
    data_directory = {}
    dir_test = os.path.join(BASE_DIR,"ServerMachineDataset/test")
    dir_train = os.path.join(BASE_DIR,"ServerMachineDataset/train")
    out = os.path.join(BASE_DIR,"processed/")

    if machine_cluster not in [1, 2, 3]:
        logger.log_test({"error": "Invalid machine cluster"})
        raise ValueError("Invalid machine cluster. Choose from 1, 2, or 3.")

    # Create directories for processed data
    test_dir = out + "test/cluster-" + str(machine_cluster)
    if not os.path.exists(test_dir):
        os.makedirs(test_dir, exist_ok=True)
    else:
        print(f"\nDirectories for cluster already exists. Skipping further processing.")
        return
    train_dir = out + "train/cluster-" + str(machine_cluster)
    if not os.path.exists(train_dir):
        os.makedirs(train_dir, exist_ok=True)
    

    # Test Data
    for filename in os.listdir(dir_test):
        if filename.startswith("machine-" + str(machine_cluster) + "-"):
            filepath = os.path.join(dir_test, filename)
            df_features = pd.read_csv(filepath, header=None, names=COLUMN_NAMES)
            df_label = pd.read_csv(os.path.join(BASE_DIR, 'ServerMachineDataset/test_label/') + filename, header=None, names=["anomaly_label"])
            df = pd.concat([df_features, df_label], axis=1)
            data_directory[filename] = df
            df.to_csv(out + "test/cluster-" + str(machine_cluster) +"/" + filename.rsplit('.',1)[0] + ".csv")

    # Train Data
    for filename in os.listdir(dir_train):
        if filename.startswith("machine-" + str(machine_cluster) + "-"):
            filepath = os.path.join(dir_train, filename)
            df = pd.read_csv(filepath, header=None, names=COLUMN_NAMES)
            data_directory[filename] = df
            df.to_csv(out + "train/cluster-" + str(machine_cluster) +"/" + filename.rsplit('.',1)[0] + ".csv")   
    duration = time.time() - start_time
    logger.log_epoch(epoch=2, metrics={
        "cluster_processing_time": duration,
        "machine_cluster": machine_cluster
    })

def analyze_anomaly_normal_ratio(windows, window_size, num_machines, threshold=None, custom_threshold_dict = None, original_ratio=None):
    print(f"Analyzing anomaly-normal ratio for window size {window_size} with threshold {threshold}...")

    output_dir = os.path.join(BASE_DIR, 'processed/analysis')
    output_file = os.path.join(output_dir, f"anomaly_normal_ratio_threshold{threshold if threshold is not None else 'Any'}.csv")
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output will be saved to {output_file}")

    # Check if the output file already exists
    file_exists = os.path.isfile(output_file)

    for machine_id in range(1, num_machines + 1):
        machine_windows = windows[windows['machine_id'] == machine_id]
        print(f"Processing machine {machine_id} with {len(machine_windows)} windows.")
        
        if machine_windows.empty:
            print(f"Window Size {window_size} No data for machine {machine_id}. Skipping.")
            continue

        total_windows = len(machine_windows)
        anomaly_count = machine_windows['anomaly_label'].sum()
        normal_count = total_windows - anomaly_count
        anomaly_ratio = anomaly_count / total_windows if total_windows > 0 else 0

        print(f"Machine {machine_id}: Total Windows: {total_windows}, Anomalies: {anomaly_count}, Normal: {normal_count}, Anomaly Ratio: {anomaly_ratio:.2f}")

        if custom_threshold_dict is not None:
            threshold = custom_threshold_dict[str(machine_id)]

        new_row = pd.DataFrame([{
            'window_size': window_size,
            'machine_id': machine_id,
            'total_windows': total_windows,
            'anomaly_count': anomaly_count,
            'normal_count': normal_count,
            'threshold': threshold if threshold is not None else 'N/A',
            'original_anomaly_ratio': original_ratio[str(machine_id)] if original_ratio is not None else 'N/A',
            'anomaly_ratio': anomaly_ratio
        }])

        # Append to CSV, write header only if file doesn't already exist
        new_row.to_csv(output_file, mode='a', index=False, header=not file_exists)
        file_exists = True  # Ensure header is only written once

def create_anomaly_label(window, threshold=None): 
    if threshold is None:
        return_value = int(window["anomaly_label"].any())
    # Create anomaly label based on the threshold
    else:
        anomaly_percent = window['anomaly_label'].mean()
        return_value = int(np.isclose(anomaly_percent, threshold, atol=1e-6) or anomaly_percent > threshold)
    return return_value


def create_sliding_windows(data, window_size, step_size, num_features, type, labels=False, cluster=1, num_machines=8, expert_custom=False):
    start_time = time.time()
    data = scale_data(data)
    windows = []

    # Step 1: Compute original anomaly ratio per machine
    custom_threshold_dict = {}
    for machine_id, machine_df in data.groupby("machine_id"):
        total = len(machine_df)
        anomaly_count = machine_df["anomaly_label"].sum() if "anomaly_label" in machine_df.columns else 0
        ratio = anomaly_count / total if total > 0 else 0
        custom_threshold_dict[str(machine_id)] = ratio


    original_ratio = custom_threshold_dict

    # Set threshold to "Custom" for values from custom_treshold_dict (you can assign values for machines here), "Dynamic" for a 
    # mostly static ratio, and you can also just use a float, e.g. 0.1 for at least 10% of anomalies for a 1 label. Use "Any" to just use the label of any anomaly
    threshold = "Dynamic"

    # Step 2: Precompute anomaly coverage for each window (per machine)
    machine_windows_percent = {}
    for machine_id, machine_df in data.groupby("machine_id"):
        percents = []
        for i in range(0, len(machine_df) - window_size + 1, step_size):
            window = machine_df.iloc[i:i+window_size]
            percent = window['anomaly_label'].mean() if 'anomaly_label' in window.columns else 0
            percents.append(percent)
        machine_windows_percent[machine_id] = percents

    # Step 3: Find best threshold per machine that matches original anomaly ratio
    thresholds_per_machine = {}
    if labels and threshold == "Dynamic":
        for machine_id, percents in machine_windows_percent.items():
            target_ratio = custom_threshold_dict[str(machine_id)]
            best_thresh = 0
            min_diff = float('inf')
            for t in np.linspace(0, 1, 1001):
                predicted_labels = [int(p >= t) for p in percents]
                current_ratio = sum(predicted_labels) / len(predicted_labels)
                #if current_ratio in [0.0, 1.0]:
                    #print(f"⚠️  Warning: For machine {machine_id}, window size {window_size} may be too large "
                    #f"for accurate thresholding (resulting ratio: {current_ratio:.4f}).")

                diff = abs(current_ratio - target_ratio)
                if diff < min_diff:
                    min_diff = diff
                    best_thresh = t
            # Recompute the predicted labels using best_thresh
            predicted_labels = [int(p >= best_thresh) for p in percents]
            anomalous_count = sum(predicted_labels)

            # If no window is labeled anomalous, force the highest threshold that includes at least one
            if anomalous_count == 0:
                #print(f"⚠️  No anomalies detected for machine {machine_id} with window size {window_size}. "
                #f"Forcing threshold to include at least one anomaly.")
                for t in sorted(percents, reverse=True):
                    if t > 0:
                        best_thresh = t
                        break  # Stop at the highest non-zero percent

            thresholds_per_machine[str(machine_id)] = best_thresh
    print(f"Custom thresholds per machine: {custom_threshold_dict}")
    print(f"Thresholds per machine: {thresholds_per_machine}")
    # Step 4: Generate sliding windows with anomaly labels
    for machine_id, machine_df in data.groupby("machine_id"):
        machine_df = machine_df.reset_index(drop=True)
        for i in range(0, len(machine_df) - window_size + 1, step_size):
            window = machine_df.iloc[i:i+window_size]
            window_transformed = get_feature_vectors(window)
            window_transformed['machine_id'] = machine_id

            if labels:
                # Use precomputed threshold
                if threshold == "Any":
                    window_transformed['anomaly_label'] = window['anomaly_label'].any()
                elif threshold == "Custom":
                    thresh_value = custom_threshold_dict[str(machine_id)]
                    window_transformed['anomaly_label'] = create_anomaly_label(window, thresh_value)
                elif threshold == "Dynamic":
                    thresh_value = thresholds_per_machine[str(machine_id)]
                    custom_threshold_dict = thresholds_per_machine
                    window_transformed['anomaly_label'] = create_anomaly_label(window, thresh_value)
                else:
                    thresh_value = threshold  # fixed threshold, if used
                    window_transformed['anomaly_label'] = create_anomaly_label(window, thresh_value)

            windows.append(window_transformed)

    # Combine windows
    windows = pd.DataFrame(windows)

    if labels:
        analyze_anomaly_normal_ratio(windows, window_size, num_machines, threshold, custom_threshold_dict, original_ratio)

    # Feature extraction
    get_expert_features(windows, num_features, cluster, num_machines, info=True)
    if type == 1 and labels:
        transformed_data = get_n_correladed_features(windows, num_features)
    elif type == 2:
        transformed_data = get_pca_features(windows, num_features)
    elif type == 3:
        transformed_data = get_umap_features(windows, num_features)
    elif type == 4:
        transformed_data = get_expert_features(windows, num_features, cluster, num_machines, expert_custom=expert_custom)

    # Logging
    duration = time.time() - start_time
    logger.log_epoch(epoch=3, metrics={
        "window_creation_time": duration,
        "window_size": window_size,
        "step_size": step_size,
        "num_features": num_features,
        "type": type,
        "num_windows": len(windows)
    })

    return transformed_data


def get_n_correladed_features(data, num_features):
    start_time = time.time()
    corrs = data.corr(numeric_only=True)['anomaly_label'].drop('anomaly_label').sort_values(key=abs, ascending=False)
    # Select top num_features most correlated features for visualization
    top_features = corrs.head(num_features).index
    windows_top = data[top_features.tolist() + ['anomaly_label']]
    print(top_features)
    print(windows_top.columns.tolist())
    duration = time.time() - start_time
    logger.log_epoch(epoch=4, metrics={
        "correlation_time": duration,
        "num_features": num_features,
        "selected_features": top_features.tolist()
    })
    return windows_top

def get_pca_features(data, num_features):
    start_time = time.time()
    # Remove the label before PCA
    feature_cols = [col for col in data.columns if col != "anomaly_label"]
    #model_path = os.path.join(BASE_DIR, "models/pca_model.joblib")
    #if os.path.exists(model_path):
        #pca_model = joblib.load(model_path)
        #print("Loaded existing PCA model.")
    #else:
    print("Training new PCA model...")
    pca_model = PCA(n_components=num_features)
    pca_model.fit(data[feature_cols])
    #os.makedirs(os.path.join(BASE_DIR, 'models'), exist_ok=True)
    #joblib.dump(pca_model, model_path)
    #print("Saved new PCA model.")
    data_pca = pca_model.transform(data[feature_cols])
    # Create DataFrame for PCA features
    df_pca = pd.DataFrame(data_pca, columns=[f'pc_{i+1}' for i in range(num_features)])
    # Add the label back if it was present
    if "machine_id" in data.columns:
        df_pca["machine_id"] = data["machine_id"].values
    if "anomaly_label" in data.columns:
        df_pca["anomaly_label"] = data["anomaly_label"].values
    print(f"PCA components: {df_pca.columns.tolist()}")
    duration = time.time() - start_time
    logger.log_epoch(epoch=5, metrics={
        "pca_time": duration,
        "num_features": num_features,
        "explained_variance_ratio": pca_model.explained_variance_ratio_.tolist()
    })
    return df_pca

def get_umap_features(data, num_features):
    start_time = time.time()
    # Remove the label before UMAP
    feature_cols = [col for col in data.columns if col != "anomaly_label"]

    #model_path = os.path.join(BASE_DIR, 'models/umap_model.joblib')
    #if os.path.exists(model_path):
        #umap_model = joblib.load(model_path)
        #print("Loaded existing UMAP model.")
    #else:
    print("Training new UMAP model...")
    umap_model = umap.UMAP(n_components=num_features, n_neighbors=100, min_dist=0.1)
    umap_model.fit(data[feature_cols])
    #os.makedirs(os.path.join(BASE_DIR, 'models'), exist_ok=True)
    #joblib.dump(umap_model, model_path)
    #print("Saved new UMAP model.")
    data_umap = umap_model.transform(data[feature_cols])
    # Create DataFrame for UMAP features
    df_umap = pd.DataFrame(data_umap, columns=[f'umap_{i+1}' for i in range(num_features)])
    # Add the label back if it was present
    if "machine_id" in data.columns:
        df_umap["machine_id"] = data["machine_id"].values
    if "anomaly_label" in data.columns:
        df_umap["anomaly_label"] = data["anomaly_label"].values
    print(f"UMAP components: {df_umap.columns.tolist()}")
    duration = time.time() - start_time
    logger.log_epoch(epoch=6, metrics={
        "umap_time": duration,
        "num_features": num_features
    })
    return df_umap

# Info flag is used to only print the anomaly length information
def get_expert_features(data, num_features, cluster, num_machines,info=False, expert_custom=False):
    path = os.path.join(BASE_DIR, "ServerMachineDataset/interpretation_label")

    if info:
        # Stats show for whole dataset
        anomaly_lengths = []
        num_machines = 15
        for machine in range(1, num_machines + 1):
            for cluster in range(1, 4):
                filename = f"machine-{cluster}-{machine}.txt"
                if not os.path.exists(os.path.join(path, filename)):
                    print(f"File {filename} does not exist in {path}. Skipping.")
                    continue
            
                anomaly_lengths_current = []
                filepath = os.path.join(path, filename)
                with open(filepath, "r") as f:
                    for line in f:
                        if ":" in line:
                            # Length in format, e.g. 15849-16368
                            length, _ = line.strip().split(":")
                            start, end = map(int, length.split('-'))
                            anomaly_lengths_current.append(end - start)
                if anomaly_lengths_current:
                    anomaly_lengths += anomaly_lengths_current
        if anomaly_lengths:
            print(f"Average anomaly length for cluster {str(cluster)}: {np.mean(anomaly_lengths)}")
            print(f"Standard Deviation of anomaly length for cluster {str(cluster)}: {np.std(anomaly_lengths)}")
            print(f"Median anomaly length for cluster {str(cluster)}: {np.median(anomaly_lengths)}")
            print(f"Max anomaly length for cluster {str(cluster)}: {np.max(anomaly_lengths)}")
            print(f"Min anomaly length for cluster {str(cluster)}: {np.min(anomaly_lengths)}")
            print(f"Total number of anomalies for cluster {str(cluster)}: {len(anomaly_lengths)}")
            print(f"Anomaly lengths: {anomaly_lengths}")
        return
    

    if expert_custom:
        print("Using custom expert features extraction.")
        top_features_dict = {}
        # Loop over files in the directory
        for machine in range(1, num_machines + 1):
            filename = f"machine-{cluster}-{machine}.txt"
            if not os.path.exists(os.path.join(path, filename)):
                print(f"File {filename} does not exist in {path}. Skipping.")
                continue
            print(f"Processing file: {filename}")
            filepath = os.path.join(path, filename)
            counter = Counter()
            with open(filepath, "r") as f:
                for line in f:
                    if ":" in line:
                        _, features = line.strip().split(":")
                        feature_list = features.split(",")
                        counter.update(feature_list)

            top_features = []
            # Display sorted feature counts
            for feature in counter.most_common():
                top_features.append(COLUMN_NAMES[int(feature[0]) - 1])
            top_features_dict[machine] = top_features

        feature_columns = []
        expert_df = pd.DataFrame()
        for machine in range(1, num_machines + 1):
            if machine not in top_features_dict:
                print(f"Machine {machine} does not have any features. Skipping.")
                continue
            top_features = top_features_dict[machine]
            print(f"Top features for machine {machine}: {top_features}")
            # Add the top features for each machine to the feature columns
            data_machine = data[data["machine_id"] == machine]
            if data_machine.empty:
                print(f"No data for machine {machine}. Skipping.")
                continue
            
            for feature in top_features:
                #feature_columns += [ feature + "_var", feature + "_max",feature + "_min",
                #                     feature + "_slope", feature + "_zscore_last"]
                feature_columns += [ feature + "_mean", feature + "_var",
                                feature + "_slope", feature + "_zscore_last"]
                # zscore_last, slope, diff, last
                if len(feature_columns) >= num_features:
                    break
            feature_columns = feature_columns[:num_features]
            data_machine_features = data_machine[feature_columns].copy()

            if "machine_id" in data_machine.columns:
                data_machine_features["machine_id"] = data_machine["machine_id"].values
            if "anomaly_label" in data_machine.columns:
                data_machine_features["anomaly_label"] = data_machine["anomaly_label"].values

            expert_df = pd.concat([expert_df, data_machine_features], ignore_index=True)
        return expert_df


    print("Using default expert features extraction.")
    # Count features
    counter = Counter()

    # Loop over files in the directory
    for machine in range(1, num_machines + 1):
            filename = f"machine-{cluster}-{machine}.txt"
            if not os.path.exists(os.path.join(path, filename)):
                print(f"File {filename} does not exist in {path}. Skipping.")
                continue
            print(f"Processing file: {filename}")
            filepath = os.path.join(path, filename)
            with open(filepath, "r") as f:
                for line in f:
                    if ":" in line:
                        _, features = line.strip().split(":")
                        feature_list = features.split(",")
                        counter.update(feature_list)

    top_features = []
    # Display sorted feature counts
    for feature in counter.most_common():
        top_features.append(COLUMN_NAMES[int(feature[0]) - 1])

    feature_columns = []
    for feature in top_features:
        #feature_columns += [ feature + "_var", feature + "_max",feature + "_min",
        #                     feature + "_slope", feature + "_zscore_last"]
        feature_columns += [ feature + "_mean", feature + "_var",
                             feature + "_slope", feature + "_zscore_last"]
        # zscore_last, slope, diff, last
        if len(feature_columns) >= num_features:
            break
    feature_columns = feature_columns[:num_features]
    expert_df = data[feature_columns].copy()
    if "machine_id" in data.columns:
        expert_df["machine_id"] = data["machine_id"].values
    if "anomaly_label" in data.columns:
        expert_df["anomaly_label"] = data["anomaly_label"].values
    print(f"Top {num_features} expert features: {feature_columns}")
    return expert_df


# had to fix the path to save the data
def save_data(data: np.ndarray, filename):
    os.makedirs(os.path.join(BASE_DIR,'processed/vectors'), exist_ok=True)
    np.save(os.path.join(BASE_DIR,'processed/vectors') + filename, data)

def scale_data(data):
    scaler = StandardScaler()
    feature_cols = [col for col in data.columns if (col != "anomaly_label" and col != "machine_id")]
    data_scaled = pd.DataFrame(scaler.fit_transform(data[feature_cols]), columns=feature_cols)
    if "machine_id" in data.columns:
        data_scaled["machine_id"] = data["machine_id"].values
    if "anomaly_label" in data.columns:
      data_scaled["anomaly_label"] = data["anomaly_label"].values
    return data_scaled
    
def get_feature_vectors(window):
    row={}
    feature_cols = [col for col in window.columns if col not in ["anomaly_label", "machine_id"]]
    for col in feature_cols:
        vals = window[col].values
        row[f"{col}_mean"] = np.mean(vals) #Mittelwert
        row[f"{col}_var"] = np.var(vals) #Varianz
        row[f"{col}_max"] = np.max(vals) #Maximum
        row[f"{col}_min"] = np.min(vals) #Minimum
        #row[f"{col}_last"] = vals[-1] #Letzter Wert
        #row[f"{col}_diff"] = vals[-1] - vals[0] #Differenz vom Start bis Ende
        row[f"{col}_slope"] = np.polyfit(np.arange(len(vals)), vals, 1)[0] if len(vals) > 1 else 0 #Steigung
        row[f"{col}_zscore_last"] = (vals[-1] - np.mean(vals)) / np.std(vals) if np.std(vals) > 0 else 0 #Z-Score des letzten Wertes
        #row[f"{col}_median"] = np.median(vals)

    return row

def run_pipeline(WINDOW_SIZE, WINDOW_STRIDE, NUM_FEATURES, TYPE, CLUSTER, NUM_MACHINES, EXPERT_CUSTOM=False):
    pipeline_start = time.time()
    logger.log_epoch(0,{'step':'process_cluster'})

    process_cluster(CLUSTER)
    logger.log_epoch(1,{'step':'load_data'})

    test_dir = os.path.join(BASE_DIR, "processed/test/")
    train_dir = os.path.join(BASE_DIR, "processed/train/")

    logger.log_epoch(2,{'rows_train':len(train_dir),'rows_test':len(test_dir)})

    test_data = process_directory(test_dir, CLUSTER, NUM_MACHINES)
    train_data = process_directory(train_dir, CLUSTER, NUM_MACHINES)

    if TYPE == 1:  # if using correlation, cannot use it on training data, since it has no labels
        test_window = create_sliding_windows(test_data, WINDOW_SIZE, WINDOW_STRIDE, NUM_FEATURES, TYPE, labels=True)
        save_data(test_window,
                  f'/cluster{CLUSTER}_machines{NUM_MACHINES}_window{WINDOW_SIZE}_stride{WINDOW_STRIDE}_features{NUM_FEATURES}_correlation_test.npy')
        return f'cluster{CLUSTER}_machines{NUM_MACHINES}_window{WINDOW_SIZE}_stride{WINDOW_STRIDE}_features{NUM_FEATURES}_correlation_test.npy'
    else:
        train_window = create_sliding_windows(train_data, WINDOW_SIZE, WINDOW_STRIDE, NUM_FEATURES, TYPE, labels=False,
                                              cluster=CLUSTER, num_machines=NUM_MACHINES, expert_custom=EXPERT_CUSTOM)
        test_window = create_sliding_windows(test_data, WINDOW_SIZE, WINDOW_STRIDE, NUM_FEATURES, TYPE, labels=True,
                                             cluster=CLUSTER, num_machines=NUM_MACHINES, expert_custom=EXPERT_CUSTOM)
        if TYPE == 2:
            save_data(train_window,
                      f'/cluster{CLUSTER}_machines{NUM_MACHINES}_window{WINDOW_SIZE}_stride{WINDOW_STRIDE}_features{NUM_FEATURES}_PCA_train.npy')
            save_data(test_window,
                      f'/cluster{CLUSTER}_machines{NUM_MACHINES}_window{WINDOW_SIZE}_stride{WINDOW_STRIDE}_features{NUM_FEATURES}_PCA_test.npy')
            # delete PCA model after use
            model_path = './models/pca_model.joblib'
            if os.path.exists(model_path):
                os.remove(model_path)
                print("Deleted PCA model:", model_path)
            return f'cluster{CLUSTER}_machines{NUM_MACHINES}_window{WINDOW_SIZE}_stride{WINDOW_STRIDE}_features{NUM_FEATURES}_PCA_test.npy'
        elif TYPE == 3:
            save_data(train_window,
                      f'/cluster{CLUSTER}_machines{NUM_MACHINES}_window{WINDOW_SIZE}_stride{WINDOW_STRIDE}_features{NUM_FEATURES}_UMAP_train.npy')
            save_data(test_window,
                      f'/cluster{CLUSTER}_machines{NUM_MACHINES}_window{WINDOW_SIZE}_stride{WINDOW_STRIDE}_features{NUM_FEATURES}_UMAP_test.npy')
            # delete UMAP model after use
            model_path = './models/umap_model.joblib'
            if os.path.exists(model_path):
                os.remove(model_path)
                print("Deleted UMAP model:", model_path)
            return f'cluster{CLUSTER}_machines{NUM_MACHINES}_window{WINDOW_SIZE}_stride{WINDOW_STRIDE}_features{NUM_FEATURES}_UMAP_test.npy'
        else:
            save_data(train_window,
                      f'/cluster{CLUSTER}_machines{NUM_MACHINES}_window{WINDOW_SIZE}_stride{WINDOW_STRIDE}_features{NUM_FEATURES}_Expert_train.npy')
            save_data(test_window,
                      f'/cluster{CLUSTER}_machines{NUM_MACHINES}_window{WINDOW_SIZE}_stride{WINDOW_STRIDE}_features{NUM_FEATURES}_Expert_test.npy')
            return f'cluster{CLUSTER}_machines{NUM_MACHINES}_window{WINDOW_SIZE}_stride{WINDOW_STRIDE}_features{NUM_FEATURES}_Expert_test.npy'

# output shape is (number_of_windows, number_of_features) <- for test its 3886, 21

if __name__ == "__main__":

    start_time = time.time()
    #changed the path to the processed data, since data is already in processed folder, we just need to load it
    parser = argparse.ArgumentParser(description="Process data with sliding windows.")
    parser.add_argument("--window_size", type=int, default=100, help="Size of the sliding window")
    parser.add_argument("--stride", type=int, default=50, help="Stride of the sliding window")
    parser.add_argument("--num_features", type=int, default=20, help="Number of features to use")
    parser.add_argument("--type", type=int, default=1, help="Type of feature transformation")
    parser.add_argument("--cluster", type=int, default=1, help="Cluster number (1, 2, or 3)")
    parser.add_argument("--num_machines", type=int, default=8, help="Number of machines in the cluster (1-8 for cluster 1, 1-9 for cluster 2, 1-11 for cluster 3)")
    args = parser.parse_args()

    logger.log_config({
        "window_size": args.window_size,
        "stride": args.stride,
        "num_features": args.num_features,
        "type": args.type,
        "cluster": args.cluster,
        "num_machines": args.num_machines,
        "start_time": start_time
    })

    WINDOW_SIZE = args.window_size
    WINDOW_STRIDE = args.stride
    NUM_FEATURES = args.num_features
    TYPE = args.type
    CLUSTER = args.cluster
    NUM_MACHINES = args.num_machines

    run_pipeline(WINDOW_SIZE, WINDOW_STRIDE, NUM_FEATURES, TYPE, CLUSTER, NUM_MACHINES)
    total_duration = time.time() - start_time
    logger.log_test({"total_execution_time": total_duration})





