import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report, confusion_matrix, balanced_accuracy_score
import time
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.logger import Logger

logger = Logger(log_dir="logs", experiment_name="evaluation")

def evaluate_list_of_sol(pred_list, full_path, full_results = False, data=None):
    all_results = []
    run = 1
    for pred in pred_list:
        results = evaluation(pred, full_path, full_results, data, run=run)
        all_results.extend(results)
        run += 1

    return all_results

def evaluation(prediction_array, full_path, full_results = False, data=None, run=None):
    """
    :param prediction_array
    :param full_path
    :param full_results:
    :return: precision, recall, f1_score
    """
    print("Evaluating solution array")
    if data is None:
        data = np.load(full_path)

    y_pred = prediction_array
    machine_ids = data[:, -2].astype(int)
    y_true = data[:, -1].astype(int)

    results = []

    print("Evaluating all machines")
    general_results = calculate_metrics(y_true, y_pred, "all_machines", run=run)
    results.append(general_results)

    if full_results:
        for machine_id in np.unique(machine_ids):
            indices = np.where(machine_ids == machine_id)[0]
            print(f"Evaluating machine {machine_id} with {len(indices)} samples")
            machine_results = calculate_metrics(y_true[indices], y_pred[indices], machine_id, run=run)
            results.append(machine_results)

    logger.log_config({
        "test_path": full_path,
        "num_samples": len(y_true)
    })

    return results


def calculate_metrics(y_true, y_pred, machine_name, run=None):
    report = classification_report(y_true, y_pred, zero_division=0, output_dict=True)
    conf_matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = conf_matrix.ravel()
    acc = (tp + tn) / (tp + tn + fp + fn)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    num_anomalies = tp + fn
    num_normal_samples = tn + fp

    print(f"Precision: {report['macro avg']['precision']}")
    print(f"Recall: {report['macro avg']['recall']}")
    print(f"F1 score: {report['macro avg']['f1-score']}")
    print(f"Number of anomalies: {num_anomalies} / Number of normal samples: {num_normal_samples}")
    print(f"True Negatives: {tn}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"True Positives: {tp}")
    print(f"Accuracy: {acc}")
    print(f"Balanced Accuracy: {bal_acc}")

    flat_report = flatten_result(report)

    return_obj = {  "machine": machine_name,
                    **flat_report,
                    "run": run,
                    "TN": tn,
                    "FP": fp,
                    "FN": fn,
                    "TP": tp,
                    "num_anomalies": num_anomalies,
                    "num_normal": num_normal_samples,
                    "Acc": acc,
                    "Bal_Acc": bal_acc,
                    "prediction": y_pred.tolist(),
                    "solution": y_true.tolist()}
    return return_obj

def flatten_result(result_dict):
    flat = {}
    for key in ['0', '1', 'macro avg', 'weighted avg']:
        for metric, value in result_dict.get(key, {}).items():
            flat[f'{key}_{metric}'] = value
    return flat
