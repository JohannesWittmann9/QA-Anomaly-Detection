import argparse
import os.path
from itertools import product
import time

import pandas as pd
import numpy as np
from quantum.check_embedding import check_embedding
from quantum.qubo_generator_luna import qubo_generator_luna
from quantum.simulated_annealing_solver import simulated_annealing_solver
from utils.logger import Logger

from data.processData import run_pipeline
from evaluation_scripts.baseline_neal.baseline_neal import baseline_neal
from evaluation_scripts.evaluation.evaluation import evaluation
from evaluation_scripts.qubo_generator.qubo_generator import qubo_generator
from evaluation_scripts.similarity_matrix_generator.similarity_matrix_generator import similarity_matrix_generator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def generate_lambda_values(min, max, step):
    lambdas = [round(min, 10)]
    current = min
    while current + step < max:
        current += step
        lambdas.append(round(current, 10))

    if lambdas[-1] != max:
        lambdas.append(max)
    return lambdas

# With expert_custom=True, the vector columns will NOT! be the same Machine Metric (e.g. disk_q, ...) but will be
# fitted to the actual machines most relevant features.
# This is especially promising when
def create_data(expert_custom = False):
    start_time = time.time()
    print("Creating data...")
    window_sizes        = [3290]
    num_features_list   = [17]
    types               = [4]
    clusters            = [1]
    num_machines        = [8]

    combinations = product(window_sizes, num_features_list, types, clusters, num_machines)

    all_files_generated = []

    logger = Logger(log_dir="logs", experiment_name="classical_annealing")

    for window_size, num_features, type, cluster, num_machine in combinations:
        try:
            print(all_files_generated)
            print(f"\nRunning pipeline with: "
                  f"window_size={window_size}, stride={int(window_size / 2)}, "
                  f"num_features={num_features}, type={type}, cluster={cluster}, "
                  f"num_machines={num_machine}", f"expert_custom={expert_custom}")
            if type == 1:
                file_name = f"cluster{cluster}_machines{num_machine}_window{window_size}_stride{int(window_size / 2)}_features{num_features}_correlation_test.npy"
                if os.path.exists(os.path.join(BASE_DIR, "Data/processed/vectors", file_name)):
                    print("File already created")
                    all_files_generated.append({"file_name": file_name, "window_size": window_size, "strides": int(window_size / 2), "num_features": num_features, "type": type, "cluster": cluster, "num_machine": num_machine})
                    continue
            elif type == 2:
                file_name = f'cluster{cluster}_machines{num_machine}_window{window_size}_stride{int(window_size / 2)}_features{num_features}_PCA_test.npy'
                if  os.path.exists(os.path.join(BASE_DIR, "Data/processed/vectors", file_name)):
                    print("File already created")
                    all_files_generated.append({"file_name": file_name, "window_size": window_size, "strides": int(window_size / 2), "num_features": num_features, "type": type, "cluster": cluster, "num_machine": num_machine})
                    continue
            elif type == 3:
                file_name = f'cluster{cluster}_machines{num_machine}_window{window_size}_stride{int(window_size / 2)}_features{num_features}_UMAP_test.npy'
                if os.path.exists(os.path.join(BASE_DIR, "Data/processed/vectors", file_name)):
                    print("File already created")
                    all_files_generated.append({"file_name": file_name, "window_size": window_size, "strides": int(window_size / 2), "num_features": num_features, "type": type, "cluster": cluster, "num_machine": num_machine})
                    continue
            else:
                file_name = f'cluster{cluster}_machines{num_machine}_window{window_size}_stride{int(window_size / 2)}_features{num_features}_Expert_test.npy'
                if os.path.exists(os.path.join(BASE_DIR, "Data/processed/vectors", file_name)):
                    print("File already created")
                    all_files_generated.append({"file_name": file_name, "window_size": window_size, "strides": int(window_size / 2), "num_features": num_features, "type": type, "cluster": cluster, "num_machine": num_machine})
                    continue
            file_name = run_pipeline(window_size, int(window_size / 2), num_features, type, cluster, num_machine, expert_custom)
            all_files_generated.append({"file_name": file_name, "window_size": window_size, "strides": int(window_size / 2), "num_features": num_features, "type": type, "cluster": cluster, "num_machine": num_machine})
        except Exception as e:
            logger.log_error(e, context={
                "stage": "data_creation",
                "window_size": window_size,
                "stride": int(window_size / 2),
                "num_features": num_features,
                "type": type,
                "cluster": cluster,
                "num_machines": num_machine
            })
            print(f"Failed on combination: window={window_size}, stride={int(window_size / 2)}, "
                  f"features={num_features}, type={type}, cluster={cluster}, num_machine={num_machine}")

    duration = time.time() - start_time
    logger.log_epoch(0, {
        "data_creation_time": duration,
        "files_generated": len(all_files_generated)
    })
    print("Done creating data")
    print(all_files_generated)
    return all_files_generated

def main():
    parser = argparse.ArgumentParser(description="Simulated Annealing for QUBO optimization.")

    parser.add_argument("--lambda_min", type=float, required=True,
                        help="Minimum value of lambda")
    parser.add_argument("--lambda_max", type=float, required=True,
                        help="Maximum value of lambda")
    parser.add_argument("--lambda_step", type=float, required=True,
                        help="Step size for lambda values")
    parser.add_argument("--full_results", default=0, type=int, choices=[0, 1],
                        help="Whether to save full results or not")
    parser.add_argument("--separate_qubos", default=0, type=int, choices=[0, 1],
                        help="Whether to train QUBOs for each machine separately or not")
    parser.add_argument("--multiple_seeds", default=0, type=int,)
    parser.add_argument("--simulation", default= 0, type=int,)

    args = parser.parse_args()

    FULL_RESULTS = args.full_results == 1

    MULTIPLE_SEEDS = args.multiple_seeds == 1

    SIMULATION = args.simulation == 1

    logger = Logger(log_dir="logs", experiment_name="classical_annealing")
    logger.log_config({
        "lambda_min": args.lambda_min,
        "lambda_max": args.lambda_max,
        "lambda_step": args.lambda_step
    })
    try:
        start_time = time.time()

        # Enable this to create QUBOs for each machine separately
        ENABLE_MACHINE_QUBOS = args.separate_qubos == 1

        all_files = create_data(expert_custom=ENABLE_MACHINE_QUBOS)

        lambda_values = generate_lambda_values(args.lambda_min, args.lambda_max, args.lambda_step)
        logger.log_epoch(1, {"num_lambda_values": len(lambda_values)})

        print(f"lambda_values: {lambda_values}")

        columns = ["lambda", "window_size", "stride", "num_features", "type", "cluster", "num_machines", "time", "seed",
                    "embedding", 'machine','0_precision', '0_recall', '0_f1-score', '0_support',
                    '1_precision', '1_recall', '1_f1-score', '1_support',
                    'macro avg_precision', 'macro avg_recall', 'macro avg_f1-score', 'macro avg_support',
                    'weighted avg_precision', 'weighted avg_recall', 'weighted avg_f1-score', 'weighted avg_support',
                    'TN', 'FP', 'FN', 'TP',"num_anomalies", "num_normal", 'Acc', 'Bal_Acc', 'prediction', 'solution']

        results_df = pd.DataFrame(columns=columns)

        for lam in lambda_values:
            logger.log_checkpoints_metadata({
                'lambda': lam,
                'path': f'lambda_{lam}_start',
                'timestamp': time.time(),
                'status': 'started'
            })

        if ENABLE_MACHINE_QUBOS:
            enable_machine_qubos(args.lambda_min, args.lambda_max, args.lambda_step, all_files, lambda_values, SIMULATION)
            return

        for data_dict in all_files:
            dir_path = os.path.join(BASE_DIR, "Data/processed/vectors")
            full_path = os.path.join(dir_path, data_dict["file_name"])
            sim_matrix = similarity_matrix_generator(full_path)
            for lam in lambda_values:
                lambda_start = time.time()
                print(f"Testing lambda = {lam}...")

                if SIMULATION:
                    # Use for simulation
                    qubo_matrix = qubo_generator_luna(lam=lam, similarity_matrix=sim_matrix)
                else:
                    # Use for baseline neal
                    qubo_matrix = qubo_generator(lam=lam, similarity_matrix=sim_matrix)
                embedding = check_embedding(qubo_matrix=qubo_matrix)

                if MULTIPLE_SEEDS:
                    np.random.seed(42)
                    seeds = np.random.randint(0, 10000, size=450)
                    for seed in seeds:
                        if SIMULATION:
                            # Use for simulation
                            prediction, computation_time = simulated_annealing_solver(qubo_matrix, 0.0)
                        else:
                            # Use for baseline neal
                            prediction, computation_time = baseline_neal(qubo_matrix)

                        evaluation_results = evaluation(prediction, full_path, FULL_RESULTS)
                        for result in evaluation_results:
                            results_df.loc[len(results_df)] = {
                                "lambda": lam,
                                "window_size": data_dict["window_size"],
                                "stride": data_dict["strides"],
                                "num_features": data_dict["num_features"],
                                "type": data_dict["type"],
                                "cluster": data_dict["cluster"],
                                "num_machines": data_dict["num_machine"],
                                "time": computation_time,
                                "seed": seed,
                                "embedding": embedding,
                                **result
                            }
                else:
                    if SIMULATION:
                        # Use for simulation
                        prediction, computation_time = simulated_annealing_solver(qubo_matrix, 0.0)
                    else:
                        # Use for baseline neal
                        prediction, computation_time = baseline_neal(qubo_matrix)


                    evaluation_results = evaluation(prediction, full_path, FULL_RESULTS)


                    for result in evaluation_results:
                        results_df.loc[len(results_df)] = {
                        "lambda": lam,
                        "window_size": data_dict["window_size"],
                        "stride": data_dict["strides"],
                        "num_features": data_dict["num_features"],
                        "type": data_dict["type"],
                        "cluster": data_dict["cluster"],
                        "num_machines": data_dict["num_machine"],
                        "time": computation_time,
                        "embedding": embedding,
                        **result
                        }

            lambda_duration = time.time() - lambda_start

            current_results = results_df[results_df['lambda'] == lam]
            best_f1 = float(current_results['1_f1-score'].max())
            logger.log_checkpoints_metadata({
                'lambda': lam,
                'path': f'lambda_{lam}_complete',
                'timestamp': time.time(),
                'duration': lambda_duration,
                'best_f1': best_f1,
                'num_processed': len(all_files),
                'status': 'completed'
            })

            logger.log_epoch(2, {
                "lambda": lam,
                "iteration_time": lambda_duration,
                "num_processed": len(all_files)
            })

        best_df = results_df.sort_values(by=["embedding", "Bal_Acc", "1_f1-score", "time", "1_precision", "1_recall"], ascending=[False, False, False, False, False, False])

        results_path = os.path.join(BASE_DIR, "evaluation_scripts/results")
        if not os.path.exists(results_path):
            os.mkdir(results_path)

        best_df.to_csv(os.path.join(BASE_DIR, f"evaluation_scripts/results/annealing_results_{args.lambda_min}_{args.lambda_max}_{args.lambda_step}.csv"), index=False)

        total_duration = time.time() - start_time

        logger.log_checkpoints_metadata({
            'path': 'final_results',
            'timestamp': time.time(),
            'best_f1': float(best_f1),
            'best_lambda': float(best_df.iloc[0]["lambda"]),
            'total_duration': total_duration,
            'status': 'completed'
        })

        logger.log_test({
            "total_execution_time": total_duration,
            "best_f1": float(best_f1),
            "best_lambda": float(best_df.iloc[0]["lambda"]),
            "total_iterations": len(lambda_values)
    })

    except Exception as e:
        logger.log_error(e, context={
            "stage": "main_execution",
            "lambda_min": args.lambda_min,
            "lambda_max": args.lambda_max,
            "lambda_step": args.lambda_step
        })
        raise

def enable_machine_qubos(lambda_min, lambda_max, lambda_step, all_files, lambda_values, simulation):
    columns = ["lambda", "window_size", "stride", "num_features", "type", "cluster", "num_machines", "time",
                    "embedding", 'machine','0_precision', '0_recall', '0_f1-score', '0_support',
                    '1_precision', '1_recall', '1_f1-score', '1_support',
                    'macro avg_precision', 'macro avg_recall', 'macro avg_f1-score', 'macro avg_support',
                    'weighted avg_precision', 'weighted avg_recall', 'weighted avg_f1-score', 'weighted avg_support',
                    'TN', 'FP', 'FN', 'TP',"num_anomalies", "num_normal", 'Acc', 'Bal_Acc', 'prediction', 'solution']

    results_df = pd.DataFrame(columns=columns)
    for data_dict in all_files:
        dir_path = os.path.join(BASE_DIR, "Data/processed/vectors")
        full_path = os.path.join(dir_path, data_dict["file_name"])
        data = np.load(full_path)
        machine_ids = data[:, -2]
        unique_ids = np.unique(machine_ids)
        grouped_rows = [data[machine_ids == uid] for uid in unique_ids]
        for machine in grouped_rows:
            sim_matrix = similarity_matrix_generator(full_path, data=machine)
            for lam in lambda_values:
                print(f"\nProcessing file: {data_dict['file_name']}")
                print(f"Processing machine {machine[0][-2]} with {len(machine)} rows")
                print(f"Testing lambda = {lam}...")
                qubo_matrix = qubo_generator(lam=lam, similarity_matrix=sim_matrix)

                embedding = check_embedding(qubo_matrix=qubo_matrix)

                if simulation:
                    # Use for simulation
                    prediction, computation_time = simulated_annealing_solver(qubo_matrix, 0.0)
                else:
                    # Use for baseline neal
                    prediction, computation_time = baseline_neal(qubo_matrix)



                evaluation_results = evaluation(prediction, full_path, False, data=machine)


                for result in evaluation_results:
                    result.pop('machine')
                    results_df.loc[len(results_df)] = {
                        "lambda": lam,
                        "window_size": data_dict["window_size"],
                        "stride": data_dict["strides"],
                        "num_features": data_dict["num_features"],
                        "type": data_dict["type"],
                        "cluster": data_dict["cluster"],
                        "num_machines": data_dict["num_machine"],
                        "time": computation_time,
                        "embedding": embedding == 1,
                        "machine": machine[0][-2],
                        **result
                    }
        for lam in lambda_values:
            # Average row
            if not results_df.empty:
                avg_cols = [
                "time",
                "0_precision", "0_recall", "0_f1-score", "0_support",
                "1_precision", "1_recall", "1_f1-score", "1_support",
                "macro avg_precision", "macro avg_recall", "macro avg_f1-score", "macro avg_support",
                "weighted avg_precision", "weighted avg_recall", "weighted avg_f1-score", "weighted avg_support",
                "TN", "FP", "FN", "TP", "num_anomalies", "num_normal", "Acc", "Bal_Acc"
                ]
                avg_row = results_df[avg_cols].mean(numeric_only=True)
                avg_row["lambda"] = lam
                avg_row["window_size"] = data_dict["window_size"]
                avg_row["stride"] = data_dict["strides"]
                avg_row["num_features"] = data_dict["num_features"]
                avg_row["type"] = data_dict["type"]
                avg_row["cluster"] = data_dict["cluster"]
                avg_row["num_machines"] = data_dict["num_machine"]
                avg_row["machine"] = "all_machines"
                avg_row["prediction"] = []
                avg_row["solution"] = []
                avg_row["embedding"] = results_df["embedding"].all()
                results_df.loc[len(results_df)] = avg_row

        best_df = results_df.sort_values(by=["embedding", "Bal_Acc", "1_f1-score", "time", "1_precision", "1_recall"], ascending=[False, False, False, False, False, False])

        results_path = os.path.join(BASE_DIR, "evaluation_scripts/results")
        if not os.path.exists(results_path):
            os.mkdir(results_path)

        best_df.to_csv(os.path.join(BASE_DIR, f"evaluation_scripts/results/annealing_results_{lambda_min}_{lambda_max}_{lambda_step}.csv"), index=False)

if __name__ == "__main__":
    main()
