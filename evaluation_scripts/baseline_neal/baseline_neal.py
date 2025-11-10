import time

import numpy as np
from neal import SimulatedAnnealingSampler
from utils.logger import Logger

logger = Logger(log_dir="logs", experiment_name="baseline_neal")
logger.log_config({"num_reads": 100})

def baseline_neal(qubo_matrix, seed = 42, num_reads=100):
    """

    :param qubo_matrix:
    :param lam:
    :param variant:
    :param matrix_suffix:
    :return: (Array as the assignment of the variables, time needed)
    """
    print("Starting baseline neal")
    n = max(max(i, j) for i, j in qubo_matrix.keys()) + 1

    logger.log_epoch(epoch=0, metrics={
        "qubo_size": n,
        "num_entries": len(qubo_matrix)
    })

    #solve with Neal (D-Wave Neal)
    start_time = time.time()
    sampler = SimulatedAnnealingSampler()
    sampleset = sampler.sample_qubo(qubo_matrix, num_reads = num_reads, seed = seed)
    end_time = time.time()
    elapsed_time = end_time - start_time
    logger.log_test({
        "elapsed_time_sec": round(elapsed_time, 4)
    })
    best_sample = sampleset.first.sample
    x = np.array([best_sample[i] for i in range(n)])

    return x, elapsed_time