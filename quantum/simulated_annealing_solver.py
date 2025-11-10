import time
import dimod
import numpy as np


def simulated_annealing_solver(qubo_matrix, offset: float):
    """
    The simulated annealer for dwave (simulated)

    :param qubo_matrix: QUBO matrix
    :param offset: The offset
    :return:
        prediction array and time
    """

    linear, quadratic = qubo_to_bqm_terms(qubo_matrix)

    vartype = dimod.Vartype.BINARY
    bqm = dimod.BinaryQuadraticModel(linear, quadratic, offset, vartype)

    start_time = time.time()
    sampler = dimod.SimulatedAnnealingSampler()
    sample_set = sampler.sample(bqm)

    best_sample = sample_set.first.sample
    best_energy = sample_set.first.energy
    end_time = time.time()
    elapsed_time = end_time - start_time

    pred_array = np.array([int(v) for v in best_sample.values()])

    return pred_array, elapsed_time

def qubo_to_bqm_terms(qubo_matrix: dict):
    if not isinstance(qubo_matrix, np.ndarray):
        raise TypeError("Input must be a numpy array")

    if qubo_matrix.shape[0] != qubo_matrix.shape[1]:
        raise ValueError("QUBO matrix must be square")

    linear = {}
    quadratic = {}
    size = qubo_matrix.shape[0]

    for i in range(size):
        # Linear terms from diagonal
        linear[i] = float(qubo_matrix[i, i])
        for j in range(i + 1, size):
            # Upper triangle only for symmetric matrix
            value = qubo_matrix[i, j]
            if value != 0.0:
                quadratic[(i, j)] = float(value)

    return linear, quadratic