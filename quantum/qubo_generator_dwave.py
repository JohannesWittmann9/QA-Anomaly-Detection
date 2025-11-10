import numpy as np


def qubo_generator_dwave(similarity_matrix, lam: float):
    """
    Generate linear and quadratic coefficients for QUBO based on similarity matrix and lambda.

    param similarity_matrix: np.Array
    param lam: sparsity-parameter λ
    return:
        linear (dict): Linear coefficients for dimod.
        quadratic (dict): Quadratic coefficients for dimod.
    """

    if similarity_matrix.shape[0] != similarity_matrix.shape[1]:
        raise ValueError('similarity_matrix must have shape (N, N)')

    n = similarity_matrix.shape[0]

    # calculate maximal size for normalisation
    degrees = np.sum(similarity_matrix, axis=1)
    max_degree = np.max(np.abs(degrees))

    linear = {}
    quadratic = {}

    for i in range(n):
        degree_i = np.sum(similarity_matrix[i, :])
        normalized_degree = degree_i / max_degree if max_degree != 0 else 0
        linear[i] = 2 * normalized_degree + lam

    for i in range(n):
        for j in range(i + 1, n):
            if similarity_matrix[i, j] != 0:
                quadratic[i, j] = -2 * similarity_matrix[i, j]

    return linear, quadratic
