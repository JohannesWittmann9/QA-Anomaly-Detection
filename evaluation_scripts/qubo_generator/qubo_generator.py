import numpy as np


def qubo_generator(lam, similarity_matrix):
    print("Generating QUBO Matrix...")
    n = similarity_matrix.shape[0]

    # calculate maximal size for normalisation
    degrees = np.sum(similarity_matrix, axis=1)
    max_degree = np.max(np.abs(degrees))

    #create QUBO-Matrix
    Q = {}

    for i in range(n):
        degree_i = np.sum(similarity_matrix[i, :])
        normalized_degree = degree_i / max_degree if max_degree != 0 else 0
        Q[(i, i)] = 2 * normalized_degree + lam

        for j in range(i + 1, n):
            if similarity_matrix[i, j] != 0:
                Q[(i, j)] = -2 * similarity_matrix[i, j]  #Similar pairs should be the same

    return Q