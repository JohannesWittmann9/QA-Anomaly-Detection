import numpy as np

USE_THRESHOLD = False

#Calculate cosine similarity as base
def calculate_cosine_sim(vectors):
    norms = np.linalg.norm(vectors, axis=1)
    sim_matrix = vectors @ vectors.T / (norms[:, None] * norms[None, :])
    sim_matrix = np.nan_to_num(sim_matrix)# replaces possible NaNs with 0
    #return np.clip(sim_matrix, -1.0, 1.0)
    return sim_matrix

def similarity_matrix_generator(file_path, data=None, threshold=False):
    """

    :param file_path: The path to the data preprocessed file
    :param data:
    :param threshold:
    :return: similarity matrix
    """
    print("Generating similarity matrix...")
    if data is None:
        data = np.load(file_path)
    #feature_vectors = np.load(file_path)
    print("Data shape:", data.shape)
    feature_vectors = data[:, :-2]  # remove anomaly labels and machine ids

    similarity_matrix = calculate_cosine_sim(feature_vectors)

    if threshold:
        print("Soft threshold activated: Set |similarity| < 0.05 → 0")
        W = similarity_matrix.copy()
        W[np.abs(W) < 0.05] = 0
        return W
    else:
        print("No Threshold activated")
        W = similarity_matrix.copy()
        return W
