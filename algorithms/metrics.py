import numpy as np

def euclidean(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.sqrt(np.sum((a - b) ** 2)))

def cosine(a, b):
    a, b = np.array(a), np.array(b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 1.0
    return float(1.0 - np.dot(a, b) / (na * nb))

def manhattan(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.sum(np.abs(a - b)))

def get_dist_fn(metric: str):
    if metric == "cosine":    return cosine
    if metric == "manhattan": return manhattan
    return euclidean
