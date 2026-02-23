import numpy as np

def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def scaled_dot_product_attention(Q, K, V):
    Q = np.asarray(Q, dtype=float)
    K = np.asarray(K, dtype=float)
    V = np.asarray(V, dtype=float)

    if Q.ndim != 2 or K.ndim != 2 or V.ndim != 2:
        raise ValueError("Q, K e V devem ser matrizes 2D.")

    n_q, d_k_q = Q.shape
    n_k, d_k_k = K.shape
    n_v, d_v = V.shape

    if d_k_q != d_k_k:
        raise ValueError(f"Dimensão d_k inconsistente: Q tem {d_k_q} e K tem {d_k_k}.")
    if n_k != n_v:
        raise ValueError(f"K e V devem ter o mesmo número de linhas: K={n_k}, V={n_v}.")

    d_k = d_k_q

    scores = Q @ K.T
    scaled_scores = scores / np.sqrt(d_k)
    weights = softmax(scaled_scores, axis=1)
    output = weights @ V

    return output, weights