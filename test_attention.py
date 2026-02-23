import numpy as np
from attention import scaled_dot_product_attention

np.random.seed(42)

Q = np.array([[1, 0],
              [0, 1]], dtype=float)

K = np.array([[1, 0],
              [0, 1]], dtype=float)

V = np.array([[10, 0],
              [0, 20]], dtype=float)

out, w = scaled_dot_product_attention(Q, K, V)

print("Teste fixo")
print("Q:\n", Q)
print("K:\n", K)
print("V:\n", V)
print("Pesos:\n", w)
print("Output:\n", out)
print("Soma por linha:", w.sum(axis=1))
print()

assert np.allclose(w.sum(axis=1), 1.0)
assert out.shape == (Q.shape[0], V.shape[1])

for i in range(5):
    n_q = np.random.randint(1, 6)
    n_k = np.random.randint(1, 6)
    d_k = np.random.randint(1, 6)
    d_v = np.random.randint(1, 6)

    Q = np.random.randn(n_q, d_k)
    K = np.random.randn(n_k, d_k)
    V = np.random.randn(n_k, d_v)

    out, w = scaled_dot_product_attention(Q, K, V)

    print(f"Teste random {i+1}")
    print("Q:\n", Q)
    print("K:\n", K)
    print("V:\n", V)
    print("Pesos:\n", w)
    print("Output:\n", out)
    print("Soma por linha:", w.sum(axis=1))
    print("Shapes -> w:", w.shape, "out:", out.shape)
    print()

    assert w.shape == (n_q, n_k)
    assert out.shape == (n_q, d_v)
    assert np.allclose(w.sum(axis=1), 1.0)

print("Todos os testes passaram.")