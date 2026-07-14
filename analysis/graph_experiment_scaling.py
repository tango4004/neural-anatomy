import numpy as np

# 7-segment display logic
segments = {
    0: [1, 1, 1, 1, 1, 1, 0],
    1: [0, 1, 1, 0, 0, 0, 0],
    2: [1, 1, 0, 1, 1, 0, 1],
    3: [1, 1, 1, 1, 0, 0, 1],
    4: [0, 1, 1, 0, 0, 1, 1],
    5: [1, 0, 1, 1, 0, 1, 1],
    6: [1, 0, 1, 1, 1, 1, 1],
    7: [1, 1, 1, 0, 0, 0, 0],
    8: [1, 1, 1, 1, 1, 1, 1],
    9: [1, 1, 1, 1, 0, 1, 1]
}

X = np.array([segments[i] for i in range(10)])
y = np.eye(10)[np.arange(10)]

def relu(x): return np.maximum(0, x)

results = {}

for hidden_dim in [64, 256, 1024]:
    # Weights initialization
    W1 = np.random.randn(7, hidden_dim) * 0.1
    b1 = np.zeros(hidden_dim)
    W2 = np.random.randn(hidden_dim, 10) * 0.1
    b2 = np.zeros(10)

    # Train
    for i in range(1000):
        z1 = X @ W1 + b1
        a1 = relu(z1)
        a2 = a1 @ W2 + b2
        y_pred = np.exp(a2) / np.sum(np.exp(a2), axis=1, keepdims=True)
        
        delta2 = y_pred - y
        dW2 = a1.T @ delta2
        delta1 = (delta2 @ W2.T) * (a1 > 0)
        dW1 = X.T @ delta1
        
        W1 -= 0.01 * dW1
        W2 -= 0.01 * dW2

    # Sparsity analysis (W1 layer)
    threshold = np.mean(np.abs(W1))
    sparsity = np.mean(np.abs(W1) < threshold)
    results[hidden_dim] = sparsity
    print(f"Dim {hidden_dim}: Sparsity = {sparsity:.4f}")

print("Final Results:", results)
