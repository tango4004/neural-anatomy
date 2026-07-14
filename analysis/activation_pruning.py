import numpy as np

np.random.seed(42)

segments = {
    0: [1,1,1,1,1,1,0], 1: [0,1,1,0,0,0,0], 2: [1,1,0,1,1,0,1],
    3: [1,1,1,1,0,0,1], 4: [0,1,1,0,0,1,1], 5: [1,0,1,1,0,1,1],
    6: [1,0,1,1,1,1,1], 7: [1,1,1,0,0,0,0], 8: [1,1,1,1,1,1,1],
    9: [1,1,1,1,0,1,1]
}
X = np.array([segments[i] for i in range(10)])
y = np.eye(10)[np.arange(10)]

def relu(x): return np.maximum(0, x)
def softmax(a):
    e = np.exp(a - np.max(a, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)
def accuracy(y_pred, y_true):
    return np.mean(np.argmax(y_pred, axis=1) == np.argmax(y_true, axis=1))

def train_network(hidden_dim, epochs=1500, lr=0.01):
    W1 = np.random.randn(7, hidden_dim) * 0.1
    b1 = np.zeros(hidden_dim)
    W2 = np.random.randn(hidden_dim, 10) * 0.1
    b2 = np.zeros(10)
    for i in range(epochs):
        z1 = X @ W1 + b1; a1 = relu(z1)
        a2 = a1 @ W2 + b2; y_pred = softmax(a2)
        delta2 = y_pred - y
        dW2 = a1.T @ delta2
        delta1 = (delta2 @ W2.T) * (a1 > 0)
        dW1 = X.T @ delta1
        W1 -= lr * dW1; W2 -= lr * dW2
    return W1, b1, W2, b2

def evaluate(W1, b1, W2, b2):
    z1 = X @ W1 + b1; a1 = relu(z1)
    a2 = a1 @ W2 + b2; return softmax(a2)

def get_intermediate(W1, b1):
    """Записываем pre-activation z1 для каждого из 10 инференсов."""
    return X @ W1 + b1  # shape: (10, hidden_dim)

print("=" * 70)
print("ACTIVATION PRUNING vs MAGNITUDE PRUNING")
print("=" * 70)

for hidden_dim in [64, 256, 1024]:
    print(f"\n>>> Size: {hidden_dim} nodes <<<")
    W1, b1, W2, b2 = train_network(hidden_dim)
    y_pred = evaluate(W1, b1, W2, b2)
    base_acc = accuracy(y_pred, y) * 100
    
    # === Activation-based analysis ===
    # z1: pre-activation of hidden layer for each of 10 test inputs
    z1 = get_intermediate(W1, b1)  # (10, hidden_dim)
    # "activation flag" per neuron per test: did it fire (z > 0)?
    fired = (z1 > 0).astype(int)    # (10, hidden_dim)
    fire_count = fired.sum(axis=0)  # (hidden_dim,) — how many of 10 tests each neuron fired on
    
    fire_0 = int((fire_count == 0).sum())
    fire_1 = int((fire_count == 1).sum())
    fire_2 = int((fire_count == 2).sum())
    fire_many = int((fire_count >= 3).sum())
    print(f"Baseline ACC: {base_acc:.1f}%")
    print(f"Activation profile (for {X.shape[0]} tests):")
    print(f"  Fired 0 times (dead):  {fire_0:4d} ({fire_0/hidden_dim:.1%})")
    print(f"  Fired 1 time only:     {fire_1:4d} ({fire_1/hidden_dim:.1%})")
    print(f"  Fired 2 times:         {fire_2:4d} ({fire_2/hidden_dim:.1%})")
    print(f"  Fired 3+ times:        {fire_many:4d} ({fire_many/hidden_dim:.1%})")
    
    # === Activation-guided pruning: drop neurons fired <= threshold times ===
    print(f"\n--- Activation pruning (drop hidden neuron if fired <= K times on full hidden neuron pruning): ")
    for K in [0, 1, 2, 3, 4]:
        mask = fire_count > K
        W1p = W1.copy(); W1p[:, ~mask] = 0
        b1p = b1.copy(); b1p[~mask] = 0
        W2p = W2.copy(); W2p[~mask, :] = 0
        # Count sparsity (fraction of zeros)
        sp_w1 = np.mean(W1p == 0)
        sp_w2 = np.mean(W2p == 0)
        y_pred = evaluate(W1p, b1p, W2p, b2)
        acc = accuracy(y_pred, y) * 100
        alive = int(mask.sum())
        print(f"  K={K}: drop ≤{K}-fire neurons | alive={alive:4d}/{hidden_dim} | "
              f"ACC={acc:5.1f}% | W1-zero={sp_w1:.1%} | W2-zero={sp_w2:.1%}")
    
    # === Compare with magnitude pruning (by hidden-neuron norm) ===
    print(f"\n--- Magnitude pruning (rank hidden neurons by L2 norm of all weights):")
    neuron_norms = np.sqrt((W1**2).sum(axis=0) + (W2**2).sum(axis=1))  # (hidden_dim,)
    for drop_pct in [0.5, 0.7, 0.8, 0.9]:
        # drop neurons with smallest norm (analogous of weight-level magnitude pruning, but at neuron level)
        k = int(hidden_dim * drop_pct)
        rank = np.argsort(neuron_norms)
        mask = np.ones(hidden_dim, dtype=bool)
        mask[rank[:k]] = False
        W1p = W1.copy(); W1p[:, ~mask] = 0
        b1p = b1.copy(); b1p[~mask] = 0
        W2p = W2.copy(); W2p[~mask, :] = 0
        y_pred = evaluate(W1p, b1p, W2p, b2)
        acc = accuracy(y_pred, y) * 100
        print(f"  drop {drop_pct:.0%} weakest neurons | alive={mask.sum():4d}/{hidden_dim} | ACC={acc:5.1f}%")

