import numpy as np

# Фиксируем seed для воспроизводимости
np.random.seed(42)

# 7-segment display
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

def prune(W, threshold_quantile):
    W_pruned = W.copy()
    threshold = np.quantile(np.abs(W), threshold_quantile)
    W_pruned[np.abs(W_pruned) < threshold] = 0.0
    return W_pruned

print("=" * 60)
print("Прунинг-эксперимент: выживаемость при удалении связей")
print("=" * 60)

for hidden_dim in [64, 256, 1024]:
    print(f"\n>>> Размер скрытого слоя: {hidden_dim}")
    W1, b1, W2, b2 = train_network(hidden_dim)
    
    # Базовая точность
    y_pred = evaluate(W1, b1, W2, b2)
    base_acc = accuracy(y_pred, y) * 100
    
    # Спарсность W1 и W2 до прунинга
    sp_w1 = np.mean(np.abs(W1) < np.mean(np.abs(W1)))
    sp_w2 = np.mean(np.abs(W2) < np.mean(np.abs(W2)))
    total_params_W1 = W1.size
    total_params_W2 = W2.size
    print(f"   Базовая точность: {base_acc:.1f}%")
    print(f"   Спарсность W1 (<mean): {sp_w1:.1%}, W2: {sp_w2:.1%}")
    print(f"   Всего параметров: W1={total_params_W1}, W2={total_params_W2}")
    print()
    print(f"   {'% обнулено':>12} | {'Accuracy':>10} | {'Потеря':>8} | {'W1 nonzero%':>12} | {'W2 nonzero%':>12}")
    print("   " + "-" * 68)
    
    for q in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
        W1p = prune(W1, q)
        W2p = prune(W2, q)
        y_pred = evaluate(W1p, b1, W2p, b2)
        acc = accuracy(y_pred, y) * 100
        loss = base_acc - acc
        w1_nz = np.mean(W1p != 0)
        w2_nz = np.mean(W2p != 0)
        marker = " <<<" if loss >= 10 else ""
        print(f"   {q*100:11.0f}% | {acc:9.1f}% | {loss:7.1f}% | {w1_nz:11.1%} | {w2_nz:11.1%}{marker}")
