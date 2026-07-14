import numpy as np

def train_network(X, y, hidden_dim, epochs=1500, lr=0.01):
    W1 = np.random.randn(7, hidden_dim) * 0.1
    b1 = np.zeros(hidden_dim)
    W2 = np.random.randn(hidden_dim, 10) * 0.1
    b2 = np.zeros(10)
    for i in range(epochs):
        z1 = X @ W1 + b1; a1 = np.maximum(0, z1)
        a2 = a1 @ W2 + b2
        # Softmax
        e = np.exp(a2 - np.max(a2, axis=1, keepdims=True))
        y_pred = e / np.sum(e, axis=1, keepdims=True)
        
        delta2 = y_pred - y
        dW2 = a1.T @ delta2
        delta1 = (delta2 @ W2.T) * (a1 > 0)
        dW1 = X.T @ delta1
        
        W1 -= lr * dW1; W2 -= lr * dW2
    return W1, b1, W2, b2

def evaluate(X, W1, b1, W2, b2):
    a1 = np.maximum(0, X @ W1 + b1)
    a2 = a1 @ W2 + b2
    e = np.exp(a2 - np.max(a2, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)

def accuracy(y_pred, y_true):
    return np.mean(np.argmax(y_pred, axis=1) == np.argmax(y_true, axis=1))
