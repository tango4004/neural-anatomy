import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

# 1. Setup training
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

# Train network
np.random.seed(42)
W1 = np.random.randn(7, 64) * 0.1
b1 = np.zeros(64)
W2 = np.random.randn(64, 10) * 0.1
b2 = np.zeros(10)
for i in range(1500):
    z1 = X @ W1 + b1; a1 = relu(z1)
    a2 = a1 @ W2 + b2; y_pred = softmax(a2)
    delta2 = y_pred - y
    dW2 = a1.T @ delta2
    delta1 = (delta2 @ W2.T) * (a1 > 0)
    dW1 = X.T @ delta1
    W1 -= 0.01 * dW1; W2 -= 0.01 * dW2

# Get activity
z1 = X @ W1 + b1
fire_count = (z1 > 0).astype(int).sum(axis=0)
node_categories = []
for i in range(64):
    if fire_count[i] == 0: node_categories.append('dead')
    elif fire_count[i] <= 2: node_categories.append('sleeping')
    else: node_categories.append('skeleton')

# Build Graph
G = nx.DiGraph()
for i in range(7): G.add_node(f"in_{i}")
for i in range(64): G.add_node(f"h_{i}")
for i in range(10): G.add_node(f"out_{i}")

threshold_W1 = np.percentile(np.abs(W1), 60)
threshold_W2 = np.percentile(np.abs(W2), 60)

for i in range(7):
    for j in range(64):
        if abs(W1[i, j]) > threshold_W1:
            G.add_edge(f"in_{i}", f"h_{j}")

for i in range(64):
    for j in range(10):
        if abs(W2[i, j]) > threshold_W2:
            G.add_edge(f"h_{i}", f"out_{j}")

# Plot
plt.figure(figsize=(10, 8))
pos = {}
for i in range(7): pos[f"in_{i}"] = np.array([0, i*10/7])
for i in range(64): pos[f"h_{i}"] = np.array([1, i*64/64])
for i in range(10): pos[f"out_{i}"] = np.array([2, i*64/10])

colors = {'dead': 'red', 'sleeping': 'orange', 'skeleton': 'green'}
node_color = []
for n in G.nodes():
    if n.startswith('in') or n.startswith('out'): node_color.append('blue')
    else:
        idx = int(n.split('_')[1])
        node_color.append(colors[node_categories[idx]])

nx.draw_networkx_nodes(G, pos, node_size=50, node_color=node_color)
nx.draw_networkx_edges(G, pos, alpha=0.1)
plt.title("64-Node Network: Skeleton(Green), Sleeping(Orange), Dead(Red)")
plt.savefig("mlp_graph.png")
print("Visualized graph saved to mlp_graph.png")
