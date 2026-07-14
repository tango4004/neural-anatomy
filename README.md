# Neural Anatomy: Structural Pruning Hypothesis

This repository contains tools to explore the **"Pruning Hypothesis"** in neural networks. 

Our hypothesis: Neural networks behave like signed graphs where "hallucinations" (or reasoning failures) are caused by broken paths within a sparse signaling graph. By examining the pruning phase of a standard Multilayer Perceptron (MLP) on a 7-segment indicator task, we identify three distinct node types: **Skeleton** (vital), **Sleeping** (potential/edge case reserve), and **Dead** (structural noise).

## Conceptual Challenges
- **The Bit-Plane Hypothesis:** FP32 weights are not unitary atoms; they decompose into 32 bit-planes. Are some bit-planes more "skeleton" than others? Can we construct a graph over bit-planes to identify which precision levels actually carry the inference signal and prune the unused ones? This could be the ultimate frontier of model compression.

## Findings
- **Emergent Sparsity:** Even a tiny 7→64 MLP autonomously prunes itself. 60-65% of connections fall below mean activity, forming a "signaling skeleton".
- **Phase Transition:** Magnitude pruning beyond 90% leads to a sudden accuracy collapse, corresponding to a structural breakdown of the "Skeleton" graph.
- **Dead Neurons:** Approx. 20-25% of neurons are structurally dead (never activate), acting as noise that can be safely pruned to halve memory usage without loss of quality.

## Repository Structure

```
├── src/            # Core training logic & utility functions
├── analysis/       # Sparsity & Pruning experiments
└── visuals/        # Graph visualization tools
```

## Quick Start

1. Install dependencies:
   ```bash
   pip install numpy matplotlib networkx
   ```
2. Run sparsity analysis:
   ```bash
   python3 analysis/graph_experiment_scaling.py
   ```
3. Generate visualization:
   ```bash
   python3 visuals/gen_graph.py
   ```

## License
MIT License. Feel free to fork and extend.
