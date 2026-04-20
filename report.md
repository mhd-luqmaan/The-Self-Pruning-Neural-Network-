# Self-Pruning Neural Network — Case Study Report

## 1. Why Does an L1 Penalty on Sigmoid Gates Encourage Sparsity?

The total training loss is:

```
Total Loss = CrossEntropyLoss + lambda_eff * SparsityLoss
SparsityLoss = MEAN( sigmoid(gate_scores) )  -- normalised L1
```

### Why L1 (not L2)?

| Regularizer | Gradient near zero | Drives values to **exactly** zero? |
|-------------|--------------------|---------------------------------|
| **L2** (sum of squares) | Shrinks to zero (gradient vanishes) | ❌ Only asymptotically |
| **L1** (sum of absolutes) | **Constant magnitude** | ✅ Yes — creates exact zeros |

The gradient of `sigmoid(s)` w.r.t. `s` is `sigmoid(s)*(1-sigmoid(s))`, which gives a *constant-magnitude push* on each gate score. For **unimportant weights** the CE loss provides no counter-gradient, so the L1 push accumulates epoch after epoch, driving `gate_score -> -inf` and `sigmoid -> 0` (connection pruned). For **important weights** the CE gradient wins the tug-of-war and keeps the gate open.

### Why MEAN normalization?

With `fc1` having 3,072 × 256 = 786,432 gates, the raw `sum` at init is ~747,000. Even `lambda=0.0001` gives a penalty ≈ 74.7, which is 40× larger than CE (~1.8) — crushing all gates with no room for classification. Dividing by total gate count gives a value in (0, 1), directly comparable to CE, making `lambda` interpretable as a trade-off weight.

### The result: bimodal gate distribution

The L1 constant-push vs. CE counter-gradient competition produces:
- A **large spike at 0** — pruned connections the network deems unnecessary
- A **cluster near 1** — surviving connections essential for classification

## 2. Architecture & Training Setup

```
Input (3 x 32 x 32 = 3072 features)
   PrunableLinear(3072, 256) -> BatchNorm1d -> ReLU -> Dropout(0.2)
   PrunableLinear( 256, 128) -> BatchNorm1d -> ReLU -> Dropout(0.2)
   PrunableLinear( 128,  64) -> BatchNorm1d -> ReLU -> Dropout(0.2)
   PrunableLinear(  64,  10)  [logits]
```

| Hyperparameter | Value |
|----------------|-------|
| Optimizer      | Adam  |
| Base LR        | 5e-3  |
| Gate LR        | 1.5e-2 (3x base) |
| LR Schedule    | Cosine Annealing  |
| Epochs         | 20 (5-epoch lambda warmup) |
| Batch Size     | 128   |
| Gate Init      | sigmoid(3.0) ≈ 0.95 (fully open) |
| Pruning Threshold | 0.01 |
| Data Aug.      | RandomCrop(32,p=4), HFlip |

## 3. Experimental Results

| Lambda (λ) | Test Accuracy (%) | Sparsity (%) | Interpretation |
|:----------:|:-----------------:|:------------:|:---------------|
| 1.0 | 63.58 | 45.3 | Moderate pruning — clear sparsity-accuracy trade-off |
| 5.0 | 62.56 | 80.5 | Aggressive pruning — high sparsity, small accuracy drop |
| 10.0 | 62.98 | 88.3 | Aggressive pruning — high sparsity, small accuracy drop |

## 4. Gate Value Distribution (Best Model)

Best model: lambda = 1.0 (Acc=63.58%, Sparsity=45.3%)

The histogram confirms the bimodal distribution:
- **Spike at 0**: pruned, unimportant connections
- **Cluster near 1**: surviving connections

![Gate Distribution](D:\Projects\SelfPruningNN\results\best_model_gate_distribution.png)

## 5. Sparsity vs. Accuracy Trade-off

![Sparsity vs Accuracy](D:\Projects\SelfPruningNN\results\sparsity_accuracy_tradeoff.png)

## 6. Training History

![Training History](D:\Projects\SelfPruningNN\results\training_history.png)

## 7. Per-Layer Sparsity

| Lambda | fc1 | fc2 | fc3 | fc4 |
|:------:|:---:|:---:|:---:|:---:|
| 1.0 | 52.1% | 10.7% | 0.0% | 0.0% |
| 5.0 | 85.5% | 58.8% | 15.7% | 0.0% |
| 10.0 | 91.7% | 74.5% | 36.3% | 0.0% |

> **Pattern:** Earlier layers (fc1) are pruned more aggressively because they process raw pixels which contain significant redundancy. Later, more compact layers retain more connections.
