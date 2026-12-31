# PyTorch & Deep Learning Basics — Concept Notes (Week 1, Day 2)

These notes accompany [01_pytorch_basics.ipynb](../notebooks/01_pytorch_basics.ipynb) and [pytorch_basics.py](../src/pytorch_basics.py).

## 1. Tensors
- A **tensor** is PyTorch's multi-dimensional numerical array (similar to a NumPy array), which can also track gradients for learning and run on CPU or GPU.
- Key properties: `shape` (dimensions, e.g. `(batch_size, features)`), `dtype` (e.g. `torch.float32` for weights/inputs, `torch.long` for token IDs and class labels), and `device` (`cpu` or `cuda`).
- In SpeakEase AI, text tokens become integer ID tensors (`torch.long`) and model outputs are score tensors called **logits** (`torch.float32`).

## 2. Model Layers (`nn.Module`)
- Neural networks are built by subclassing `torch.nn.Module` and combining layers inside `__init__` and `forward`.
- A `nn.Linear(in_features, out_features)` layer performs a learned affine transform `y = xW^T + b`.
- Non-linear activation functions such as `ReLU` let stacked layers learn non-linear patterns instead of collapsing into a single linear equation.
- In Week 2, our next-word model will stack `nn.Embedding -> nn.LSTM -> nn.Linear`, while T5-Small uses stacked Transformer encoder–decoder layers.

## 3. Loss Function & Backpropagation
- A **loss function** measures how wrong the model's predictions are compared to the true target. For classification and next-word prediction, we use `nn.CrossEntropyLoss` (which expects raw logits and integer class indices).
- **Backpropagation** (`loss.backward()`) applies the chain rule automatically via PyTorch's autograd engine to compute the gradient of the loss with respect to every trainable parameter (`param.grad`).
- We always call `optimizer.zero_grad()` before each backward pass so gradients from the previous batch do not accumulate unintentionally.

## 4. Optimizer & Learning Rate
- An **optimizer** (e.g., `SGD` or `Adam`) updates parameters using their gradients: conceptually `param = param - lr * grad`.
- The **learning rate (`lr`)** controls step size:
  - Too small (e.g., `0.001` with basic SGD on a toy problem) → very slow convergence within a few epochs.
  - Well-tuned (e.g., `0.05`–`0.1` for simple SGD or `1e-3` for Adam) → smooth, steady loss decrease and good validation accuracy.
  - Too large (e.g., `1.0`+) → overshooting, unstable loss spikes, or failure to converge.
- Always compare learning rates on the **validation** split, never on the final test split.

## 5. Train vs. Validation vs. Test Splits
- **Train split (70%):** Used to update model weights via backpropagation and build vocabularies / n-gram counts / retrieval indexes.
- **Validation split (15%):** Used during development to choose hyperparameters (learning rate, epochs, model choice) and save the best checkpoint without overfitting blindly.
- **Test split (15%):** Held out and frozen until Week 4 final evaluation. We never tune models or inspect errors on the test split during development.
- **Grouped splitting (leakage prevention):** Because AAC Conversations has multiple turns per conversation and CommonGen has multiple target sentences per concept set, we group by `conversation_id` / `concept_set_idx` (and near-duplicate target text) **before** splitting so related examples never appear across two splits.
