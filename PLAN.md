Building a proof of concept (PoC) for **Project Titanium** (formerly *SynapseEdge*) using **Gemma 3 270M** is a highly viable strategy. Gemma 3’s compact architectural footprint is perfect for Google Colab testing, allowing you to manipulate hidden states and run localized optimization passes without instantly running into Out-Of-Memory (OOM) errors.

Choosing **JAX** for this implementation gives you a massive advantage over PyTorch. Because JAX treats code as pure functional transformations, implementing an intra-forward Test-Time Training (TTT) gradient loop becomes a clean exercise in using `jax.grad` or `jax.vjp` inside a stateful function, bypassing the messy graph-mutation hacks required in PyTorch.

Here is the architectural analysis and engineering execution plan to construct the Titanium PoC layer over Gemma 3 270M.

---

## 1. Architectural Blueprint: Fusing Gemma 3 with MAL

Instead of modifying Gemma 3's core pre-trained self-attention weights, you will inject Titanium as an interleaved **Memory as a Layer (MAL)** module.

```
[Input Tokens] 
      │
      ▼
┌────────────────────────────────────────────────────────┐
│               Memory as a Layer (MAL)                  │
│                                                        │
│  1. Checkpoint Queue ──► Fetch Historical States       │
│                                                        │
│  2. Dual-MLP Block                                     │
│     ├── Persistent MLP (Frozen Base Weights)           │
│     └── Dynamic MLP    (Updated via Online TTT Loop)   │
└────────────────────────────────────────────────────────┘
      │
      ▼
┌────────────────────────────────────────────────────────┐
│             Standard Gemma 3 Attention Block           │
└────────────────────────────────────────────────────────┘

```

### Core Execution Mechanics:

* **The Checkpoint Queue:** As sequence segments $S^{(1)}, S^{(2)}, \dots, S^{(N)}$ flow through the network, you cache the compressed hidden states at the end of each segment block.
* **The Dual-MLP Layer:** Inside the MAL block, your tensor passes through two parallel tracks:
1. *Persistent MLP:* Initialized from a dense layer of Gemma 3 to preserve structural language baseline data.
2. *Dynamic MLP:* A lightweight track initialized with fast-weight parameters designed for rapid adjustment.


* **The TTT Routing & Surprise Engine:** For every forward step, a "surprise metric" is evaluated based on the loss gradient relative to the expected next-token state. If the signal is anomalous (e.g., custom coding style or unfamiliar utility API classes), JAX computes an explicit, localized weight update on the *Dynamic MLP* parameters.

---

## 2. Why JAX Dominates This Implementation

Implementing Test-Time Training in traditional frameworks requires freezing models, creating secondary backward graphs, and managing separate optimization states mid-forward pass. JAX naturally simplifies this via functional purity:

* **`jax.lax.scan` for Linear Recurrence:** You can represent the continuous passage of tokens through your hidden-state cache segments using `lax.scan`. It compiles the sequential inner-loop mutations into a highly optimized, single XLA primitive.
* **Pure Functional TTT:** The Dynamic MLP's inner-loop update rule can be cleanly written as a function:

$$\theta_{\text{dynamic}}^{t+1} = \theta_{\text{dynamic}}^{t} - \eta \nabla \mathcal{L}(\theta_{\text{dynamic}}^{t})$$



Because JAX transformations compose freely, you can differentiate through this local update function inside the global loss function during the initial adapter alignment phase without breaking code execution.

---

## 3. Step-by-Step PoC Execution Plan

### Phase 1: Environment Setup & State Extraction

1. Load `gemma-3-270m` using the native JAX/Flax implementation (`gemma` repo or `transformers` Flax variant).
2. Write a hook function to intercept the hidden activations ($X$) right before they enter a mid-level transformer block (e.g., Layer 6 or 12).

### Phase 2: Building the MAL Component

1. Implement a custom Flax `nn.Module` for the **Memory as a Layer** block.
2. Integrate **Sparse Selective Caching (SSC)**:
* Create a flat array of fixed-size slots to store historical hidden state checkpoints.
* Write a top-$k$ dot-product routing circuit that compares the current query token activation against mean-pooled cached states to selectively pull only the most relevant logical code contexts.



### Phase 3: The Local TTT Step

1. Implement a localized objective function inside the layer (e.g., an associative $L_2$ regression matching keys to values or an attentional bias rule).
2. Use a fast optimization algorithm (like a basic step-down gradient descent or a lightweight loop mimicking a Muon/LoRA layer) to adjust the Dynamic MLP track variables on the fly.

---

## 4. Evaluation Strategy (Base vs. Titanium)

To prove Project Titanium is effective at continuous local context without structural degradation, the PoC must track performance along four vectors:

| Metric | Testing Method | Success Criteria |
| --- | --- | --- |
| **Context Length Extrapolation** | Synthetic Multi-Query Associative Recall (MQAR) and Passkey Retrieval tasks up to 16K/32K context boundaries. | Base Gemma 3 270M will degrade exponentially; Titanium must maintain a stable accuracy curve. |
| **Retrieval Resolution** | A custom "Needle-In-A-Haystack" (NIAH) test utilizing a specific code utility pattern hidden inside unrelated document files. | The SSC router successfully pulls the specific hidden representation without loading irrelevant segments. |
| **Adaptability Speed** | Feed the model a document defining a completely mock programming language syntax and immediately query it for generation. | The TTT surprise circuit triggers fast gradient shifts, showing valid syntax completion inside the same session. |
| **Memory/Compute Overhead** | Tracking step times via `jax.block_until_ready()` and checking memory usage during the forward pass. | Throughput scales linearly $\mathcal{O}(NL)$ rather than quadratically $\mathcal{O}(L^2)$, staying securely within Colab's RAM limits. |

---

## 5. Potential Friction Points to Monitor

* **The TTT Compute Loop:** Even with JAX compilation, running explicit gradient calls *inside* every single sequence chunk forward pass can introduce latency. You may want to restrict the TTT update to run once every $B$ tokens (chunk-based updates) rather than per-token to avoid slowing down inference.
* **Gradient Explosion:** Since the Dynamic MLP undergoes continuous localized training updates, ensure a localized weight decay parameter is factored into the update loop to keep the fast parameters from drifting into NaN boundaries.

Would you like to start by sketching out the core JAX module architecture for the `SparseSelectiveCache` layer, or should we design the synthetic code retrieval task first to set up our evaluation baseline?