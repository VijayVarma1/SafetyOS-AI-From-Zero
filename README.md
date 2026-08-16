# SafetyOS AI From Zero

A from-first-principles implementation of a small language-model stack for SafetyOS.

This repository is intentionally built without relying on a pretrained language model for its core learning stack. It implements the main path from tensors and automatic differentiation through Transformer components, training, checkpointing, and autoregressive generation.

> **Status: v0.1.0 — Zero-to-Transformer foundation complete**

## What is implemented

- Tensor engine and automatic differentiation
- Scalar, vector, and matrix math utilities
- Neural-network module/parameter system
- Batched tensor operations
- Batched matrix multiplication and gradients
- Batched Linear layer
- LayerNorm with numerical-gradient validation
- Scaled dot-product attention
- Causal masking
- Multi-head attention
- Transformer block
- Byte-level UTF-8 tokenizer
- BPE tokenizer experiments
- Language model
- Cross-entropy loss for 2D and 3D logits
- Adam optimizer
- Text dataset and training loop
- Checkpoint save/load
- Autoregressive token generation
- End-to-end training → checkpoint → reload → generation tests

## Architecture

```text
Text / Safety Corpus
        │
        ▼
   Tokenizer
        │
        ▼
    Token IDs
        │
        ▼
  Language Model
        │
        ├── Token Embeddings
        ├── Position Embeddings
        ├── Transformer Blocks
        │     ├── Multi-Head Attention
        │     ├── Causal Mask
        │     ├── LayerNorm
        │     └── MLP
        ├── Final LayerNorm
        └── LM Head
        │
        ▼
      Logits
        │
        ▼
  Cross-Entropy Loss
        │
        ▼
    Autograd
        │
        ▼
      Adam
        │
        ▼
     Training
        │
        ▼
   Checkpoint
        │
        ▼
      Reload
        │
        ▼
 Autoregressive Generation
        │
        ▼
   Tokenizer Decode
        │
        ▼
      Text
```

## Project structure

```text
SafetyOS-AI-From-Zero/
│
├── tensor/              # Tensor data structure and autograd
├── math_engine/         # Scalar/vector/matrix math utilities
├── nn/                  # Modules, layers, loss, optimizer
├── transformer/         # Transformer/attention implementation
├── transformer_block/   # Transformer block implementation
├── language_model/      # Causal language model
├── tokenizer/           # Byte tokenizer and BPE experiments
├── training/            # Dataset, batching, trainer, checkpoints
├── tests/               # Unit, gradient, integration and generation tests
│
├── config.py
├── generation.py
├── train_and_generate.py
├── safetyos_zero_model.json
├── DESIGN_RULES.md
└── README.md
```

## Verified foundation

The v0.1.0 implementation has been exercised through progressively stronger tests covering:

```text
Math                         PASS
Tensor + Autograd            PASS
Neural Network layers        PASS
Transformer                  PASS
BPE tokenizer                PASS
BPE → model → backward       PASS
Batch loader                 PASS
Batched matmul               PASS
Batched matmul gradients     PASS
Batched Linear               PASS
Batched Linear gradients     PASS
LayerNorm                    PASS
Attention                    PASS
Transformer block            PASS
Language model               PASS
Cross entropy                PASS
Training                     PASS
Overfit test                 PASS
Checkpoint save/load         PASS
End-to-end pipeline          PASS
SafetyOS generation         PASS
```

## End-to-end result

The complete integration path has been verified as:

```text
Tokenizer
   ↓
TextDataset
   ↓
LanguageModel
   ↓
CrossEntropy
   ↓
Backward
   ↓
Adam
   ↓
Training
   ↓
Checkpoint
   ↓
Reload
   ↓
Autoregressive generation
   ↓
Tokenizer.decode()
```

A verified end-to-end run reduced training loss from approximately **5.47 to 3.47**, successfully saved and reloaded the model, and completed autoregressive generation.

The dedicated SafetyOS generation test also reduced loss from approximately **5.69 to 2.66** and completed text generation successfully.

## Run the tests

Use Python 3.10 with the project virtual environment.

Activate the environment in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Run individual tests:

```powershell
python -m tests.test_math
python -m tests.test_tensor
python -m tests.test_nn
python -m tests.test_transformer
python -m tests.test_bpe
python -m tests.test_batch
python -m tests.test_batch_tensor
python -m tests.test_batch_linear
python -m tests.test_layernorm
python -m tests.test_attention
python -m tests.test_transformer_block
python -m tests.test_language_model
python -m tests.test_loss
python -m tests.test_training
python -m tests.test_checkpoint
```

Run the complete integration test:

```powershell
python -m tests.test_end_to_end
```

Run the SafetyOS generation pipeline:

```powershell
python -m tests.test_safetyos_generation
```

Expected final marker:

```text
SAFETYOS GENERATION PIPELINE PASSED
```

## Current tokenizer

The primary runtime tokenizer is deterministic byte-level UTF-8 tokenization:

```text
0–255  raw byte tokens
256     BOS
257     EOS
258     PAD
```

This avoids external vocabulary assets and makes the initial training/inference path reproducible.

BPE implementations and training tests are also included as part of the tokenizer development path.

## Important limitation

v0.1.0 is a **working from-zero research/engineering foundation**, not a production-scale language model.

The current model is deliberately small and the demonstrated corpus is tiny. Therefore generated text is not expected to have production-quality language capability. The passing generation tests establish that the complete computational path works; they do not claim that the model has learned broad language or domain expertise.

The next stage is scaling the training system and preparing a properly governed SafetyOS corpus rather than treating the current tiny model as a production assistant.

## SafetyOS direction

The long-term objective is to evolve this foundation toward a domain-specific SafetyOS intelligence stack with controlled training data, evaluation, governance, and specialized safety capabilities.

Potential future layers include:

- Larger and better-curated training corpora
- More capable tokenizer/training pipeline
- Larger Transformer configurations
- Evaluation datasets and regression benchmarks
- Safety-domain instruction tuning
- Retrieval and knowledge integration
- Specialized SafetyOS agents
- Model/version governance
- Reproducible training configurations

These are roadmap items, not claims that they are already implemented in v0.1.0.

## Release

Current release:

```text
v0.1.0-zero-to-transformer
```

This tag represents the clean, verified zero-to-transformer foundation.

## Design principle

The project follows a simple rule:

> Build the intelligence stack from understandable primitives, verify every layer independently, then integrate upward.

The repository therefore treats passing tests and reproducible engineering milestones as first-class artifacts.
