# CUDA ML Kernels

Provides CUDA kernels for Flash Attention, fused LayerNorm and GELU, INT8 quantization, and tiled GEMM.

**Status:** Research code | **Stack:** CUDA, Python, Streamlit | **Run:** `streamlit run app.py`

[Capabilities](#core-capabilities) · [Quickstart](#quickstart) · [Benchmarks](#benchmarks-and-evaluation)

## The Problem

Transformer operations place heavy load on GPU memory and compute. This repo holds four custom CUDA kernels for attention, normalization with GELU, INT8 quantization, and matrix multiplication.

## Core Capabilities

### Flash Attention v2
Attention computed in blocks to limit memory traffic.

**What it does:**
* **Blocked computation**: computes attention in memory efficient blocks

### Fused LayerNorm + GELU
Two operations in one kernel.

**What it does:**
* **Fused pass**: normalizes activations and applies GELU in one pass

### INT8 quantization
Store weights in INT8 form.

**What it does:**
* **Conversion**: converts FP32 values to INT8
* **Scaling modes**: supports per tensor and per channel scaling

### Optimized GEMM
Hand tuned matrix multiplication.

**What it does:**
* **Shared memory tiling**: uses a shared memory blocking strategy

## Quickstart

```bash
git clone https://github.com/stack-overflow-survivor/cuda-ml-kernels.git
cd cuda-ml-kernels
pip install torch numpy pybind11
mkdir build && cd build
cmake ..
make -j$(nproc)
pip install ..
```

## Example

```python
import numpy as np
import cuda_ml_kernels_py as cuda

# Flash Attention
Q = np.random.randn(2, 512, 64).astype(np.float32)
K = np.random.randn(2, 512, 64).astype(np.float32)
V = np.random.randn(2, 512, 64).astype(np.float32)

output = cuda.flash_attention_forward(Q, K, V, scale=0.125)
# Output holds the attention result
```

## Benchmarks And Evaluation

No benchmark results are recorded in this repo. The test file is a placeholder, so speedup and memory claims from earlier drafts were removed until a recorded run is added.

## Why This Matters

* **Kernel coverage**: attention, fused normalization, quantization, and GEMM in one repo
* **Python bindings**: kernels are callable from Python through the binding layer

## API Reference

```python
# Flash Attention
output = cuda.flash_attention_forward(Q, K, V, scale=0.125)

# LayerNorm + GELU
output = cuda.layer_norm_gelu_forward(x, gamma, beta, eps=1e-6)

# Quantization
quantized, scales = cuda.quantize_int8(data, per_channel=False)

# GEMM
result = cuda.gemm_tiled(A, B, C, alpha=1.0, beta=0.0)
```

Built by Aravind Kumar. More systems at github.com/stack-overflow-survivor

Part of a public AI engineering portfolio covering serving, agents, retrieval, and evaluation.
