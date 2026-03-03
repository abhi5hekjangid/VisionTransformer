# Vision Transformer (ViT) from Scratch 🔬

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-97.96%25-brightgreen)]()
[![Paper](https://img.shields.io/badge/Paper-An%20Image%20is%20Worth%2016x16%20Words-b31b1b?logo=arxiv)](https://arxiv.org/abs/2010.11929)

A clean PyTorch implementation of the Vision Transformer (ViT) applied to image classification, achieving **97.96% test accuracy**.

---

## 📄 Paper

> **An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale**  
> Dosovitskiy et al., 2020  
> 🔗 https://arxiv.org/abs/2010.11929

---

## 🧠 What We Did

We implemented ViT from scratch in PyTorch, faithfully following the original paper:

- **Patch Embeddings** — images are split into fixed-size patches and linearly projected into an embedding space
- **CLS Token** — a learnable classification token is prepended to the patch sequence
- **Positional Embeddings** — learnable 1D positional encodings are added to retain spatial information
- **Transformer Encoder** — stacked encoder blocks, each with Multi-Head Attention (MHA) + LayerNorm + MLP + residual connections
- **MLP Head** — the final CLS token representation is passed through an MLP for classification

---

## 🏗️ Architecture

```
Input Image
    │
    ▼
Patch Embeddings        # Split image into patches → linear projection
    │
    ▼
[CLS] + Patches         # Prepend learnable class token
    │
    ▼
+ Positional Embeddings # Add learnable positional encodings
    │
    ▼
Transformer Encoder × N # LayerNorm → MHA → residual
    │                    # LayerNorm → MLP → residual
    ▼
CLS Token Output
    │
    ▼
MLP Head → Predictions
```

---

## 📊 Results

| Model | Test Accuracy |
|-------|--------------|
| ViT (from scratch) | **97.96%** |

---

## 📚 References

- Dosovitskiy et al., [*An Image is Worth 16x16 Words*](https://arxiv.org/abs/2010.11929), ICLR 2021
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
