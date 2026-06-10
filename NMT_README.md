# Neural Machine Translation — French → English (Seq2Seq)

Two sequence-to-sequence architectures for French→English translation,
both implemented from scratch in PyTorch.

| Architecture | Key Detail |
|---|---|
| Transformer encoder-decoder | Custom multi-head attention — no `nn.MultiheadAttention` |
| Bi-LSTM + Bahdanau attention | Bidirectional encoder, additive attention, unidirectional decoder |

Both models use **beam search decoding** and are evaluated with **corpus-level BLEU scores**.

---

## Architectures

### Part 1 — Transformer (from scratch)

- Custom `TransformerEmbedding`: learned token + positional embeddings (no sinusoidal)
- Vectorized multi-head attention — no `nn.MultiheadAttention` or `scaled_dot_product_attention`
- Causal masking in decoder self-attention
- Padding mask in encoder and cross-attention
- Weight tying between decoder input embeddings and output projection
- 3 encoder layers · 3 decoder layers · 4 attention heads · hidden size 32

### Part 2 — Bi-LSTM + Additive Attention (from scratch)

- Bidirectional LSTM encoder: concatenates forward and backward hidden states
- Decoder initialized from encoder final states via learned linear projection
- Additive (Bahdanau) attention: `e_{t,i} = v^T tanh(W_a * s_{t-1} + U_a * h_i)`
- Unidirectional LSTM decoder with context vector concatenated at each step
- Hidden size 512 · embed size 256 · 2 layers

### Beam Search

- Implemented from scratch for both architectures
- Length penalty applied
- Configurable beam size (default: 4)

---

## Results

| Model | Test BLEU | Best Val Loss |
|---|---|---|
| Transformer | 29.98 | 2.6430 (epoch 10) |
| Bi-LSTM + Attention | **48.09** | 2.1219 (epoch 9) |

> The LSTM outperforms the Transformer due to model size asymmetry —
> the Transformer uses hidden size 32 (assignment constraint) while the LSTM
> uses hidden size 512, giving it significantly more capacity on this dataset.
> With equal hidden sizes, the Transformer would be expected to outperform.

---

## Setup

### Install dependencies

```bash
pip install torch transformers datasets matplotlib numpy
```

### Dataset & tokenizers

This project uses a parallel French-English corpus with BPE tokenizers.
Place the following folders in the **same directory** as the notebook:

```
seq2seq-nmt-pytorch/
├── NMT_Seq2Seq.ipynb
├── parallel_en_fr_corpus/     ← train / val / test sentence files
├── tokenizer_fr/              ← French BPE tokenizer (Hugging Face format)
└── tokenizer_en/              ← English BPE tokenizer (Hugging Face format)
```

Update `BASE_DIR` in the data loading cell if your files are in a different location.

### Run

Open `NMT_Seq2Seq.ipynb` in Jupyter or Google Colab and run all cells in order.
The notebook trains both models sequentially and saves checkpoints after each epoch.

---

## Features

- Checkpoint saving and loading — best model tracked automatically per epoch
- Training curves (loss + BLEU per epoch) plotted and saved as PNG
- Attention weight visualization for both models on a sample sentence
- Live translation demo cell — translate any French sentence with both models
- Corpus-level BLEU with brevity penalty and +1 smoothing (implemented from scratch)

---

## References

- [Attention Is All You Need — Vaswani et al. (2017)](https://arxiv.org/abs/1706.03762)
- [Neural Machine Translation by Jointly Learning to Align and Translate — Bahdanau et al. (2015)](https://arxiv.org/abs/1409.0473)
- [BPE: Neural Machine Translation of Rare Words with Subword Units — Sennrich et al. (2016)](https://arxiv.org/abs/1508.07909)
