# Pairwise Image Similarity with CLIP and DINOv2

Fine-tuning two vision foundation models — OpenAI's **CLIP** (ViT-B/32) and Meta's **DINOv2** (small) — on Tiny-ImageNet for a pairwise similarity task: given two images, decide whether they belong to the same class.

The notebook walks through zero-shot baselines, two different fine-tuning strategies, threshold tuning, and a side-by-side comparison.

## The task

It's framed as binary classification on image *pairs*:

- **Label 1** — both images are from the same class
- **Label 0** — the images are from different classes

Pairs are generated on the fly with a roughly 50/50 split between positive and negative examples (see `PairwiseTinyImagenetDataset`).

## Dataset

[`slegroux/tiny-imagenet-200-clean`](https://huggingface.co/datasets/slegroux/tiny-imagenet-200-clean) from the Hugging Face Hub — 200 classes, pulled automatically when you run the notebook.

| Split | Samples |
|-------|---------|
| Train | 98,179 |
| Validation | 4,909 |
| Test | 4,923 |

## The two approaches

**Strategy A — DINOv2 as a frozen feature extractor.**
The DINOv2 backbone stays frozen. Embeddings for both images are concatenated and passed through a small MLP head (`2*dim → 512 → 1`) trained with `BCEWithLogitsLoss`. Only the head learns. Trained for 10 epochs at lr `1e-4`.

**Strategy B — Fine-tuning CLIP, then tuning a threshold.**
The last 4 layers of CLIP's vision encoder (plus the final layernorm) are unfrozen and fine-tuned as a 200-way classifier using the standard `"a photo of a {class}"` text prompts and cross-entropy. Trained for 10 epochs at lr `5e-6`. Pairwise decisions then come from cosine similarity between the two image embeddings, with the decision threshold tuned on the validation set rather than guessed.

Both models are also evaluated **zero-shot** (cosine similarity, fixed 0.85 threshold) so you can see how much the fine-tuning actually buys you.

## Results

Pairwise accuracy on the test set:

| Model | Test Accuracy |
|-------|--------------|
| **DINOv2 + trained head** (Strategy A) | **0.904** |
| Fine-tuned CLIP (Strategy B) | 0.779 |
| CLIP zero-shot | 0.558 |
| DINOv2 zero-shot | 0.501 |

The frozen DINOv2 backbone with a small trained head was the clear winner — DINOv2's self-supervised features turn out to be a strong base for this kind of similarity task, and just training a lightweight head on top beats fine-tuning CLIP. Best CLIP cosine threshold landed at 0.70 (validation accuracy 0.791).

## Running it

The notebook auto-detects the device (`mps` → `cuda` → `cpu`), so it runs on Apple Silicon, an NVIDIA GPU, or CPU. A GPU is strongly recommended given the dataset size.

```bash
git clone https://github.com/kushagra-141/Pairwise-Image-similarity-.git
cd Pairwise-Image-similarity-
pip install transformers datasets torch tqdm matplotlib seaborn scikit-learn
jupyter notebook PairwiseImageSimilarity.ipynb
```

Then run the cells top to bottom. The dataset downloads automatically on first run.

## What's in the notebook

- Zero-shot evaluation for both models
- The pairwise dataset class and pair generation
- Strategy A training + final test evaluation (DINOv2)
- Strategy B fine-tuning, threshold tuning, and final test evaluation (CLIP)
- Plots: training/validation curves, threshold sweep, confusion matrices, and a final accuracy comparison

## References

- Radford et al., 2021 — [Learning Transferable Visual Models From Natural Language Supervision (CLIP)](https://arxiv.org/abs/2103.00020)
- Oquab et al., 2023 — [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193)
