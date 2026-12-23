# BrainCoT: A Multi-Task Zero-Shot Brain Signal Foundation Model with Neurometric-Anchored Chain-of-Thought Reasoning

<p align="center">
  <a href="https://github.com/5GYYYYY/BrainCoT/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/NeurIPS%202026-Poster-blue.svg" alt="NeurIPS 2026 Poster">
  <img src="https://img.shields.io/badge/Core%20Code-Available-brightgreen.svg" alt="Core code available">
</p>

> [!IMPORTANT]
> 🎉 **Accepted at NeurIPS 2026 as a Poster.** This initial release provides the core BrainCoT model architecture and a pretraining demo, covering the principal method components described in the paper. Pretrained checkpoints, dataset code, and complete reproduction pipelines will be released in subsequent updates.

## Overview

BrainCoT is a multi-task zero-shot brain signal foundation model with **neurometric-anchored chain-of-thought reasoning**. It casts heterogeneous EEG and iEEG tasks into a unified instruction-driven question-answering framework, allowing one pretrained model to handle multiple unseen downstream datasets without target-data-specific adaptation.

Unlike free-form rationales, BrainCoT grounds its reasoning supervision in measurable signal properties. Its neurometric evidence includes spectral, band-power, and time-domain descriptors, providing an externally checkable basis for the generated reasoning trajectory.

## Highlights

- **Multi-task zero-shot inference:** directly handles diverse brain-signal tasks through natural-language instructions, without downstream training data.
- **Large-scale instruction pretraining:** uses approximately **18.6 million** signal-QA pairs from **18 public EEG/iEEG datasets**, covering about **71.1k hours** and **11.7k subjects**.
- **Verifiable reasoning:** constructs chain-of-thought supervision from neurometric evidence extracted from the input signal rather than unconstrained language-model rationales.
- **Decision-consistent training:** aligns reasoning trajectories with correct answers to reduce template imitation and rationale-answer mismatch.
- **Strong zero-shot performance:** achieves an average **67.41% ACC** and **74.33% AUC** across 12 downstream datasets.

## Method

<p align="center">
  <img src="figures/braincot_overview.png" width="95%" alt="Overview of BrainCoT">
</p>

BrainCoT follows a three-part pipeline:

1. **Brain Signal Instruction Dataset Construction**  
   Labeled EEG/iEEG samples are converted into signal-instruction-answer triples using task-specific open-form and multiple-choice templates.

2. **Stage I: Signal-Language Alignment**  
   A signal encoder and language tokenizer feed a shared BrainCoT backbone, which learns multi-task instruction following and direct answer generation.

3. **Stage II: Neurometric-Anchored Reasoning**  
   Offline neurometric evidence is used to construct verifiable reasoning trajectories. Decision-consistent rationale training teaches the model to generate evidence-grounded reasoning before producing its answer. At inference time, the model generates both the reasoning trajectory and answer directly from the signal and instruction; no externally computed neurometric features are required.

## Repository Contents

```text
.
├── BrainCoT.py          # Core model, signal tokenizer, Transformer, and MoE backbone
├── pretrain_demo.py     # Minimal synthetic pretraining example
├── requirements.txt     # Dependencies for the current core-code release
└── figures/
    └── braincot_overview.png
```

The current code exposes the main architectural ideas of BrainCoT: signal patch tokenization, non-causal channel attention, joint signal-language modeling, dense and mixture-of-experts Transformer layers, and the tied language-model head. The synthetic demo illustrates the model API and training objective; it is not a reproduction of the full multi-dataset training pipeline.

## Installation

BrainCoT requires Python 3.9 or later. Install a PyTorch build compatible with your system and then install the remaining dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Quick Start

Run the compact synthetic pretraining example with:

```bash
python pretrain_demo.py \
  --device cuda \
  --steps 20 \
  --batch_size 4 \
  --output_dir checkpoints
```

If CUDA is unavailable, the demo automatically falls back to CPU. It saves the resulting state dictionary to `checkpoints/braincot_demo_last.pt`.

## Tokenizer

The full BrainCoT training and inference pipelines use the publicly available [Qwen3-0.6B tokenizer](https://huggingface.co/Qwen/Qwen3-0.6B), with a vocabulary size of 151,936. Transformers downloads and caches it automatically:

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
```

No tokenizer files are stored in this repository. For offline use, download the tokenizer separately and pass its local path to `AutoTokenizer.from_pretrained` when the full data pipeline is released. Use of the tokenizer remains subject to the license and terms of its upstream Qwen release.

## Pretraining

Please follow the preprocessing procedures described in the paper to prepare the EEG and iEEG datasets. Each dataset should be organized according to the unified interface defined in `dataset.py`.

### Stage I: Signal-Language Alignment

```bash
python pretrain.py \
    --data data/SHHS data/TUAB data/HMC \
    --tokenizer ./tokenizer \
    --batch-size 128 \
    --epochs 1 \
    --lr 2e-4 \
    --device cuda \
    --output stage1.pt
```

### Stage II: Neurometric-Anchored Reasoning

Initialize the model with the Stage I checkpoint and perform reasoning-based pretraining.

```bash
python pretrain.py \
    --data data/SHHS data/TUAB data/HMC \
    --tokenizer ./tokenizer \
    --stage1-weights stage1.pt \
    --batch-size 128 \
    --epochs 1 \
    --lr 2e-5 \
    --device cuda \
    --output stage2.pt
```

Replace the example dataset paths with your own preprocessed datasets and adjust the batch size according to available GPU memory.

## Main Results

BrainCoT is evaluated in a zero-shot setting on 12 downstream EEG/iEEG datasets. No target-dataset samples are used for adaptation.

| Setting | Training data on downstream datasets | Average ACC | Average AUC |
|:--|:--:|--:|--:|
| BrainCoT zero-shot | 0% | **67.41** | **74.33** |

Compared with the strongest baseline using 1% labeled downstream data for linear probing, BrainCoT improves average ACC by **3.85 percentage points** and average AUC by **5.97 percentage points**.

## Release Status

Available now:

- core BrainCoT architecture and configuration;
- signal tokenizer, channel attention, Transformer, and MoE implementation;
- Stage I and Stage II training pipelines;
- minimal synthetic pretraining example.

Planned for subsequent releases:

- dataset preprocessing and instruction-construction scripts;
- zero-shot, linear-probing, and fine-tuning evaluation code;
- pretrained checkpoints and example inference scripts;
- environment setup and reproduction documentation.

The original datasets are governed by their respective providers and licenses. We will provide dataset access references, expected directory layouts, and preprocessing instructions rather than redistributing restricted data.

## Citation

BrainCoT has been accepted as a Poster at NeurIPS 2026. The complete author list, paper link, and proceedings metadata will be added when the camera-ready paper becomes publicly available. In the meantime, please cite the repository as:

```bibtex
@misc{braincot2026,
  title  = {BrainCoT: A Multi-Task Zero-Shot Brain Signal Foundation Model with Neurometric-Anchored Chain-of-Thought Reasoning},
  year   = {2026},
  note   = {Accepted as a Poster at NeurIPS 2026. Core model code available; checkpoints forthcoming},
  url    = {https://github.com/5GYYYYY/BrainCoT}
}
```

## License

This project is released under the [MIT License](LICENSE). Dataset access and use remain subject to the licenses and terms of their original providers.
