# GreenVision-Net

**Energy-aware multi-scale Vision Transformer for waste image classification**

This repository contains the Google Colab notebooks for the GreenVision-Net paper. GreenVision-Net is a compact Vision Transformer that classifies waste images (cardboard, glass, metal, paper, plastic, and so on) while reporting the energy and carbon cost of inference, not just accuracy.

The model has four main parts:

- **Multi-scale patch embedding.** Three parallel patch embeddings (16, 32 and 56 px), all initialised from one pretrained ViT-S/16 by resizing its patch kernels and position embeddings (FlexiViT style), with a learned scale embedding per granularity.
- **Energy-aware token gating.** Token gates after encoder blocks 3, 6 and 9 keep 70%, 50% and 35% of the tokens. They are trained with an energy regulariser and a straight-through gradient.
- **Adaptive feature distillation (AFD).** A fine-tuned ViT-B/16 teacher passes on its features through a cosine loss, with each sample weighted by the teacher's confidence on the true class. Standard logit KD is used alongside it.
- **Green metrics.** Every model reports parameters, GFLOPs, latency, and energy measured with [CodeCarbon](https://codecarbon.io/) as **Wh and gCO2e per 1,000 inferences**.

---

## Repository contents

| File | What it does |
|---|---|
| `GreenVision_Net_Colab.ipynb` | Earlier TrashNet notebook (v1): teacher, GreenVision-Net, ablation, baselines, keep-ratio sweep, robustness and figures. TrashNet loads automatically from the Hugging Face Hub (`garythung/trashnet`). It uses an earlier configuration (depth 8, patch sizes 14/28/56, two gates with keep ratios 0.6/0.5, 15 student epochs, 1 seed), so it does **not** reproduce the TrashNet results reported below. |
| `GreenVision_Net_RealWaste_Full (1).ipynb` | **Standalone** notebook for the full RealWaste pipeline: data download, model, teacher, GreenVision-Net, baselines, ablation, token keep-ratio sweep, 3-seed comparison with McNemar test, corruption robustness, figures and tables. |
| `GreenVision_Net_Colab_v2_realwaste.ipynb` | Add-on notebook for in-domain RealWaste training (3 seeds) and zero-shot **cross-dataset** tests (TrashNet → RealWaste and RealWaste → TrashNet, on 5 shared classes and a 6-class variant). It must run **in the same Colab session after** `GreenVision_Net_Colab_v2.ipynb`, because it reuses that notebook's objects. |

> **Note:** The TrashNet notebook used for the reported results (`GreenVision_Net_Colab_v2.ipynb`: depth 12, patch sizes 16/32/56, gates at blocks 3/6/9, 3 seeds) is not in this repository yet. It is needed to reproduce the TrashNet results below and to run the cross-dataset add-on.

---

## Requirements

The notebooks are written for **Google Colab with a GPU** (T4 or better). They install what they need in the first cell:

```bash
pip install timm datasets codecarbon
```

They also use packages that come with Colab: `torch`, `torchvision`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn` and `Pillow`. The pretrained weights (`vit_small_patch16_224`, `vit_base_patch16_224` and the baselines) are downloaded through `timm`.

To run outside Colab, install the packages above and remove or replace the `google.colab` calls (file upload in the data cell and file download in the last cell). Paths default to `/content/...`.

---

## Datasets

The data is **not** included in this repository. Download it from the original sources and check each licence before use.

| Dataset | Classes / images | Link |
|---|---|---|
| **TrashNet** | 6 classes, 2,527 images | https://github.com/garythung/trashnet (also on Hugging Face: https://huggingface.co/datasets/garythung/trashnet) |
| **RealWaste** | 9 classes, 4,753 images | https://archive.ics.uci.edu/dataset/908/realwaste (DOI [10.24432/C5SS4G](https://doi.org/10.24432/C5SS4G)) |

The RealWaste notebook tries to download `realwaste.zip` automatically. If that fails, it asks you to upload the zip from the UCI page. Images are split 70/15/15 (train/val/test), stratified by class, with seed 42.

If you use RealWaste, please also cite: S. Single, S. Iranmanesh and R. Raad, "RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning," *Information*, 14(12):633, 2023.

---

## How to run

### RealWaste (standalone)

1. Open `GreenVision_Net_RealWaste_Full (1).ipynb` in Colab.
2. Set **Runtime → Change runtime type → GPU (T4)**.
3. Run the cells in order. If Colab asks to restart after the install cell, restart and continue from the next cell.
4. When the run finishes, the last cell zips `/content/outputs` and downloads it.

Switches in the configuration cell:

| Switch | Default | Meaning |
|---|---|---|
| `FAST` | `False` | `True` runs a 2-epoch, 1-seed smoke test. Its numbers are only for checking that the code runs. |
| `RUN_BASELINES` | `True` | ResNet-50, EfficientNet-B0, DeiT-S, ViT-S/16, Swin-T (set by `BASELINES_TO_RUN`) |
| `RUN_ABLATION` | `True` | Component ablation, including the single-scale + gating + AFD control |
| `RUN_SWEEP` | `True` | Token keep-ratio sweep (accuracy vs FLOPs and energy) |
| `RUN_MULTISEED` | `True` | 3 seeds for GreenVision-Net, ViT-S/16 and DeiT-S, plus an exact McNemar test |
| `RUN_ROBUST` | `True` | Noise, blur, brightness, occlusion and JPEG corruptions at 5 severities |

The full run (`FAST = False`) takes several hours on a T4. Baselines get the same epoch budget as the student (20 epochs; the teacher gets 6).

### TrashNet (v1 notebook)

Open `GreenVision_Net_Colab.ipynb` in Colab with a GPU runtime and choose **Runtime → Run all**. Outputs go to `/content/outputs` (`table4_comparison.csv`, `table5_ablation.csv`, `pareto.csv`, `table6_robustness.json`, figures and `greenvision_net.pt`).

### Cross-dataset tests

Run `GreenVision_Net_Colab_v2.ipynb` (TrashNet) first, then `GreenVision_Net_Colab_v2_realwaste.ipynb` in the same session.

### Main hyperparameters

| Setting | Value |
|---|---|
| Input size | 224 × 224 |
| Embedding dim / depth / heads | 384 / 12 / 6 |
| Patch sizes | 16, 32, 56 |
| Gate layers / keep ratios | 3, 6, 9 / 0.7, 0.5, 0.35 |
| Loss weights | α_KD = 0.5, β_AFD = 1.0, λ_energy = 0.02, τ = 4 |
| Optimiser | AdamW, weight decay 0.05, OneCycle; lr 1e-4 for pretrained blocks, 1e-3 for new modules |
| Batch size | 32, mixed precision, label smoothing 0.1 |

---

## Outputs

Each run writes to `/content/outputs`:

| File | Contents |
|---|---|
| `table4_comparison.csv` | Teacher, GreenVision-Net and baselines: params, GFLOPs, latency, Wh/1k, gCO2e/1k, accuracy, macro-F1 |
| `table4b_multiseed.csv` | Mean ± std over seeds |
| `table5_ablation.csv` | Component ablation |
| `pareto.csv` | Token keep-ratio sweep |
| `table7_robustness.json` (RealWaste) / `table6_robustness.json` (TrashNet v1) | Accuracy under corruptions |
| `table_realwaste_indomain.csv`, `table_cross_dataset.csv` | From the cross-dataset add-on |
| `fig*.png` | Samples, training curves, confusion matrix, Pareto plot, robustness, gating trade-off, token maps |
| `greenvision_net_realwaste.pt` | Trained GreenVision-Net weights |
| `run_config.json` | Run settings (epochs, seeds, FAST flag, split sizes) |

---

## Results

### TrashNet (test split, 3 seeds)

| Model | Accuracy (%) | Macro-F1 (%) | GFLOPs | Energy (Wh / 1k inf.) | gCO2e / 1k inf. |
|---|---|---|---|---|---|
| **GreenVision-Net** | 95.3 ± 0.6 | 94.3 ± 0.7 | **3.91** | **0.065** | **0.031** |
| ViT-S/16 | 96.0 ± 0.3 | 95.6 ± 0.2 | 4.60 | 0.082 | 0.039 |
| DeiT-S | 94.7 ± 0.2 | 93.6 ± 0.4 | 4.60 | 0.083 | 0.039 |
| Teacher ViT-B/16 | 93.7 | 92.6 | 17.56 | 0.277 | 0.131 |

Compared with ViT-S/16, GreenVision-Net uses **15.0% fewer FLOPs** and **21.0% less measured inference energy**, for a 0.7-point lower mean accuracy. Efficiency columns come from one reference run, and energy is a CodeCarbon software estimate.

**Effect of token gating** (keep ratios 1.0 → 0.7/0.5/0.35, with distillation): **38.6% fewer FLOPs** (6.37 → 3.91 GFLOPs) and **34.5% less energy** (0.107 → 0.070 Wh/1k) for a **0.5-point** drop in accuracy (95.8% → 95.3%).

### RealWaste (preliminary)

| Model | Accuracy (%) | Macro-F1 (%) | GFLOPs | Energy (Wh / 1k inf.) |
|---|---|---|---|---|
| GreenVision-Net | 82.2 | 81.7 | 3.91 | 0.056 |
| ViT-S/16 | 92.0 | 91.9 | 4.60 | 0.065 |

> These RealWaste numbers come from a short **2-epoch run** and are not final. GreenVision-Net trails ViT-S/16 by a wide margin in this setting. A full-length run (`FAST = False`) is needed before drawing conclusions.

---

## Citation

If you use this code, please cite:

```bibtex
@article{greenvisionnet2026,
  title   = {GreenVision-Net: <full title>},
  author  = {<Authors>},
  journal = {<Journal>},
  year    = {2026},
  note    = {Under review}
}
```

(Placeholder. It will be updated once the paper is published.)

---

## License

No license has been chosen for this repository yet. Until a `LICENSE` file is added, the code is under default copyright and others may not reuse it. We suggest adding an open-source license such as MIT or Apache-2.0.

The datasets are **not** covered by this repository's license. TrashNet and RealWaste stay under their own terms, so check each source page. Pretrained weights loaded through `timm` follow their original licenses.

---

## Acknowledgements

Built on [PyTorch](https://pytorch.org/), [timm](https://github.com/huggingface/pytorch-image-models), [Hugging Face Datasets](https://github.com/huggingface/datasets) and [CodeCarbon](https://codecarbon.io/).
