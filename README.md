# CHILD: Human-in-the-Loop OOD Detection for Safe Clinical Deployment

Official implementation of **CHILD** (*Clinical Human-In-the-Loop Decision*), MICCAI 2026.

- Paper: [MICCAI 2026 Open Access](https://papers.miccai.org/miccai-2026/0163-Paper1242.html) ·
  [SpringerLink](https://doi.org/10.1007/978-3-032-38079-1_7) ·
  [arXiv:2609.07188](https://arxiv.org/abs/2609.07188)
- Authors: Jinlun Ye, Kaiyue Lu, Runhe Lai, Xinhua Lu, Jia-Xin Zhuang, Ruixuan Wang

![Overview of the CHILD framework](assets/child_framework.png)

**Overview of CHILD.** *(a) Risk-aware querying* — the accumulated scores `H_t` give an
Otsu reference boundary `tau` and the adaptive risk interval `I_t`; samples falling inside
it are sent to a physician and their features are stored in the ID / OOD feature caches.
*(b) Score calibration* — the similarities `S_ID` and `S_OOD` to the two caches are
integrated with the base score `s_t` into the calibrated score `S_final`. Dashed arrows
are executed before the calibration of the current sample, which keeps the evaluation
strictly causal.

---

## Installation

```bash
pip install -e .                 # or: pip install -r requirements.txt
```

The paper experiments were run with Python 3.9, PyTorch 2.2.2 (CUDA 11.8) on a single GPU.
A CUDA device is required (`child.eval` asserts on it).

## Data preparation

All benchmarks use an ImageFolder-style layout under `--root-dir` (default `data`):

```text
data/
├── SD198/                    # Skin-40  : 40 ID categories of SD-198, 158 OOD categories
│   └── train/  test/  ood/
├── ISIC2019/                 # ISIC-4   : ID = NV, MEL, DF, VASC; OOD = the other four
│   └── train/  test/  ood/
├── NCT-CRC-HE-100K/          # NCT-CRC  : averaged over the splits
│   └── split/split{1,2,3}/{train,test,ood}
└── BreaKHis_v1/              # BreakHis : averaged over the splits
    └── split/split{1,2,3,4}/{train,test,ood}
```

The OOD part of SD-198 can be built from the full category folders with

```bash
python tools/prepare_sd198_ood.py --sd198-root data/SD198
```

## Classifier training

```bash
bash scripts/train_classifier.sh          # all four benchmarks
python -m child.train --dataset ISIC2019 --recipe dermoscopy
```

Both recipes fine-tune an ImageNet-pretrained ResNet-50
(`checkpoints/resnet50-11ad3fa6.pth`) with cross-entropy on the ID training set and write
the weights to `result/classification/<dataset>/<timestamp>/trained_weights` (plus a
`splitN` sub-directory for the split benchmarks). `child.eval` loads the checkpoint with
the highest validation accuracy from
`result/classification/<dataset>/best/trained_weights[/splitN]`.

| `--recipe` | augmentation | defaults | used for |
| --- | --- | --- | --- |
| `general` | RandomResizedCrop / rotation / horizontal flip + Cutout | batch 64, lr 1e-3 | Skin-40, BreakHis, NCT-CRC |
| `dermoscopy` | additionally vertical flip, ColorJitter, RandAugment; Cutout disabled | batch 128, lr 5e-4 | ISIC-4 |

## Reproducing the paper

**Before running anything: the OODD cache has to be produced by yourself.** The main
results use OODD as the base detector, and `--score OODD` does **not** run OODD — it reads
the base scores and the L2-normalised ResNet-50 features that you have to save while
running the OODD method, under `--cache-dir` (default `cache`):

```text
<dataset>[_splitN]_feature.npy            ID features    (n_id, 2048)
<dataset>[_splitN]_ood_feature.npy        OOD features   (n_ood, 2048)
<dataset>[_splitN]_test_oodd_score.npy    ID base scores
<dataset>[_splitN]_ood_oodd_score.npy     OOD base scores
```

The features have to be extracted with **your own trained network**: run OODD with the ID
classifier trained here (`python -m child.train`, i.e. the checkpoint under
`result/classification/<dataset>/best/trained_weights`) on the same benchmarks, and dump
the base scores together with the L2-normalised penultimate (avg-pooled) features of that
same network — CHILD's similarity search operates on those features, so a different
backbone or checkpoint would make the calibration meaningless. OODD (CVPR 2025) is
implemented in its own repository: <https://github.com/zxk1212/OODD>.

Once the cache is in place:

```bash
bash scripts/run_child.sh       # Table 1, row "OODD++Ours"
bash scripts/run_baselines.sh   # Table 1, base detectors without human feedback
bash scripts/run_seeds.sh       # main experiment with several seeds
```

Single runs:

```bash
# main result on ISIC-4
python -m child.eval --config configs/child.yaml --in_dataset ISIC2019

# base detector only
python -m child.eval --config configs/baseline.yaml --score msp --in_dataset skin40
```

Metrics (FPR95 / AUROC / AUPR, per split and averaged), the full configuration and the
diagnostic plots are written to
`result/ood/run/<score>/<timestamp>/<in_dataset>/`.

### Running CHILD

CHILD is detector-agnostic: it only consumes the scores and features of a base detector.
Combining it with the conventional post-hoc detectors therefore works out of the box — the
scores are computed on the fly, no cache and no extra preparation needed:

```bash
python -m child.eval --config configs/child.yaml --score msp      --in_dataset skin40
python -m child.eval --config configs/child.yaml --score energy   --in_dataset skin40
python -m child.eval --config configs/child.yaml --score maxlogit --in_dataset skin40
python -m child.eval --config configs/child.yaml --score react    --in_dataset skin40
python -m child.eval --config configs/child.yaml --score logitGap --in_dataset skin40
python -m child.eval --config configs/child.yaml --score CADRef   --in_dataset skin40
python -m child.eval --config configs/child.yaml --score ash-s    --in_dataset skin40
# the same holds for the test-time-adaptation detector Online RTL
python -m child.eval --config configs/child.yaml --score online_RTL --in_dataset skin40
```

The main results of the paper use OODD as the base detector, which reads the cache
described at the top of this section:

```bash
python -m child.eval --config configs/child.yaml --score OODD --in_dataset skin40
```

## Acknowledgements

This codebase was initially built on top of
[ASH](https://github.com/andrijazz/ash) (ICLR 2023) and borrows the Otsu variance criterion
from [OWTTT](https://github.com/Yushu-Li/OWTTT) (ICCV 2023). The OODD base scores come from
[OODD](https://github.com/zxk1212/OODD) (CVPR 2025). Released under the MIT license,
see `LICENSE`.

## Citation

```bibtex
@InProceedings{YeJin_CHILD_MICCAI2026,
  author    = {Ye, Jinlun AND Lu, Kaiyue AND Lai, Runhe AND Lu, Xinhua AND Zhuang, Jia-Xin AND Wang, Ruixuan},
  title     = {{CHILD: Human-in-the-Loop OOD Detection for Safe Clinical Deployment}},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026},
  year      = {2026},
  publisher = {Springer Nature Switzerland},
  volume    = {LNCS 16882},
  month     = {September},
  pages     = {68--78},
  doi       = {10.1007/978-3-032-38079-1_7}
}
```
