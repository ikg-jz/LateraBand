# LateraBand: A Lateralized Multi-Band Graph Learning Framework for Functional Brain Network Analysis

## Overview

![LateraBand Framework](image/framework.png)

**LateraBand** is a lateralization-aware multi-band graph learning framework for functional brain network analysis.
It unifies:

- **Hierarchical triplet brain network** for representing each subject as a whole-brain network plus two hemispheric subnetworks
- **Multi-band spectral topology encoder (MSTE)** for learning ROI-level connectivity-profile representations across complementary graph-frequency ranges
- **Hemispheric relational interaction (HRI)** for capturing shared and asymmetric patterns between the two hemispheres
- **Reliability-aware collaborative decision (RACD)** for adaptively integrating predictions from the three network branches to handle inter-individual variability
---


## 🏗️ Project Architecture

```text
LateraBand-main/
├── dataset/                        # Input data
├── image/                          # Figures used in README
│   └── framework.png               # Overview of the LateraBand framework
├── pretrained/                     # Runtime outputs: fold_*.pt and results.npy
├── source/                         # Source code; run scripts from here
│   ├── component/                  # Core model components
│   │   ├── model.py                # BrainDiagnosticModel: triplet branches + HRI + RACD
│   │   ├── module.py               # HRI and RACD implementations
│   │   ├── encoders.py             # BSTEncoder (MSTE) and GCN / GIN / GAT / ChebyGCN
│   │   ├── hemi_subnet.py          # Whole-brain / left / right subnetwork extraction
│   │   ├── loss_function.py        # Entropy and consistency regularization
│   │   └── readout.py              # Attention / mean / max / sum / std readout
│   ├── utils/
│   │   ├── BrainNetworkDataset.py  # .npy loader, adjacency sparse-ness, normalization
│   │   ├── baseUtils.py            # Metrics and checkpoint directory helpers
│   │   └── logger.py               # Loguru-based logging
│   ├── logs/                       # Runtime logs (ERROR / INFO / SUCCESS)
│   ├── train.py                    # Main entry: training + 5-fold evaluation
│   └── train-searchVal.py          # Grid search
├── requirements.txt                # Pinned environment dependencies
└── README.md
```

---

## 📦 Data Preparation

LateraBand expects the input brain graph dataset to be stored in a **NumPy `.npy` file**.

Each sample corresponds to one subject and contains:

- **node_feat**: brain connectivity matrix (e.g., Pearson correlation matrix)
- **label**: classification label for the downstream task

The adjacency matrix used in the model is **computed directly from the connectivity matrix**.

---

## Dataset Format

The dataset should be stored as a **list of dictionaries** and saved as a single `.npy` file.

Example structure:

```python
{
    "corr":  numpy.ndarray,   # shape [B, N, N]
    "label": numpy.ndarray    # shape [B]
}
```

where
- **corr** is typically the **functional connectivity matrix** with AAL90 or AAL116 atlas
- **B** = number of subjects
- **N** = number of brain regions (nodes);

Example atlases:

| Atlas | Number of Regions 
|------|------|
| AAL90  | 90 |
| AAL116 | 116 |

---


## Hemispheric Subnetwork Extraction

The hierarchical triplet network represents each subject as a whole-brain network together with a **left** and a **right** hemispheric subnetwork, extracted by `extract_hemi_subnet` in `source/component/hemi_subnet.py`.

### Midline cerebellar vermis (AAL116)

In the **AAL116** atlas, ROIs **109–116** are the **cerebellar vermis**. These structures lie on the **midline** and are therefore **not subject to hemispheric lateralization**: assigning them to either the left or the right subnetwork would create an artificial asymmetry with no neurobiological basis.

![Cerebellar vermis ROIs in AAL116 (ROI 109-116)](image/Vermis.png)

*Anatomical location of the cerebellar vermis ROIs (AAL116 indices 109–116) rendered on the brain surface in multiple views. `L` = left, `R` = right. These midline structures are removed when `exclude_vermis=True`.*

Therefore, when working with **AAL116**, `extract_hemi_subnet` **should be called with `exclude_vermis=True`**, so that the vermis ROIs are discarded before the left/right subnetworks are formed and both branches contain only genuine lateralized regions. For the **AAL90** atlas this is not needed, since it has no separate midline vermis ROIs; the default `exclude_vermis=False` is appropriate in that case.

---

## Adjacency Matrix Construction

```python
# 1. Clean the connectivity matrix
corr = np.clip(np.nan_to_num(corr), -1.0, 1.0)
corr[corr < 0] = 0

# 2. Keep top-30% edges per node and symmetrize
adj = remove_noise_correlation(corr, de_negative=True, top_ratio=0.3)

# 3. Symmetric normalization with self-loops
adj = D_inv_sqrt @ (adj + I) @ D_inv_sqrt
```

Thus each brain graph consists of:

```text
node features : features [N × N]
adjacency     : adj      [N × N]
```

---

## Example: Creating the Dataset

```python
import numpy as np

# corr:    [B, N, N]  connectivity matrices
# labels:  [B]        binary labels

data = {
    "corr": corr.astype(np.float32),
    "label": labels.astype(np.int64)
}

np.save("abide.npy", data, allow_pickle=True)
```

---

## Example: Loading the Dataset

```python
from utils import FunctionalBrainNetwork

dataset_obj = FunctionalBrainNetwork(
    path="../dataset/aal.npy",
    balance_weights=False,
    normalized="sys"
)

features, adj, labels = dataset_obj.get_data()
```
---

## Dependencies
- python=3.10.15
- pytorch=2.4.1+cu121
- torch-geometric=2.6.1
- numpy=1.26.4
- scikit-learn=1.5.2
- scipy=1.13.1
- loguru=0.7.2

---

## 🚀 Execution Pipeline

---

### Main Training

```bash
python source/train.py \
  --path /home/yejiazhen/workplace/dataset/ABIDE/abide.npy \
  --hidden 32 \
  --encoder BSTEncoder \
  --pool_type attention \
  --num_scales 3 \
  --mu_range 0.2,1.8 \
  --sigma_val 0.59 \
  --lamba1 0.9 \
  --lamba2 1.0
```

This step:

- Builds the hierarchical triplet brain network (whole-brain, left, right)
- Trains the MSTE encoder, HRI module and RACD fusion end-to-end
- Uses stratified 5-fold CV with an internal validation split (`--val_ratio 0.2`) for early stopping
- Reports ACC, Macro-F1, AUC, SEN, SPE and BACC per fold and as mean ± std
- Saves `fold_0.pt` ... `fold_4.pt` and `results.npy` into `source/pretrained/`

Key defaults in `train.py`:

| Argument | Default |
|----------|---------|
| `--epochs` | 1000 |
| `--lr` | 0.001 |
| `--weight_decay` | 0.0005 |
| `--hidden` | 32 |
| `--dropout` | 0.6 |
| `--batch_size` | 24 |
| `--patience` | 30 |
| `--k_fold_splits` | 5 |
| `--val_ratio` | 0.2 |
| `--encoder` | BSTEncoder |
| `--pool_type` | attention |
| `--num_scales` | 3 |
| `--mu_range` | 0.2,1.8 |
| `--sigma_val` | 0.59 |
| `--lamba1` | 0.9 |
| `--lamba2` | 1.0 |

---



## Pretrained Checkpoint

The current release ships checkpoints produced by `train.py`:

```text
LateraBand-main/pretrained/
├── fold_0.pt ... fold_4.pt        # Model weights for the 5 folds
└── results.npy                    # Per-fold and averaged metrics
```

These files can be used to reproduce the reported evaluation or to initialize downstream experiments.

---

## Citation

If you use this code, please cite the corresponding manuscript:

```bibtex
@misc{ye2026lateraband,
  title={LateraBand: A Lateralized Multi-Band Graph Learning Framework for Functional Brain Network Analysis},
  author={Jiazhen Ye and Manman Yuan and Yan Zhao and Pengkai Wang and Yihao Guo and J{\"u}rgen Kurths},
  year={2026},
  note={Manuscript under review}
}
```

> If the paper is accepted, replace this entry with the official proceedings BibTeX.

---

