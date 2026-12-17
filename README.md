# HPGNN

Official PyTorch implementation of [**Leveraging Personalized PageRank and Higher-Order Topological Structures for Heterophily Mitigation in Graph Neural Networks**](https://ijcai.org/proceedings/2025/724) (IJCAI 2025).

HPGNN classifies nodes by propagating features through edges and higher-order structures such as triangles. It learns how much weight to give each propagation step for each order.

[Paper (PDF)](https://www.ijcai.org/proceedings/2025/0724.pdf) · [Installation](#installation) · [Quick start](#quick-start) · [Dataset presets](#dataset-presets) · [Citation](#citation)

## Installation

Use an NVIDIA GPU with a driver compatible with CUDA 12.1. The training script selects a CUDA device at startup.

```bash
git clone https://github.com/streetcorner/HPGNN.git
cd HPGNN
conda create -n hpgnn python=3.9.21 pip -y
conda activate hpgnn
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch, torch_geometric, torch_scatter, torch_sparse; print(torch.cuda.get_device_name(0))"
```

Keep the directory name `HPGNN` and run commands from its root. The [data loader](utils/dataset_utils.py) uses that name to locate raw data. The [requirements](requirements.txt) pin PyG 2.5.2 and the [matching CUDA extensions](https://data.pyg.org/whl/torch-2.1.0+cu121.html). Keep NumPy at 1.23.2.

## Quick start

The repository includes [raw data and precomputed PageRank matrices for Texas](data/texas). Run one short training pass on GPU 0 to check the installation.

```bash
python run_preset.py texas --RPMAX 1 --epochs 5 --cuda 0
```

The terminal shows `test_acc` and `best_val_acc` for each run, followed by mean test accuracy, test standard deviation and mean validation accuracy. Per-run values are fractions and the summary uses percentages.

## Dataset presets

Choose one command below. Each runs second-order HPGNN 100 times. The table shows approximate values rounded to two significant figures. [run_preset.py](run_preset.py) reads the full values from [configs/hpgnn.json](configs/hpgnn.json).

| Dataset | Command | `--lr` | `--alpha` | `--weight_decay` | `--dprate` |
|:--|:--|--:|--:|--:|--:|
| Cora | `python run_preset.py cora` | 0.068 | 0.57 | 0.0098 | 0.23 |
| CiteSeer | `python run_preset.py citeseer` | 0.087 | 0.56 | 0.017 | 0.40 |
| Amazon Photo | `python run_preset.py photo` | 0.078 | 0.54 | 1.1e-4 | 0.31 |
| Actor | `python run_preset.py film` | 0.060 | 0.50 | 0.0034 | 0.40 |
| Cornell | `python run_preset.py cornell` | 0.056 | 0.57 | 0.0025 | 0.46 |
| Texas | `python run_preset.py texas` | 0.077 | 0.60 | 1.5e-4 | 0.47 |
| Wisconsin | `python run_preset.py wisconsin` | 0.15 | 0.40 | 4.8e-4 | 0.24 |

These presets come from our experiment records for the seven benchmarks in the paper. Following the paper, the default configuration uses second-order propagation, `--K 10`, a restart probability of 0.15 and 100 runs across ten splits.

### Custom runs

Append options to override a preset, or call [main.py](main.py) directly to use the [CLI defaults](utils/param_utils.py). Passing `--dataset` to `main.py` alone selects the graph and leaves the hyperparameters at their defaults.

```bash
# Use the Cora preset on GPU 1 for one pass through the ten splits.
python run_preset.py cora --cuda 1 --RPMAX 10

# Set the Texas hyperparameters by hand instead of using the preset.
python main.py --dataset texas --RPMAX 100 --lr 0.1 --alpha 0.6 --weight_decay 1e-4 --dprate 0.5
```

The loader also supports `pubmed`, `computers`, `chameleon` and `squirrel`. Use `main.py` for these datasets. The `--net` option switches to a baseline model such as `GCN`, `GAT` or `GPRGNN`. Run `python main.py --help` to list all options.

## Configuration

The presets override four defaults below — `--lr`, `--alpha`, `--weight_decay` and `--dprate`.

| Option | Default | Purpose |
|:--|--:|:--|
| `--Order` | 2 | Maximum simplex dimension. Order 2 uses edges and triangles. |
| `--K` | 10 | Propagation steps per order |
| `--hidden` | 32 | Hidden features per order |
| `--dropout` | 0.5 | Dropout on input features and the concatenated representation |
| `--dprate` | 0.3 | Dropout before propagation |
| `--alpha` | 0.5 | Initialization of the learnable filter weights |
| `--alphappr` | 0.15 | Restart probability for PageRank preprocessing |
| `--eps` | 1e-8 | PageRank solver tolerance |
| `--lr` | 0.1 | Adam learning rate |
| `--weight_decay` | 0.001 | Adam weight decay |

The teleportation parameter α in Section 5.4 of the paper is `--alphappr`. The separate `--alpha` parameter initializes the learnable filter weights.

### Data and caching

On first use, the loader downloads missing datasets. If `data/<dataset>/PPM_<dataset>.pt` does not exist, it also computes the PageRank matrices for each order before training, which takes longer on graphs with many nodes or triangles. Later runs reuse this file.

**When changing `--alphappr` or `--eps`, move the existing cache aside before running again.** The loader rebuilds the matrices automatically if the cache contains too few orders. Changing `--alpha` only affects the [model](models/HPGNN_model.py) and leaves the cache valid.

### Evaluation

- **Splits.** The default training target (`--train_rate`) is 60% with an equal quota per class, capped by class size. Validation (`--val_rate`) uses 20% of all nodes, sampled from the remainder. All other nodes form the test set.
- **Repetitions.** `--RPMAX 100` cycles through ten fixed split seeds ten times.
- **Epoch selection.** Each run lasts up to 1,000 epochs (`--epochs`). Early stopping (`--early_stopping`) compares the current validation loss with the mean of the previous 200 epochs. The reported test accuracy and `best_val_acc` both come from the epoch with the lowest validation loss.
- **Reporting.** The script prints the population standard deviation across runs.

## Citation

```bibtex
@inproceedings{wang2025hpgnn,
  title     = {Leveraging Personalized {PageRank} and Higher-Order Topological Structures for Heterophily Mitigation in Graph Neural Networks},
  author    = {Wang, Yumeng and Wo, Zengyi and Wang, Wenjun and Fu, Xingcheng and Shao, Minglai},
  booktitle = {Proceedings of the Thirty-Fourth International Joint Conference on Artificial Intelligence},
  pages     = {6506--6514},
  year      = {2025},
  doi       = {10.24963/ijcai.2025/724}
}
```

## License

This code is distributed under the [MIT License](LICENSE).
