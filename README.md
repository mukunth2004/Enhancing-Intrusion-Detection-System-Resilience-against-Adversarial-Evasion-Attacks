# Adversarial training for intrusion detection (UNSW-NB15)

Code, saved results and build scripts for the paper
**"Enhancing Intrusion Detection System Resilience Against Adversarial Evasion Attacks Using Adversarial Training"**
(S. Mukunth, S. Vatchala, C. Yogesh; submitted to *Scientific Reports*).

Every table, figure and number in the paper is produced from the per-seed result files in `results/` by `manuscript_build/build.py`. No number is typed by hand.

## What is in this repository

| Path | Content |
|---|---|
| `notebook/RobustIDS_Revision.ipynb` | Full pipeline: preprocessing, training (standard, FGSM-AT, PGD-AT, distillation, feature squeezing, LightGBM reference), white-box and black-box attacks, alpha ablation, stream simulation, latency and throughput. |
| `diagnostics/` | Notebook cell 14 (operating-point diagnostic, paper Table 12) and its output. Run after cells 1-4 and 7. |
| `results/parts/` | Raw per-seed results (seeds 0-9): `seedN_att.csv`, `_clean.csv`, `_time.csv`, `_sim.csv`. |
| `results/tables/`, `results/figures/` | Tables (CSV and LaTeX) and figures produced by the notebook. |
| `results/models/` | Trained weights, one file per seed (`seedN.pt`). |
| `results/run_metadata.json` | Settings and environment of the run. |
| `manuscript_build/` | `build.py` and the LaTeX templates that fill the paper and the response letter from `results/`. |

## Data

The UNSW-NB15 data is **not** redistributed here. Download the official training and testing partitions
(`UNSW_NB15_training-set.csv`, 175,341 rows, and `UNSW_NB15_testing-set.csv`, 82,332 rows) from the
UNSW Canberra Cyber site (https://research.unsw.edu.au/projects/unsw-nb15-dataset) and place them in the working
directory, in `./data`, or upload them when the notebook asks. The notebook checks the row counts.

## Reproducing the experiments

1. Open `notebook/RobustIDS_Revision.ipynb` in Google Colab (GPU runtime) or locally with a GPU.
2. Install the requirements: `pip install -r requirements.txt`.
3. Set `QUICK = False` for the full run (seeds 0-9, 15 epochs). `QUICK = True` runs a reduced smoke test.
4. Run all cells in order. Results are written to the output folder (`rids_results` locally, Google Drive on Colab).
5. Optionally run `diagnostics/cell14_operating_point_diagnostic.py` as an extra cell after the models are saved.

Reported hardware: training on a Tesla T4 GPU; latency and throughput on one CPU thread (Intel Xeon 2.00 GHz, Colab).

## Rebuilding the paper numbers

```
cd manuscript_build
python3 -I build.py ../results <out_dir> main.tex.in main.tex
python3 -I build.py ../results <out_dir> response.tex.in response.tex
```

`build.py` reads `results/` and replaces every `@{...}` token in the templates, writes the table files, and regenerates the simulation figure.
Compiling the paper additionally needs the Scientific Reports LaTeX template (`wlscirep.cls`) and `references.bib`, which are not included here.

## Experimental setting in brief

- Two threat models: *constrained* (only the 39 numeric standardised features are perturbed and clipped to the training range; protocol, service and state indicators frozen) and *unconstrained* (all 194 columns).
- Attacks: FGSM, PGD-20, black-box transfer from a substitute network, and an adaptive attack on feature squeezing. Carlini-Wagner and AutoAttack were not run.
- Ten seeds (0-9); seeds change initialisation, shuffling and attack randomness, not the train/validation split.
- Preprocessing is fitted on the training split only; unseen categories map to an all-zero one-hot block.

## Citation

Please cite the paper once published (reference to be added). Code licence: see `LICENSE`.
