# Plant disease classification

Author: Preethi Nanjunda Swamy, AIM 5007, Neural Networks and Deep Learning.

A color photo of one leaf is classified into one of 38 PlantVillage classes. The comparison is a four-block CNN trained from scratch against ImageNet ResNet-50 and EfficientNet-B0, with Grad-CAM and a PlantDoc field test. Preethi Nanjunda Swamy designed the experiments, revised the training choices, and checked the saved metrics. An AI coding assistant helped draft and edit parts of the code. Notes on that shared work are in `prompts/author_directions.md`.

## Report

The final report is `report/Final-Report.pdf` (also copied to `Final_Report_Plant_Disease.pdf`). The LaTeX source is `report/Final-Report.tex`, using the course IEEEtran template.

## Results already computed

These files are the evidence. They do not require a new training run.

- `outputs/final/summary.json` — three-seed means for the main models, the ablations, PlantDoc, and Grad-CAM.
- `outputs/final/main_accuracy.png`, `ablations.png`, `train_size.png`, `plantdoc.png` — the figures in the report.
- `outputs/eda/class_balance.png` and `outputs/eda/sample_grid.png` — the dataset figures.
- Each finished run also has `test_metrics.json`, `history.json`, and a confusion matrix under `outputs/efficientnet_b0/`, `outputs/resnet50/`, `outputs/baseline/`, `outputs/final/`, and `outputs/ablation/`.
- `outputs/final_run.log` is the log of the final-stage queue.

Headline laboratory result: EfficientNet-B0, mean accuracy 99.24% ± 0.13 over seeds 42, 7, and 123.

## Reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m plant_disease.download
python -m plant_disease.eda
python -m plant_disease.run_final
```

`run_final` skips any model that already has `test_metrics.json`. Training uses Apple MPS, CUDA, or CPU, in that order. The checkpoint is the epoch with the best validation macro-F1. The test set is scored once.

The dataset is not in the repository. `python -m plant_disease.download` fetches the PlantVillage color images and the leaf map. Checkpoints (`*.pt`) are gitignored because they are large; the metrics and figures are included.

## Demo

```bash
.venv/bin/python demo_server.py
```

Open http://127.0.0.1:8765 . Sample leaves that EfficientNet-B0 classifies correctly are in `Demo_Images/`.
