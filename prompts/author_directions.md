# Shared working notes

Author: Preethi Nanjunda Swamy, AIM 5007, Neural Networks and Deep Learning.

The project was done by the author together with an AI coding assistant. The author designed the study, decided how to change training when a result was wrong, and checked `outputs/final/summary.json` before those numbers went into the report. The assistant helped draft and edit parts of the Python. This file records the decisions the author made. It is the prompt record included with the source code.

## Task the author set

- Classify one color leaf photograph into one of 38 PlantVillage classes, covering 14 crops.
- The laboratory target is at least 98% test accuracy, reported together with macro-F1.
- Compare three models: a four-block CNN trained from scratch, ImageNet ResNet-50, and ImageNet EfficientNet-B0.
- Keep every photo of the same leaf in one split, about 70% train, 10% validation, and 20% test. Do not choose the checkpoint on the test set.
- Repeat the comparison over seeds 42, 7, and 123. The split stays fixed. Report the mean and the standard deviation.
- Run one-factor ablations on EfficientNet-B0: no pretraining, no augmentation, no class weights, classifier-only fine-tuning, last-stage fine-tuning, at most 50 training images per class, at most 200 training images per class, and a stronger augmentation.
- Measure Grad-CAM and the share of the highlight that falls on the leaf.
- Evaluate the saved models on the PlantDoc test images without training on them.
- Save the metrics so a reader can check the report without retraining.

## Corrections the author asked for after looking at runs

- Do not use channels-last layout or automatic mixed precision on Apple MPS. Both were slower than float32.
- Do not use a batch size that exhausts memory. Batch size 32 is the setting that finished.
- Compute accuracy, macro-F1, and the confusion matrix in NumPy. scikit-learn and SciPy did not import in this environment.
- Clone Grad-CAM activations. EfficientNet's SiLU is in-place and was overwriting the map.
- Seed data-loader workers in a module-level function so the workers start and the three seeds stay comparable.
- Download the PlantVillage lists with curl after certificate verification failed.
- After the field accuracy came back near 28%, add the stronger-augmentation run and report both the laboratory score and the PlantDoc score.
- Choose checkpoints by validation macro-F1, then score the test set once.

## What the author checked

The numbers in `report/Final-Report.pdf` are the means in `outputs/final/summary.json`. The author treated a change as accepted only when that file, or the per-run `test_metrics.json`, showed the new result.
