# My project notes

Preethi Nanjunda Swamy, AIM 5007, Neural Networks and Deep Learning.

These are the decisions I made while building the classifier. The numbers in my report are the means in `outputs/final/summary.json`. I accepted a change only after that file, or the per-run `test_metrics.json`, showed the new result.

## What I set out to do

- Classify one color leaf photograph into one of 38 PlantVillage classes, covering 14 crops.
- Hit at least 98% test accuracy on the laboratory images, and report macro-F1 with it.
- Compare three models that I train myself: a four-block CNN from scratch, ImageNet ResNet-50, and ImageNet EfficientNet-B0.
- Keep every photo of the same leaf in one split, about 70% train, 10% validation, and 20% test. I do not choose the checkpoint on the test set.
- Repeat the comparison over seeds 42, 7, and 123. The split stays fixed. I report the mean and the standard deviation.
- Run one-factor ablations on EfficientNet-B0: no pretraining, no augmentation, no class weights, classifier-only fine-tuning, last-stage fine-tuning, at most 50 training images per class, at most 200 training images per class, and a stronger augmentation.
- Measure Grad-CAM and the share of the highlight that falls on the leaf.
- Test the saved models on PlantDoc without training on those images.
- Save the metrics so a reader can check my report without retraining.

## What I changed after looking at the runs

- I dropped channels-last layout and automatic mixed precision on Apple MPS. Both were slower than float32.
- I kept the batch size at 32. A larger batch exhausted memory.
- I compute accuracy, macro-F1, and the confusion matrix in NumPy, because scikit-learn and SciPy did not import in my environment.
- I clone the Grad-CAM activations. EfficientNet's SiLU is in-place and was overwriting the map.
- I seed the data-loader workers in a module-level function so the workers start and my three seeds stay comparable.
- I download the PlantVillage lists with curl after certificate verification failed.
- I choose each checkpoint by validation macro-F1, then score the test set once.
- After the field accuracy came back near 28%, I added the stronger-augmentation run and reported both the laboratory score and the PlantDoc score.
