# Galaxy Image Analysis

Morphology classification and redshift regression on **Galaxy10 DECaLS**, with two CNNs trained from scratch in PyTorch (no pretrained weights).

**Authors:** Ilaria Del Peschio Liberatore, Lorena Liparoti
Project for a university Deep Learning exam.

![One galaxy for each of the 10 classes](images/galaxy_classes.png)

## Results on the test set (3,347 images)

| Task | Model | Result |
|---|---|---|
| Classification, 10 morphological classes | Dual-branch ResNet-18 (5.6 M parameters) | accuracy **0.822**, macro-F1 **0.805** |
| Redshift regression | Compact GoogLeNet (0.45 M parameters) | MAE **0.0128**, R² **0.79** |

The regression network reduces the MAE by 54% compared with a baseline that knows the true morphological class, and by 37% compared with a Random Forest trained on colours, brightness, concentration and apparent size.

## Data

[Galaxy10 DECaLS](https://zenodo.org/records/10845026) contains 17,736 RGB images (256 × 256), with labels from Galaxy Zoo and images from the DESI Legacy Imaging Surveys. It is released under CC BY 4.0. The dataset is not included here: the notebook downloads it (2.7 GB).

Cleaning leaves 16,736 images. We removed:

- 820 images with a different pixel scale (3 of them almost uniform);
- 74 galaxies without redshift and 6 redshift outliers;
- 100 images forming 50 pairs of identical pictures with conflicting labels.

The split is 70/10/20, stratified by class. Images closer than 10 arcseconds in the sky are all kept in the training set, to avoid leakage. The training set is then subsampled to 8,200 images to reduce the computational cost.

## Classification: dual-branch ResNet-18

- **Branch A** sees the whole image, downsampled to 128 × 128 (global context).
- **Branch B** sees the central 128 × 128 crop at full resolution (fine detail).

The two feature vectors are concatenated before the classifier. Switching off one branch at inference time shows how much the network relies on each:

| Active branches | Accuracy | Macro-F1 |
|---|---|---|
| A only | 0.752 | 0.733 |
| B only | 0.788 | 0.765 |
| A + B | **0.822** | **0.805** |

![Confusion matrix](images/confusion_matrix.png)

The hardest class is *Disturbed* (F1 0.447), often confused with *Unbarred loose spiral*.

## Regression: compact GoogLeNet

Five Inception modules with average pooling, followed by global average pooling and one linear layer.

![Predicted vs true redshift](images/redshift_predictions.png)

Nearby galaxies tend to be overestimated and distant ones underestimated.

## Limitations

- Each final model was trained once, with a single seed.
- The ablation switches off branches of one trained network. It does not compare against single-branch networks trained from scratch, so the effect of the fusion is not separated from that of model size.

## How to run

The notebook is written for Google Colab with a GPU (we used a Tesla T4).

1. Open `Galaxy_project.ipynb` in Colab and select a GPU runtime.
2. If needed, change `WORK_DIR`, the Google Drive folder for the dataset and checkpoints.
3. Run all the cells. Checkpoints are not included, so the first run trains the models.

Main versions: Python 3.13, PyTorch 2.14.1, torchvision 0.29.1, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1.

## Files

- `Galaxy_project.ipynb`: code, outputs and analysis
- `Galaxy_presentation.pdf`: slides
