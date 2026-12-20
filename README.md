Galaxy Image Analysis using Deep Learning

Authors: Ilaria Del Peschio Liberatore, Lorena Liparoti

This project applies deep learning to galaxy images, with two convolutional neural networks implemented in PyTorch and trained from scratch, without pretrained weights. The first recognizes the morphology of a galaxy, the second estimates its redshift, an indicator of its distance.

Source dataset

Galaxy10 DECaLS: 17,736 RGB images (256 × 256) from the DESI Legacy Imaging Surveys, with morphological labels from Galaxy Zoo. License: CC BY 4.0. The dataset is not included here: the notebook downloads it (2.7 GB).

Project workflow
Tasks
Classification: assign each galaxy to one of 10 morphological classes.
Regression: estimate the redshift from the image alone.
Data cleaning
Removed 820 images with a different pixel scale, 74 galaxies without redshift and 6 redshift outliers.
Removed 50 pairs of identical images with conflicting labels, found by hashing the pixels.
16,736 images remain.
Data splitting and pipeline
70/10/20 split, stratified by class. The training set is then subsampled to 8,200 images to reduce the computational cost.
Images closer than 10 arcseconds in the sky are kept in the training set, to avoid data leakage.
Augmentation with flips and 90° rotations only, to preserve the size and colour information related to redshift.
Classification model: dual-branch ResNet-18
Branch A sees the whole image at half resolution (global context), Branch B the central crop at full resolution (fine detail).
The two feature vectors are concatenated before the final linear layer. Branch dropout is used during training.
Trained with weighted cross-entropy, AdamW and cosine annealing.
Regression model: compact GoogLeNet
Five Inception modules with average pooling, for about 450,000 parameters.
Trained with MSE loss on the standardized redshift, AdamW, ReduceLROnPlateau and early stopping.
Results on the test set
Classification: accuracy 0.822, macro-F1 0.805.
With only one branch active, macro-F1 drops to 0.733 (A) and 0.765 (B).
The hardest class is Disturbed, often confused with Unbarred loose spiral.
Regression: MAE 0.0128, R² 0.79.
The MAE is 54% lower than a baseline based on the true morphological class, and 37% lower than a Random Forest trained on simple image features.
Nearby galaxies tend to be overestimated and distant ones underestimated.
Limitations
Each final model was trained once, with a single seed.
The two-branch network was not compared with a single-branch one trained from scratch.
Files
Galaxy_project.ipynb: code, outputs and analysis. Written for Google Colab with a GPU; the trained weights are not included.
Galaxy_presentation.pdf: slides.
References
Deep Residual Learning for Image Recognition (He et al., 2015)
Going Deeper with Convolutions (Szegedy et al., 2014)
Decoupled Weight Decay Regularization (Loshchilov & Hutter, 2019)
Deep learning methods for obtaining photometric redshift estimations from images (Henghes et al., 2022)
Photometric redshifts from SDSS images using a convolutional neural network (Pasquet et al., 2019)
