# DSCI 552 Final Project

## Project Overview

This project uses transfer learning to classify images into seven scene categories: buildings, desert, forest, glacier, mountain, sea, and street.

Four pretrained models were tested: ResNet50, ResNet101, EfficientNetB0, and VGG16. Their performance was compared using precision, recall, AUC, and F1 score.

## Files

- `Zheng_Yiyi_Final.ipynb` — Complete project code, training outputs, plots, and results.

## Dataset

The dataset contains 19,434 images, divided into:

- Training: 12,824 images
- Validation: 3,210 images
- Test: 3,400 images

The validation set was created using 20% of the original training images from each class.

The original image dataset is not included in this repository due to its size. It was provided for the course project.

To run the notebook, place the images in the following folders:

```text
data/
    seg_train/
        buildings/
        desert/
        forest/
        glacier/
        mountain/
        sea/
        street/
    seg_test/
        buildings/
        desert/
        forest/
        glacier/
        mountain/
        sea/
        street/
```

## Implementation

The project was implemented in Python using TensorFlow, Keras, and scikit-learn.

The pretrained layers were frozen, and new classification layers were trained using the extracted features. Data augmentation and early stopping were also applied.

Feature files were cached during training to reduce repeated computation on a CPU. These cache files and saved model weights are not included in the repository.

## Results

ResNet101 achieved the highest test F1 score of 0.9341, followed by ResNet50 (0.9267), EfficientNetB0 (0.9185), and VGG16 (0.9074).

The notebook includes the full training and evaluation results for all four models.

**Note:** ResNet101 was used instead of the ResNet100 model listed in the assignment because Keras provides an ImageNet-pretrained ResNet101 implementation.
