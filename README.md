
# Wind Turbine Blade Defect Segmentation Using U-Net

Semantic segmentation of wind turbine blade defects using deep learning, based on a U-Net architecture with an ImageNet-pretrained ResNet18 encoder.

This project focuses on pixel-level identification and segmentation of structural and surface defects in wind turbine blades.

## 1. Dataset

The dataset used in this project is the Wind Blade Defect Dataset (Version 6), provided by 13633824948s Workspace and available through Roboflow Universe.

- Dataset: Wind Blade Defect
- Version: 6
- Platform: Roboflow Universe
- Annotation format: COCO Segmentation
- Image resolution: 640 × 640 pixels
- License: CC BY 4.0
- Publication: May 2026

[Original Dataset — Roboflow Universe](https://universe.roboflow.com/13633824948s-workspace/wind-blade-defect/dataset/6)

### Dataset Distribution

| Dataset Split | Images | Annotations |
|---|---:|---:|
| Training | 2,286 | 7,437 |
| Validation | 90 | 314 |
| Test | 90 | 242 |
| Total | 2,466 | 7,993 |

### Classes

The model uses six output classes:

| Class | Description |
|---|---|
| Background | Pixels without an assigned object or defect |
| objects-GZX2 | Auxiliary dataset category |
| crack | Cracks |
| erosion | Material erosion |
| hole | Holes |
| surface_damage | Surface damage |

The four defect classes considered in the updated mean IoU and mean Dice calculations are:

- Crack
- Erosion
- Hole
- Surface damage

Background and objects-GZX2 remain part of the model output and loss function but are excluded from the updated defect-specific mean IoU and mean Dice calculations.

## 2. Model Architecture

The segmentation model is based on U-Net, implemented using the Segmentation Models PyTorch library.

U-Net is an encoder-decoder convolutional neural network that combines feature extraction and spatial reconstruction through skip connections.

| Component | Configuration |
|---|---|
| Architecture | U-Net |
| Encoder | ResNet18 |
| Encoder initialization | ImageNet pretrained weights |
| Input channels | 3 (RGB) |
| Output classes | 6 |
| Input resolution | 640 × 640 pixels |
| Output | Pixel-level semantic segmentation |
| Final classification | Argmax |
| Probability calculation | Softmax |

The encoder extracts hierarchical image features, while the decoder reconstructs the spatial information required for pixel-level classification.

Skip connections transfer spatial information from the encoder to the decoder, supporting the segmentation of fine structures and irregular defect boundaries.

### Model Implementation

```python
model = smp.Unet(
    encoder_name="resnet18",
    encoder_weights="imagenet",
    in_channels=3,
    classes=NUM_CLASSES
).to(DEVICE)
```

## 3. Image Preprocessing

The preprocessing pipeline includes:

1. Loading RGB images and COCO annotations.
2. Converting instance annotations into semantic segmentation masks.
3. Resizing images to 640 × 640 pixels.
4. Resizing masks using nearest-neighbor interpolation.
5. Scaling RGB pixel values to the range [0, 1].
6. Applying ImageNet normalization.
7. Converting images and masks into PyTorch tensors.

### Image Normalization

| RGB Channel | Mean | Standard Deviation |
|---|---:|---:|
| Red | 0.485 | 0.229 |
| Green | 0.456 | 0.224 |
| Blue | 0.406 | 0.225 |

Bilinear interpolation is used for image resizing, while nearest-neighbor interpolation is used for segmentation masks to preserve discrete class labels.

## 4. Training Configuration

The model was trained using supervised learning with the Adam optimizer and the multiclass Cross-Entropy loss function.

| Hyperparameter | Value |
|---|---|
| Epochs | 12 |
| Batch size | 4 |
| Learning rate | 0.0001 |
| Optimizer | Adam |
| Loss function | Cross-Entropy |
| Image resolution | 640 × 640 |
| Random seed | 42 |
| DataLoader workers | 0 |
| Training shuffle | Enabled |
| Validation shuffle | Disabled |
| Test shuffle | Disabled |
| Checkpoint selection | Highest validation mIoU |

### Optimizer and Loss Function

```python
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-4
)
```

The training process includes forward propagation, loss calculation, backpropagation, parameter optimization, validation, and checkpoint selection.

The best-performing model is selected according to the highest validation mIoU.

## 5. Computational Environment

The original training was performed locally using GPU acceleration through NVIDIA CUDA.

| Component | Specification |
|---|---|
| Operating system | Windows |
| Programming language | Python |
| Development environment | Jupyter Notebook |
| Deep learning framework | PyTorch |
| PyTorch version | 2.10.0+cu126 |
| PyTorch CUDA build | 12.6 |
| GPU | NVIDIA GeForce GTX 1650 |
| Number of detected GPUs | 1 |
| CUDA acceleration | Enabled |

The notebook automatically detects CUDA availability and selects the appropriate computational device.

```python
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
```

CPU execution is supported when a compatible GPU is unavailable, although training may require significantly more time.

## 6. Training Duration

| Parameter | Recorded Value |
|---|---:|
| Training epochs | 12 |
| Training images | 2,286 |
| Validation images | 90 |
| Total training and validation time | 120.09 minutes |
| Average time per epoch | Approximately 10.01 minutes |
| Best checkpoint | Epoch 12 |

The reported training duration corresponds to the original execution using the NVIDIA GeForce GTX 1650.

## 7. Original Experimental Results

The following results were obtained during the original training and test evaluation.

| Metric | Training | Validation | Test |
|---|---:|---:|---:|
| Cross-Entropy Loss | 0.0038 | 0.0053 | 0.004237 |
| Mean IoU | 0.6859 | 0.6537 | 0.656835 |
| Mean Dice | Not recorded in the available log | 0.7852 | 0.787280 |

Training and validation values correspond to the final epoch. Test values correspond to the best saved checkpoint.

### Metric Aggregation Note

The original experimental mIoU and mean Dice values were calculated considering five non-background classes, including objects-GZX2.

The updated notebook calculates mean IoU and mean Dice using only the four defect classes.

Therefore, the original experimental values should not be interpreted as four-class averages. Historical training curves remain associated with the original training records.

## 8. Evaluation Metrics

The model is evaluated using quantitative and qualitative segmentation metrics.

| Metric | Purpose |
|---|---|
| Cross-Entropy Loss | Measures probabilistic prediction error |
| Intersection over Union (IoU) | Measures overlap between predicted and reference masks |
| Mean IoU (mIoU) | Measures average segmentation overlap across selected classes |
| Dice Coefficient | Measures similarity between predicted and reference masks |
| Mean Dice | Measures average mask similarity |
| Precision | Evaluates the proportion of correct positive predictions |
| Recall | Evaluates the proportion of actual positive pixels detected |
| Average Precision (AP) | Summarizes precision across recall levels |
| Confusion Matrix | Identifies correct classifications and errors between classes |

Precision is particularly useful for evaluating false positives, while Recall is particularly useful for evaluating false negatives.

IoU and Dice account for both types of classification errors.

## 9. Evaluation Curves

The notebook generates the following evaluation plots:

| Plot | Purpose |
|---|---|
| Loss by Epoch | Evaluates training and validation error |
| Mean IoU by Epoch | Evaluates segmentation overlap during training |
| Mean Dice by Epoch | Evaluates mask similarity during training |
| Precision-Recall | Evaluates the trade-off between false positives and false negatives |
| Precision-Confidence | Evaluates precision across probability thresholds |
| Recall-Confidence | Evaluates recall across probability thresholds |
| Confusion Matrix | Displays pixel-level classification results |
| Normalized Confusion Matrix | Displays classification proportions for each true class |

### Confidence Threshold

The confidence threshold defines the minimum predicted class probability required for a pixel to be considered positive for a particular class.

Lower thresholds generally allow more positive predictions, potentially increasing recall and false positives.

Higher thresholds produce more restrictive predictions, potentially reducing false positives while increasing false negatives.

The Precision-Confidence and Recall-Confidence curves support the analysis of these effects.

The probability-based curves use a one-versus-rest evaluation approach and sampled test pixels, with a maximum of 250,000 sampled pixels per non-background class.

These curves include the auxiliary objects-GZX2 category and the four defect classes.

Predicted probabilities are not necessarily calibrated confidence estimates.

### Confusion Matrix

The original confusion matrix considers all six output classes.

An additional five-class visualization excludes the auxiliary ground-truth category and merges auxiliary predictions into the background column.

Numerical class metrics are calculated using the original six-class confusion matrix.

## 10. Qualitative Evaluation

The notebook also generates visual comparisons between:

- Original RGB images.
- Ground-truth segmentation masks.
- Predicted segmentation masks.

These comparisons support the evaluation of defect localization, spatial continuity, segmentation boundaries, and classification errors.

## 11. Required Libraries

The project requires the following Python libraries:

| Library | Application |
|---|---|
| PyTorch | Neural network training and tensor operations |
| Torchvision | Computer vision utilities and encoder dependencies |
| Segmentation Models PyTorch | U-Net architecture and pretrained encoder |
| PyCOCOTools | COCO annotation loading and mask generation |
| NumPy | Numerical operations and array processing |
| Pandas | Data tables and CSV file generation |
| Matplotlib | Plot generation and image visualization |
| Pillow | Image loading and resizing |
| Scikit-learn | Precision-Recall curves and average precision |
| tqdm | Training and evaluation progress bars |
| IPython | Notebook display utilities |
| Jupyter | Notebook execution |

The following Python standard-library modules are also used:

- pathlib
- json
- random
- time

These modules do not require separate installation.

## 12. Installation

Install the required dependencies:

```bash
pip install torch torchvision segmentation-models-pytorch pycocotools numpy pandas matplotlib pillow scikit-learn tqdm ipython jupyter
```

For GPU acceleration, install a CUDA-compatible version of PyTorch and Torchvision according to the available hardware and NVIDIA driver.

Official installation instructions:

https://pytorch.org/get-started/locally/

The original experiment used PyTorch 2.10.0 with the CUDA 12.6 build. The generic installation command does not guarantee the same CUDA configuration.

## 13. Project Structure

The recommended local directory structure is:

```text
wind-blade-defect-segmentation-unet/
|
|-- Wind_Blade_UNet.ipynb
|-- README.md
|
|-- Wind Blade Defect.v6i.coco-segmentation/
|   |-- train/
|   |   |-- _annotations.coco.json
|   |   |-- images...
|   |
|   |-- valid/
|   |   |-- _annotations.coco.json
|   |   |-- images...
|   |
|   |-- test/
|       |-- _annotations.coco.json
|       |-- images...
|
|-- modelos/
|   |-- melhor_unet.pth
|
|-- resultados/
|   |-- historico_treinamento.csv
|   |-- metricas_teste.csv
|   |-- matriz_confusao.csv
|
|-- metrics/
    |-- generated plots
```

The original internal directory names and output filenames are retained for compatibility with previously generated results.

## 14. Execution

Download Version 6 of the dataset from Roboflow Universe using the COCO Segmentation export format.

Open the Jupyter Notebook:

```bash
jupyter notebook Wind_Blade_UNet_Clean.ipynb
```

Modify the base directory according to the local project location:

```python
BASE = Path(r"D:\Unet")
```

Verify the dataset directory:

```python
DATASET = BASE / "Wind Blade Defect.v6i.coco-segmentation"
```

### Training a New Model

To train the model from scratch, set:

```python
TRAIN_MODEL = True
```

### Using an Existing Model

To evaluate an existing trained model without repeating the training process, set:

```python
TRAIN_MODEL = False
```

This mode requires the previously saved model checkpoint and training history:

```text
modelos/melhor_unet.pth
resultados/historico_treinamento.csv
```

Execute the notebook cells sequentially.

If the historical CSV uses the column name `epoca` instead of `epoch`, rename the column or adjust the training-curve cell accordingly.

## 15. Generated Outputs

The notebook generates:

- Trained model checkpoint.
- Training and validation history.
- Class-specific evaluation metrics.
- Original and normalized confusion matrices.
- Precision-Recall curves.
- Precision-Confidence curves.
- Recall-Confidence curves.
- Semantic segmentation examples.
- Pixel distribution diagnostics.

Numerical results are exported as CSV files.

Plots are exported in PNG and EPS formats, supporting visualization and inclusion in scientific publications.

## 16. Dataset Attribution

The dataset used in this project is publicly available through Roboflow Universe under the Creative Commons Attribution 4.0 International license.

The original instance segmentation annotations are converted into semantic segmentation masks for use with U-Net.

All credit for the original dataset belongs to its respective contributors.

### Dataset Citation

```bibtex
@misc{wind-blade-defect_dataset,
  title = {{Wind Blade Defect Dataset}},
  author = {{13633824948s Workspace}},
  howpublished = {Roboflow Universe},
  publisher = {Roboflow},
  year = {2026},
  month = may,
  url = {https://universe.roboflow.com/13633824948s-workspace/wind-blade-defect/dataset/6},
  note = {Version 6. License: CC BY 4.0. Accessed on November 30, 2026}
}
```

Dataset license:

https://creativecommons.org/licenses/by/4.0/

## 17. References

1. Ronneberger, O., Fischer, P., and Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation.

   https://arxiv.org/abs/1505.04597

2. He, K., Zhang, X., Ren, S., and Sun, J. (2016). Deep Residual Learning for Image Recognition.

   https://arxiv.org/abs/1512.03385

3. Taha, A. A., and Hanbury, A. (2015). Metrics for Evaluating 3D Medical Image Segmentation: Analysis, Selection, and Tool. BMC Medical Imaging, 15, 29.

   https://doi.org/10.1186/s12880-015-0068-x

4. PyTorch Documentation.

   https://docs.pytorch.org/docs/stable/

5. Segmentation Models PyTorch.

   https://github.com/qubvel-org/segmentation_models.pytorch

6. Scikit-learn Documentation.

   https://scikit-learn.org/stable/

7. Microsoft COCO Dataset.

   https://cocodataset.org/

8. Wind Blade Defect Dataset, Version 6. Roboflow Universe.

   https://universe.roboflow.com/13633824948s-workspace/wind-blade-defect/dataset/6
