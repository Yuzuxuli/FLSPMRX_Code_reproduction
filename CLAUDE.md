# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository implements the **FLSPPMRXt** intrusion detection model, a deep learning-based network intrusion detection system built on ResNeXt50. The model achieves 93.3% overall accuracy and 95.2% F1 score on the UNSW_NB15 dataset.

**Key Research Paper**: "Intrusion detection algorithm based on multi-scale feature fusion" (Zhao et al., 2026, Computers & Security 161)

## Development Environment

- **Framework**: TensorFlow 1.14 and PyTorch 1.10
- **Hardware**: NVIDIA GeForce RTX 3050Ti GPU
- **OS**: Windows
- **Python Version**: Python 3.x (implied)

## Model Architecture

### Core Components

1. **Data Preprocessing Pipeline**
   - One-hot encoding for character features (e.g., protocol, service)
   - Label encoding for categorical features
   - Min-max normalization for numerical features

2. **Data-to-Image Conversion**
   - Converts 1D network flow data to 2D grayscale images
   - Uses Standardized Euclidean distance for feature similarity mapping
   - Output image sizes: 14×14 (UNSW_NB15), 11×11 (NSL_KDD)
   - Preserves spatial correlations between non-adjacent features

3. **FLSPPMRXt Model Structure**
   - Backbone: ResNeXt50 with group convolution (channel=4, group=32)
   - Initial convolution: 1× 5×5 + 2× 3×3 convolutions (replacing original 7×7)
   - Multi-scale feature fusion module: SPPM (Soft Pool + Pyramid Pooling Module)
   - Loss function: Focal Loss (γ=2, α=0.25) to handle class imbalance

4. **SPPM Module**
   - Extracts features at multiple scales (1×1, 3×3, 5×5, 7×7)
   - Soft Pooling uses softmax-based weighting to retain feature information
   - Prevents information loss during downsampling

## Training Configuration

### Hyperparameters
```
Batch size: 64
Learning rate: 1e-4
Optimizer: Adam
Focal loss parameters: γ=2, α=0.25
Train/Validation split: 7:3
```

### Data Augmentation
The model does NOT use traditional data augmentation. Instead, it employs focal loss to handle class imbalance in the intrusion detection datasets.

## Datasets

### UNSW-NB15
- **Training**: 82,332 samples (44.9% normal, 55.1% attack)
- **Testing**: 175,341 samples (31.9% normal, 68.1% attack)
- **Features**: 44 total (3 character, 40 numerical, 1 label)
- **Image size after conversion**: 14×14 grayscale

### NSL-KDD
- **Features**: 42 total (3 character, 36 numerical, 1 label)
- **Image size after conversion**: 11×11 grayscale

## Key Implementation Details

### Data-to-Image Algorithm

The improved Image Generator for Tabular Data (IGTD) algorithm:

1. Calculate pairwise feature distances using Standardized Euclidean distance
2. Create feature distance rank matrix F and pixel distance rank matrix I
3. Optimize feature ordering by minimizing error function: err(F,I)
4. Iteratively swap feature positions to reduce distance between F and I
5. Fill target image (Mr×Mc) with optimized feature values

**Why Standardized Euclidean Distance?**
- Accounts for varying scales between different attributes
- Outperforms regular Euclidean and Cosine distance in experiments
- Produces more compact feature representations

### ResNeXt50 Modifications

- Initial backbone convolution changed from 7×7 to 5×5 + 2×(3×3)
- Output feature map size: 9×9 (determined via ablation experiments)
- Group convolution: 32 groups with 4 channels each
- Aggregated residual blocks instead of basic residual blocks

### Focal Loss Implementation

Focal Loss formula for binary classification:
```
Li = -α(1-p)^γ log(p)           if y=1
     -(1-α)p^γ log(1-p)         if y=0
```

This addresses class imbalance by down-weighting easy-to-classify samples and focusing on hard samples.

## Evaluation Metrics

- **Overall Accuracy (OA)**: TP+TN / (TP+TN+FP+FN)
- **Recall (R)**: TP / (TP+FN)
- **Precision (P)**: TP / (TP+FP)
- **F1 Score**: 2·P·R / (P+R)

## Expected Results

### UNSW_NB15 Dataset
- Overall Accuracy: 93.3%
- F1 Score: 95.2%
- Recall: 96.3%
- Precision: 94.0%

### NSL_KDD Dataset
- Overall Accuracy: 84.3%
- F1 Score: 85.4%
- Recall: 80.3%
- Precision: 91.1%

## Implementation Notes

### Ablation Study Findings

1. **Focal Loss vs BCE Loss**: Focal loss reduces oscillation and improves convergence
2. **SPPM vs PPM**: SPPM (with soft pooling) outperforms original PPM
3. **Combined Effect**: SPPM + Focal Loss achieves best performance
4. **Initial Convolution**: 5×5 kernel with 9×9 output works best

### Distance Metric Comparison

Tested three distance metrics for data-to-image conversion:
- Euclidean distance
- Cosine distance
- **Standardized Euclidean distance** (selected - lowest error, fastest)

## Future Work Considerations

- Optimize model for lightweight deployment
- Test on datasets with broader real-world traffic coverage
- Improve real-time detection speed for production environments
- Explore multi-class attack classification (currently binary: normal vs. attack)
