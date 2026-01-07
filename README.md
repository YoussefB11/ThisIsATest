# Triple-MNIST Assignment - Machine Learning Module 662086

**Youssef Baya - 202244950**  
**University of Hull - 2025/2026**

## Overview

This project implements multi-label classification on the Triple-MNIST dataset using various machine learning approaches:

- **Task 1**: Data exploration and visualization
- **Task 2**: Baseline models (Logistic Regression + CNN)
- **Task 3**: Model improvements (data augmentation + deeper architecture)
- **Task 4**: Split-image approach (separate digit classifiers)
- **Task 5**: GAN implementation for synthetic data generation

## Files Included

```
.
├── triple_mnist_assignment.py    # Tasks 1-4 implementation
├── triple_mnist_gan.py           # Task 5 (GAN) implementation
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Dataset Structure

The Triple-MNIST dataset should be organized as follows:

```
triple_mnist/
├── train/
│   ├── 000/
│   ├── 001/
│   ├── ...
│   └── 999/
├── val/
│   └── (same structure)
└── test/
    └── (same structure)
```

Each folder contains PNG images of 84×84 pixels showing three handwritten digits.

## Installation

### Requirements

- Python 3.8 or higher
- pip package manager

### Setup Instructions

1. **Install dependencies:**

```bash
pip install -r requirements.txt
```

2. **Verify installation:**

```bash
python -c "import tensorflow; import torch; print('All packages installed successfully!')"
```

## Usage

### Running Tasks 1-4

```bash
python triple_mnist_assignment.py
```

**Configuration:**
- Edit `DATA_PATH` in the file to point to your dataset location
- Set `MAX_SAMPLES_PER_CLASS = None` for full dataset
- Set `MAX_SAMPLES_PER_CLASS = 5` for quick testing

**Outputs:**
- `task1_visualizations/` - Data exploration plots
- `task2_results/` - Baseline model results and training curves
- `task3_results/` - Improved model results
- `task4_results/` - Split-image approach results

**Runtime:**
- Test run (5 samples per class): ~20-30 minutes
- Full run (all data): ~1.5-2 hours

### Running Task 5 (GAN)

```bash
python triple_mnist_gan.py
```

**Configuration:**
- Edit `DATA_PATH` to point to your dataset
- GAN trains on reduced dataset for computational efficiency otherwise it would take a lot of hours

**Outputs:**
- `task5_results/` - Generated images and training visualizations

**Runtime:**
- ~1-2 hours maybe more depending on hardware


## Troubleshooting

### Import Errors

If you get import errors, make sure all packages are installed:

```bash
pip install --upgrade tensorflow torch torchvision numpy pandas scikit-learn matplotlib seaborn pillow scikit-image
```

### Memory Issues

If running out of memory:
- Reduce `MAX_SAMPLES_PER_CLASS` to a smaller number
- Close other applications
- Use a machine with more RAM

### CUDA/GPU Issues

The code works on both CPU and GPU. If you have GPU issues:
- TensorFlow will automatically fall back to CPU
- PyTorch will use CPU if CUDA unavailable

### Dataset Path Errors

Make sure:
- Dataset is in correct folder structure
- Path in code matches your actual dataset location
- You have read permissions for the dataset folder

## Notes

- The code includes random seeds for reproducibility
- All visualizations are saved as high-resolution PNG files
- Models are saved in .h5 (Keras) and .pth (PyTorch) formats
- Comments in code explain each step

## Contact

For questions about this implementation, contact:
- **Youssef Baya**
- **Student ID: 202244950**
- **University of Hull**
