"""
Triple-MNIST Assignment - Machine Learning Module 662086
Youssef Baya - 202244950
University of Hull - 2025/2026

This implements Tasks 1-4 of the assignment:
- Task 1: Data exploration
- Task 2: Baseline models (Logistic Regression + CNN)
- Task 3: Improvements (data augmentation + deeper architecture)
- Task 4: Split-image approach
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from skimage.transform import resize as sk_resize

# Set random seeds for reproducibility
np.random.seed(42)
import tensorflow as tf
tf.random.set_seed(42)

# Styling for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


class TripleMNISTDataLoader:
    """Handles loading and managing the Triple-MNIST dataset"""
    
    def __init__(self, data_path, max_samples_per_class=None):
        self.data_path = Path(data_path)
        self.max_samples = max_samples_per_class
        
        # Load all splits
        self.X_train, self.y_train = self.load_data_from_folder(
            self.data_path / 'train', max_samples_per_class
        )
        self.X_val, self.y_val = self.load_data_from_folder(
            self.data_path / 'val', max_samples_per_class
        )
        self.X_test, self.y_test = self.load_data_from_folder(
            self.data_path / 'test', max_samples_per_class
        )
        
        print(f"\nDataset loaded successfully!")
        print(f"Training: {len(self.X_train)} images")
        print(f"Validation: {len(self.X_val)} images")
        print(f"Test: {len(self.X_test)} images")
    
    def load_data_from_folder(self, folder_path, max_samples_per_class):
        """Load images from nested folder structure"""
        print(f"\nLoading data from {folder_path.name}...")
        
        images = []
        labels = []
        
        # Get all class folders (should be 3-digit combinations)
        class_folders = sorted([f for f in folder_path.iterdir() if f.is_dir()])
        print(f"Found {len(class_folders)} classes")
        
        for class_folder in class_folders:
            label = class_folder.name
            
            # Get all image files in this class
            image_files = list(class_folder.glob('*.png'))
            
            # Limit samples if specified
            if max_samples_per_class:
                image_files = image_files[:max_samples_per_class]
            
            # Load each image
            for img_file in image_files:
                img = Image.open(img_file).convert('L')  # Grayscale
                img_array = np.array(img) / 255.0  # Normalize to 0-1
                images.append(img_array)
                labels.append(label)
        
        X = np.array(images)
        y = np.array(labels)
        
        print(f"Loaded {len(X)} images from {folder_path.name}")
        print(f"Image shape: {X[0].shape}")
        print(f"Unique labels: {len(np.unique(y))}")
        
        return X, y
    
    def load_all_data(self, max_samples_per_class=None):
        """Alternative method if you want to call it separately"""
        # Already done in __init__, but keeping for compatibility
        pass


def task1_explore_data(data_loader):
    """
    Task 1: Explore and visualize the dataset
    Creates plots showing sample images, label distributions, and digit frequencies
    """
    print("\n" + "="*80)
    print("TASK 1: DATA EXPLORATION")
    print("="*80 + "\n")
    
    os.makedirs('task1_visualizations', exist_ok=True)
    
    # Show random sample images
    print("Creating random sample visualization...")
    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    fig.suptitle('Random Samples from Triple-MNIST Dataset', fontsize=16, fontweight='bold')
    
    random_indices = np.random.choice(len(data_loader.X_train), 20, replace=False)
    
    for idx, ax in enumerate(axes.flat):
        img_idx = random_indices[idx]
        img = data_loader.X_train[img_idx]
        label = data_loader.y_train[img_idx]
        
        ax.imshow(img, cmap='gray')
        ax.set_title(f'Label: {label}', fontsize=10, fontweight='bold')
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('task1_visualizations/random_samples.png', dpi=300, bbox_inches='tight')
    print("Saved: task1_visualizations/random_samples.png")
    plt.close()
    
    # Label distribution
    print("\nAnalyzing label distribution...")
    unique_labels, counts = np.unique(data_loader.y_train, return_counts=True)
    
    # Show top 20 most common
    top_20_idx = np.argsort(counts)[-20:]
    top_20_labels = unique_labels[top_20_idx]
    top_20_counts = counts[top_20_idx]
    
    plt.figure(figsize=(15, 6))
    plt.bar(range(len(top_20_labels)), top_20_counts)
    plt.xlabel('Label (3-digit combination)', fontsize=12, fontweight='bold')
    plt.ylabel('Frequency', fontsize=12, fontweight='bold')
    plt.title('Top 20 Most Frequent Labels in Training Set', fontsize=14, fontweight='bold')
    plt.xticks(range(len(top_20_labels)), top_20_labels, rotation=45)
    plt.tight_layout()
    plt.savefig('task1_visualizations/label_distribution.png', dpi=300, bbox_inches='tight')
    print("Saved: task1_visualizations/label_distribution.png")
    plt.close()
    
    # Individual digit distribution
    print("\nAnalyzing individual digit frequencies...")
    
    # Extract each digit position
    first_digits = [int(label[0]) for label in data_loader.y_train]
    second_digits = [int(label[1]) for label in data_loader.y_train]
    third_digits = [int(label[2]) for label in data_loader.y_train]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Plot each position
    for idx, (digits, title) in enumerate([
        (first_digits, 'First Digit Distribution'),
        (second_digits, 'Second Digit Distribution'),
        (third_digits, 'Third Digit Distribution')
    ]):
        unique, counts = np.unique(digits, return_counts=True)
        axes[idx].bar(unique, counts)
        axes[idx].set_xlabel('Digit', fontsize=11, fontweight='bold')
        axes[idx].set_ylabel('Frequency', fontsize=11, fontweight='bold')
        axes[idx].set_title(title, fontsize=12, fontweight='bold')
        axes[idx].set_xticks(range(10))
    
    plt.tight_layout()
    plt.savefig('task1_visualizations/individual_digit_distribution.png', dpi=300, bbox_inches='tight')
    print("Saved: task1_visualizations/individual_digit_distribution.png")
    plt.close()
    
    # Preview of image splitting (for Task 4)
    print("\nCreating image splitting preview...")
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle('Image Splitting: Original vs Three Digits', fontsize=16, fontweight='bold')
    
    # Show 2 examples
    for row in range(2):
        sample_idx = np.random.choice(len(data_loader.X_train))
        img = data_loader.X_train[sample_idx]
        label = data_loader.y_train[sample_idx]
        
        # Original image
        axes[row, 0].imshow(img, cmap='gray')
        axes[row, 0].set_title(f'Original\nLabel: {label}', fontsize=11, fontweight='bold')
        axes[row, 0].axis('off')
        
        # Split into three parts (roughly)
        width = img.shape[1] // 3
        for i in range(3):
            digit_img = img[:, i*width:(i+1)*width]
            axes[row, i+1].imshow(digit_img, cmap='gray')
            axes[row, i+1].set_title(f'Digit {i+1}: {label[i]}', fontsize=11, fontweight='bold')
            axes[row, i+1].axis('off')
    
    plt.tight_layout()
    plt.savefig('task1_visualizations/image_splitting_preview.png', dpi=300, bbox_inches='tight')
    print("Saved: task1_visualizations/image_splitting_preview.png")
    plt.close()
    
    print("\nTask 1 completed!")


def task2_baseline_models(data_loader):
    """
    Task 2: Train baseline models
    - Logistic Regression (flattened images)
    - Basic CNN
    """
    print("\n" + "="*80)
    print("TASK 2: BASELINE MODELS")
    print("="*80 + "\n")
    
    os.makedirs('task2_results', exist_ok=True)
    
    # Prepare data for both models
    # Flatten for Logistic Regression
    X_train_flat = data_loader.X_train.reshape(len(data_loader.X_train), -1)
    X_val_flat = data_loader.X_val.reshape(len(data_loader.X_val), -1)
    X_test_flat = data_loader.X_test.reshape(len(data_loader.X_test), -1)
    
    # Encode labels as integers
    from sklearn.preprocessing import LabelEncoder
    label_encoder = LabelEncoder()
    label_encoder.fit(data_loader.y_train)
    
    y_train_encoded = label_encoder.transform(data_loader.y_train)
    y_val_encoded = label_encoder.transform(data_loader.y_val)
    y_test_encoded = label_encoder.transform(data_loader.y_test)
    
    num_classes = len(label_encoder.classes_)
    print(f"Number of classes: {num_classes}")
    
    # Logistic Regression
    print("\n" + "-"*80)
    print("Training Logistic Regression...")
    print("-"*80)
    
    lr_model = LogisticRegression(max_iter=100, random_state=42, verbose=1)
    lr_model.fit(X_train_flat, y_train_encoded)
    
    lr_pred_test = lr_model.predict(X_test_flat)
    lr_acc = accuracy_score(y_test_encoded, lr_pred_test)
    lr_f1 = f1_score(y_test_encoded, lr_pred_test, average='weighted', zero_division=0)
    
    print(f"\nLogistic Regression Results:")
    print(f"  Test Accuracy: {lr_acc:.4f}")
    print(f"  Test F1 Score: {lr_f1:.4f}")
    
    # CNN
    print("\n" + "-"*80)
    print("Building and training CNN...")
    print("-"*80)
    
    # Reshape for CNN (need explicit channel dimension)
    X_train_cnn = data_loader.X_train.reshape(-1, 84, 84, 1)
    X_val_cnn = data_loader.X_val.reshape(-1, 84, 84, 1)
    X_test_cnn = data_loader.X_test.reshape(-1, 84, 84, 1)
    
    # One-hot encode labels for neural network
    y_train_oh = to_categorical(y_train_encoded, num_classes)
    y_val_oh = to_categorical(y_val_encoded, num_classes)
    y_test_oh = to_categorical(y_test_encoded, num_classes)
    
    # Build CNN
    cnn_model = models.Sequential([
        # First conv block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(84, 84, 1)),
        layers.MaxPooling2D((2, 2)),
        
        # Second conv block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Third conv block
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Dense layers
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    cnn_model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\nCNN Architecture:")
    cnn_model.summary()
    
    # Train CNN
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    history = cnn_model.fit(
        X_train_cnn, y_train_oh,
        batch_size=128,
        epochs=20,
        validation_data=(X_val_cnn, y_val_oh),
        callbacks=[early_stop],
        verbose=1
    )
    
    # Evaluate CNN
    cnn_loss, cnn_acc = cnn_model.evaluate(X_test_cnn, y_test_oh, verbose=0)
    cnn_pred = np.argmax(cnn_model.predict(X_test_cnn, verbose=0), axis=1)
    cnn_f1 = f1_score(y_test_encoded, cnn_pred, average='weighted', zero_division=0)
    
    print(f"\nCNN Results:")
    print(f"  Test Accuracy: {cnn_acc:.4f}")
    print(f"  Test F1 Score: {cnn_f1:.4f}")
    
    # Plot training history
    print("\nCreating training history plots...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Accuracy
    ax1.plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax1.set_title('CNN Training History - Accuracy', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True)
    
    # Loss
    ax2.plot(history.history['loss'], label='Train Loss', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Loss', fontsize=12, fontweight='bold')
    ax2.set_title('CNN Training History - Loss', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('task2_results/cnn_training_history.png', dpi=300, bbox_inches='tight')
    print("Saved: task2_results/cnn_training_history.png")
    plt.close()
    
    # Compare models
    print("\nCreating model comparison plot...")
    models_names = ['Logistic Regression', 'CNN']
    accuracies = [lr_acc, cnn_acc]
    f1_scores = [lr_f1, cnn_f1]
    
    x = np.arange(len(models_names))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width/2, accuracies, width, label='Test Accuracy')
    ax.bar(x + width/2, f1_scores, width, label='Test F1 Score')
    
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models_names)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('task2_results/model_comparison.png', dpi=300, bbox_inches='tight')
    print("Saved: task2_results/model_comparison.png")
    plt.close()
    
    # Save CNN model
    cnn_model.save('task2_results/baseline_cnn.h5')
    print("\nSaved CNN model to task2_results/baseline_cnn.h5")
    
    print("\nTask 2 completed!")
    
    return {
        'lr_model': lr_model,
        'cnn_model': cnn_model,
        'label_encoder': label_encoder,
        'lr_acc': lr_acc,
        'cnn_acc': cnn_acc,
        'history': history
    }


def task3_improve_model(data_loader, task2_results):
    """
    Task 3: Improve the CNN using:
    1. Data augmentation
    2. Deeper architecture with Batch Normalization
    """
    print("\n" + "="*80)
    print("TASK 3: MODEL IMPROVEMENTS")
    print("="*80 + "\n")
    
    os.makedirs('task3_results', exist_ok=True)
    
    # Prepare data
    X_train = data_loader.X_train.reshape(-1, 84, 84, 1)
    X_val = data_loader.X_val.reshape(-1, 84, 84, 1)
    X_test = data_loader.X_test.reshape(-1, 84, 84, 1)
    
    # Encode labels
    label_encoder = task2_results['label_encoder']
    y_train_encoded = label_encoder.transform(data_loader.y_train)
    y_val_encoded = label_encoder.transform(data_loader.y_val)
    y_test_encoded = label_encoder.transform(data_loader.y_test)
    
    num_classes = len(label_encoder.classes_)
    
    y_train_oh = to_categorical(y_train_encoded, num_classes)
    y_val_oh = to_categorical(y_val_encoded, num_classes)
    y_test_oh = to_categorical(y_test_encoded, num_classes)
    
    baseline_acc = task2_results['cnn_acc']
    
    # Improvement 1: Data Augmentation
    print("\n" + "-"*80)
    print("Training with Data Augmentation...")
    print("-"*80)
    
    # Create augmentation generator
    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1
    )
    
    # Use same architecture as baseline
    model_aug = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(84, 84, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model_aug.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    # Train with augmentation
    history_aug = model_aug.fit(
        datagen.flow(X_train, y_train_oh, batch_size=128),
        steps_per_epoch=len(X_train) // 128,
        epochs=20,
        validation_data=(X_val, y_val_oh),
        callbacks=[early_stop],
        verbose=1
    )
    
    _, acc_aug = model_aug.evaluate(X_test, y_test_oh, verbose=0)
    print(f"Test Accuracy with Data Augmentation: {acc_aug:.4f}")
    
    # Improvement 2: Deeper architecture with BatchNorm
    print("\n" + "-"*80)
    print("Training Deeper CNN with Batch Normalization...")
    print("-"*80)
    
    model_deep = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(84, 84, 1)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 2
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 3
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Dense layers
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model_deep.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\nDeeper CNN Architecture:")
    model_deep.summary()
    
    history_deep = model_deep.fit(
        X_train, y_train_oh,
        batch_size=128,
        epochs=25,
        validation_data=(X_val, y_val_oh),
        callbacks=[early_stop],
        verbose=1
    )
    
    _, acc_deep = model_deep.evaluate(X_test, y_test_oh, verbose=0)
    print(f"Test Accuracy with Deeper CNN + BatchNorm: {acc_deep:.4f}")
    
    # Plot all training histories
    print("\nCreating training history comparisons...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Data Augmentation - Accuracy
    axes[0, 0].plot(history_aug.history['accuracy'], label='Train', linewidth=2)
    axes[0, 0].plot(history_aug.history['val_accuracy'], label='Val', linewidth=2)
    axes[0, 0].set_title('CNN + Data Augmentation - Accuracy', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Data Augmentation - Loss
    axes[0, 1].plot(history_aug.history['loss'], label='Train', linewidth=2)
    axes[0, 1].plot(history_aug.history['val_loss'], label='Val', linewidth=2)
    axes[0, 1].set_title('CNN + Data Augmentation - Loss', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Deeper CNN - Accuracy
    axes[1, 0].plot(history_deep.history['accuracy'], label='Train', linewidth=2)
    axes[1, 0].plot(history_deep.history['val_accuracy'], label='Val', linewidth=2)
    axes[1, 0].set_title('Deeper CNN + BatchNorm - Accuracy', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Deeper CNN - Loss
    axes[1, 1].plot(history_deep.history['loss'], label='Train', linewidth=2)
    axes[1, 1].plot(history_deep.history['val_loss'], label='Val', linewidth=2)
    axes[1, 1].set_title('Deeper CNN + BatchNorm - Loss', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('task3_results/training_histories.png', dpi=300, bbox_inches='tight')
    print("Saved: task3_results/training_histories.png")
    plt.close()
    
    # Compare all models
    print("\nCreating improvement comparison...")
    model_names = ['Baseline CNN', 'CNN + Data Augmentation', 'Deeper CNN + BatchNorm']
    accuracies = [baseline_acc, acc_aug, acc_deep]
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(model_names, accuracies, color=['#3498db', '#e74c3c', '#2ecc71'])
    plt.ylabel('Test Accuracy', fontsize=12, fontweight='bold')
    plt.xlabel('Model', fontsize=12, fontweight='bold')
    plt.title('Model Improvement Comparison', fontsize=14, fontweight='bold')
    plt.xticks(rotation=15, ha='right')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('task3_results/improvement_comparison.png', dpi=300, bbox_inches='tight')
    print("Saved: task3_results/improvement_comparison.png")
    plt.close()
    
    # Save best model
    best_model = model_deep if acc_deep > acc_aug else model_aug
    best_acc = max(acc_deep, acc_aug)
    best_model.save('task3_results/improved_model.h5')
    print(f"\nSaved best improved model (accuracy: {best_acc:.4f})")
    
    print("\nTask 3 completed!")
    
    return {
        'model_aug': model_aug,
        'model_deep': model_deep,
        'acc_aug': acc_aug,
        'acc_deep': acc_deep,
        'best_model': best_model,
        'best_acc': best_acc
    }


def task4_split_image_approach(data_loader):
    """
    Task 4: Split images into three parts and train separate digit classifiers
    """
    print("\n" + "="*80)
    print("TASK 4: SPLIT IMAGE APPROACH")
    print("="*80 + "\n")
    
    os.makedirs('task4_results', exist_ok=True)
    
    def split_image(images):
        """Split 84x84 images into three 28x28 images"""
        # Split horizontally into 3 parts
        digit1 = images[:, :, 0:28, :]
        digit2 = images[:, :, 28:56, :]
        digit3 = images[:, :, 56:84, :]
        
        return digit1, digit2, digit3
    
    # Prepare data
    X_train = data_loader.X_train.reshape(-1, 84, 84, 1)
    X_val = data_loader.X_val.reshape(-1, 84, 84, 1)
    X_test = data_loader.X_test.reshape(-1, 84, 84, 1)
    
    print("Splitting images into three parts...")
    X_train_d1, X_train_d2, X_train_d3 = split_image(X_train)
    X_val_d1, X_val_d2, X_val_d3 = split_image(X_val)
    X_test_d1, X_test_d2, X_test_d3 = split_image(X_test)
    
    print(f"Split image shape: {X_train_d1.shape}")
    
    # Resize from (N, 84, 28, 1) to (N, 28, 28, 1)
    def resize_batch(images):
        """Resize batch from 84x28 to 28x28"""
        resized = np.zeros((images.shape[0], 28, 28, 1), dtype=np.float32)
        for i in range(len(images)):
            resized[i, :, :, 0] = sk_resize(images[i, :, :, 0], (28, 28), anti_aliasing=True)
        return resized
    
    print("Resizing split images to 28x28...")
    X_train_d1 = resize_batch(X_train_d1)
    X_train_d2 = resize_batch(X_train_d2)
    X_train_d3 = resize_batch(X_train_d3)
    
    X_val_d1 = resize_batch(X_val_d1)
    X_val_d2 = resize_batch(X_val_d2)
    X_val_d3 = resize_batch(X_val_d3)
    
    X_test_d1 = resize_batch(X_test_d1)
    X_test_d2 = resize_batch(X_test_d2)
    X_test_d3 = resize_batch(X_test_d3)
    
    print(f"Resized image shape: {X_train_d1.shape}")
    
    # Extract individual digit labels
    def extract_digit_labels(labels_str, digit_pos):
        """Extract specific digit from string labels"""
        return np.array([int(label[digit_pos]) for label in labels_str])
    
    y_train_d1 = extract_digit_labels(data_loader.y_train, 0)
    y_train_d2 = extract_digit_labels(data_loader.y_train, 1)
    y_train_d3 = extract_digit_labels(data_loader.y_train, 2)
    
    y_val_d1 = extract_digit_labels(data_loader.y_val, 0)
    y_val_d2 = extract_digit_labels(data_loader.y_val, 1)
    y_val_d3 = extract_digit_labels(data_loader.y_val, 2)
    
    y_test_d1 = extract_digit_labels(data_loader.y_test, 0)
    y_test_d2 = extract_digit_labels(data_loader.y_test, 1)
    y_test_d3 = extract_digit_labels(data_loader.y_test, 2)
    
    # Convert to one-hot (10 classes for each digit)
    y_train_d1_oh = to_categorical(y_train_d1, 10)
    y_train_d2_oh = to_categorical(y_train_d2, 10)
    y_train_d3_oh = to_categorical(y_train_d3, 10)
    
    y_val_d1_oh = to_categorical(y_val_d1, 10)
    y_val_d2_oh = to_categorical(y_val_d2, 10)
    y_val_d3_oh = to_categorical(y_val_d3, 10)
    
    y_test_d1_oh = to_categorical(y_test_d1, 10)
    y_test_d2_oh = to_categorical(y_test_d2, 10)
    y_test_d3_oh = to_categorical(y_test_d3, 10)
    
    # Build single digit CNN model
    def create_single_digit_cnn():
        """Simple CNN for single digit classification (28x28 -> 10 classes)"""
        model = models.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
            layers.MaxPooling2D((2, 2)),
            
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(10, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    # Train three separate models
    print("\n" + "-"*80)
    print("Training Digit 1 Classifier")
    print("-"*80)
    model_digit1 = create_single_digit_cnn()
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    history_d1 = model_digit1.fit(
        X_train_d1, y_train_d1_oh,
        batch_size=128,
        epochs=15,
        validation_data=(X_val_d1, y_val_d1_oh),
        callbacks=[early_stop],
        verbose=1
    )
    
    print("\n" + "-"*80)
    print("Training Digit 2 Classifier")
    print("-"*80)
    model_digit2 = create_single_digit_cnn()
    
    history_d2 = model_digit2.fit(
        X_train_d2, y_train_d2_oh,
        batch_size=128,
        epochs=15,
        validation_data=(X_val_d2, y_val_d2_oh),
        callbacks=[early_stop],
        verbose=1
    )
    
    print("\n" + "-"*80)
    print("Training Digit 3 Classifier")
    print("-"*80)
    model_digit3 = create_single_digit_cnn()
    
    history_d3 = model_digit3.fit(
        X_train_d3, y_train_d3_oh,
        batch_size=128,
        epochs=15,
        validation_data=(X_val_d3, y_val_d3_oh),
        callbacks=[early_stop],
        verbose=1
    )
    
    # Evaluate individual digit accuracies
    _, acc_d1 = model_digit1.evaluate(X_test_d1, y_test_d1_oh, verbose=0)
    _, acc_d2 = model_digit2.evaluate(X_test_d2, y_test_d2_oh, verbose=0)
    _, acc_d3 = model_digit3.evaluate(X_test_d3, y_test_d3_oh, verbose=0)
    
    print("\n" + "="*80)
    print("INDIVIDUAL DIGIT ACCURACIES")
    print("="*80)
    print(f"Digit 1 Test Accuracy: {acc_d1:.4f}")
    print(f"Digit 2 Test Accuracy: {acc_d2:.4f}")
    print(f"Digit 3 Test Accuracy: {acc_d3:.4f}")
    
    # Combine predictions
    print("\nCombining predictions to form 3-digit labels...")
    pred_d1 = np.argmax(model_digit1.predict(X_test_d1, verbose=0), axis=1)
    pred_d2 = np.argmax(model_digit2.predict(X_test_d2, verbose=0), axis=1)
    pred_d3 = np.argmax(model_digit3.predict(X_test_d3, verbose=0), axis=1)
    
    # Create combined predictions
    combined_pred = np.array([f"{d1}{d2}{d3}" for d1, d2, d3 in zip(pred_d1, pred_d2, pred_d3)])
    
    # Calculate exact match accuracy
    exact_match_acc = np.mean(combined_pred == data_loader.y_test)
    
    print(f"\nCombined 3-Digit Exact Match Accuracy: {exact_match_acc:.4f}")
    
    # Calculate per-digit accuracy
    def calculate_per_digit_accuracy(true_labels, pred_labels):
        """Calculate average per-digit accuracy"""
        correct_digits = 0
        total_digits = len(true_labels) * 3
        
        for true, pred in zip(true_labels, pred_labels):
            for i in range(3):
                if true[i] == pred[i]:
                    correct_digits += 1
        
        return correct_digits / total_digits
    
    per_digit_acc = calculate_per_digit_accuracy(data_loader.y_test, combined_pred)
    print(f"Per-Digit Accuracy: {per_digit_acc:.4f}")
    
    # Visualize some predictions
    print("\nVisualizing predictions...")
    fig, axes = plt.subplots(3, 5, figsize=(15, 9))
    fig.suptitle('Split Image Predictions', fontsize=16, fontweight='bold')
    
    random_indices = np.random.choice(len(X_test), 15, replace=False)
    
    for idx, ax in enumerate(axes.flat):
        img_idx = random_indices[idx]
        img = X_test[img_idx].squeeze()
        true_label = data_loader.y_test[img_idx]
        pred_label = combined_pred[img_idx]
        
        ax.imshow(img, cmap='gray')
        color = 'green' if true_label == pred_label else 'red'
        ax.set_title(f'True: {true_label}\nPred: {pred_label}', 
                     fontsize=10, fontweight='bold', color=color)
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('task4_results/split_predictions.png', dpi=300, bbox_inches='tight')
    print("Saved: task4_results/split_predictions.png")
    plt.close()
    
    # Save models
    model_digit1.save('task4_results/digit1_model.h5')
    model_digit2.save('task4_results/digit2_model.h5')
    model_digit3.save('task4_results/digit3_model.h5')
    
    print("\nTask 4 completed!")
    
    return {
        'model_digit1': model_digit1,
        'model_digit2': model_digit2,
        'model_digit3': model_digit3,
        'exact_match_acc': exact_match_acc,
        'per_digit_acc': per_digit_acc
    }


if __name__ == "__main__":
    print("="*80)
    print("TRIPLE-MNIST ASSIGNMENT - TASKS 1-4")
    print("Youssef Baya - 202244950")
    print("="*80)
    
    # Configuration
    DATA_PATH = "triple_mnist"  # Change this to your dataset path
    MAX_SAMPLES_PER_CLASS = None  # Set to None for full dataset, or a number for testing
    
    # Step 1: Load dataset
    print("\nStep 1: Loading dataset...")
    data_loader = TripleMNISTDataLoader(DATA_PATH, MAX_SAMPLES_PER_CLASS)
    
    # Execute tasks
    task1_explore_data(data_loader)
    
    task2_results = task2_baseline_models(data_loader)
    
    task3_results = task3_improve_model(data_loader, task2_results)
    
    task4_results = task4_split_image_approach(data_loader)
    
    print("\n" + "="*80)
    print("ALL TASKS COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"\nBest results:")
    print(f"  Task 2 CNN: {task2_results['cnn_acc']:.4f}")
    print(f"  Task 3 Best: {task3_results['best_acc']:.4f}")
    print(f"  Task 4 Exact Match: {task4_results['exact_match_acc']:.4f}")
    print(f"  Task 4 Per-Digit: {task4_results['per_digit_acc']:.4f}")
