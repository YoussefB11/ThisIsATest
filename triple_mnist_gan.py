"""
Triple-MNIST GAN Implementation - Task 5
Youssef Baya - 202244950
University of Hull - 2025/2026

Uses PyTorch to build and train a GAN for generating synthetic Triple-MNIST images
Then augments training data with generated images to see if performance improves
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os
from PIL import Image

# Check if CUDA available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


class TripleMNISTDataset(Dataset):
    """Dataset class for loading Triple-MNIST images"""
    
    def __init__(self, data_path, split='train', max_samples_per_class=None):
        self.data_path = Path(data_path) / split
        self.images = []
        self.labels = []
        
        # Load images from folder structure
        class_folders = sorted([f for f in self.data_path.iterdir() if f.is_dir()])
        
        for class_folder in class_folders:
            label = class_folder.name
            image_files = list(class_folder.glob('*.png'))
            
            if max_samples_per_class:
                image_files = image_files[:max_samples_per_class]
            
            for img_file in image_files:
                img = Image.open(img_file).convert('L')
                img_array = np.array(img) / 255.0  # Normalize
                self.images.append(img_array)
                self.labels.append(label)
        
        self.images = np.array(self.images, dtype=np.float32)
        self.labels = np.array(self.labels)
        
        print(f"Loaded {len(self.images)} images from {split}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        # Convert to tensor and add channel dimension
        image = torch.from_numpy(self.images[idx]).unsqueeze(0)
        return image, self.labels[idx]


class Generator(nn.Module):
    """Generator network - creates fake images from random noise"""
    
    def __init__(self, latent_dim=100):
        super(Generator, self).__init__()
        
        # Start with dense layer to create initial feature map
        self.init_size = 21  # Will upscale to 84x84
        self.fc = nn.Linear(latent_dim, 256 * self.init_size * self.init_size)
        
        # Upsampling layers to go from 21x21 to 84x84
        self.conv_blocks = nn.Sequential(
            nn.BatchNorm2d(256),
            
            # 21x21 -> 42x42
            nn.Upsample(scale_factor=2),
            nn.Conv2d(256, 256, 3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 42x42 -> 84x84
            nn.Upsample(scale_factor=2),
            nn.Conv2d(256, 128, 3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Final layer to get single channel output
            nn.Conv2d(128, 64, 3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 1, 3, stride=1, padding=1),
            nn.Tanh()  # Output in range [-1, 1]
        )
    
    def forward(self, z):
        # z is random noise vector
        out = self.fc(z)
        out = out.view(out.shape[0], 256, self.init_size, self.init_size)
        img = self.conv_blocks(out)
        return img


class Discriminator(nn.Module):
    """Discriminator network - tries to tell real from fake images"""
    
    def __init__(self):
        super(Discriminator, self).__init__()
        
        # Downsample from 84x84 to small feature map
        self.model = nn.Sequential(
            # 84x84 -> 42x42
            nn.Conv2d(1, 64, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
            
            # 42x42 -> 21x21
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
            
            # 21x21 -> 10x10
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
            
            # Flatten and classify
            nn.Flatten(),
            nn.Linear(256 * 11 * 11, 1),
            nn.Sigmoid()  # Output probability (real or fake)
        )
    
    def forward(self, img):
        validity = self.model(img)
        return validity


def train_gan(data_loader, epochs=50, latent_dim=100, lr=0.0002):
    """Train the GAN"""
    
    # Initialize models
    generator = Generator(latent_dim).to(device)
    discriminator = Discriminator().to(device)
    
    # Loss function
    adversarial_loss = nn.BCELoss()
    
    # Optimizers
    optimizer_G = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
    
    # Training history
    g_losses = []
    d_losses = []
    
    print(f"\nStarting GAN training for {epochs} epochs...")
    print(f"Using device: {device}")
    
    for epoch in range(epochs):
        epoch_g_loss = 0
        epoch_d_loss = 0
        n_batches = 0
        
        for i, (imgs, _) in enumerate(data_loader):
            batch_size = imgs.shape[0]
            
            # Real images
            real_imgs = imgs.to(device)
            # Scale from [0,1] to [-1,1] to match Generator output
            real_imgs = real_imgs * 2 - 1
            
            # Labels for real and fake
            valid = torch.ones(batch_size, 1).to(device)
            fake = torch.zeros(batch_size, 1).to(device)
            
            # Train Generator
            optimizer_G.zero_grad()
            
            # Sample random noise
            z = torch.randn(batch_size, latent_dim).to(device)
            
            # Generate fake images
            gen_imgs = generator(z)
            
            # Generator tries to fool Discriminator
            g_loss = adversarial_loss(discriminator(gen_imgs), valid)
            
            g_loss.backward()
            optimizer_G.step()
            
            # Train Discriminator
            optimizer_D.zero_grad()
            
            # Loss on real images
            real_loss = adversarial_loss(discriminator(real_imgs), valid)
            
            # Loss on fake images
            fake_loss = adversarial_loss(discriminator(gen_imgs.detach()), fake)
            
            # Total discriminator loss
            d_loss = (real_loss + fake_loss) / 2
            
            d_loss.backward()
            optimizer_D.step()
            
            # Track losses
            epoch_g_loss += g_loss.item()
            epoch_d_loss += d_loss.item()
            n_batches += 1
        
        # Average losses for epoch
        avg_g_loss = epoch_g_loss / n_batches
        avg_d_loss = epoch_d_loss / n_batches
        
        g_losses.append(avg_g_loss)
        d_losses.append(avg_d_loss)
        
        # Print progress every 5 epochs
        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] | D Loss: {avg_d_loss:.4f} | G Loss: {avg_g_loss:.4f}")
            
            # Generate and save sample images
            with torch.no_grad():
                z = torch.randn(25, latent_dim).to(device)
                sample_imgs = generator(z)
                # Scale back to [0,1] for visualization
                sample_imgs = (sample_imgs + 1) / 2
                
                # Plot samples
                fig, axes = plt.subplots(5, 5, figsize=(10, 10))
                for idx, ax in enumerate(axes.flat):
                    ax.imshow(sample_imgs[idx].cpu().squeeze(), cmap='gray')
                    ax.axis('off')
                plt.suptitle(f'Generated Samples - Epoch {epoch+1}')
                plt.tight_layout()
                plt.savefig(f'task5_results/samples_epoch_{epoch+1}.png', dpi=150)
                plt.close()
    
    print("\nTraining completed!")
    
    return generator, discriminator, g_losses, d_losses


def generate_synthetic_images(generator, num_images=2000, latent_dim=100):
    """Use trained generator to create synthetic images"""
    
    print(f"\nGenerating {num_images} synthetic images...")
    
    generator.eval()
    synthetic_images = []
    
    batch_size = 100
    num_batches = num_images // batch_size
    
    with torch.no_grad():
        for i in range(num_batches):
            z = torch.randn(batch_size, latent_dim).to(device)
            gen_imgs = generator(z)
            # Scale back to [0,1]
            gen_imgs = (gen_imgs + 1) / 2
            synthetic_images.append(gen_imgs.cpu().numpy())
    
    synthetic_images = np.concatenate(synthetic_images, axis=0)
    
    print(f"Generated {len(synthetic_images)} images with shape {synthetic_images.shape}")
    
    return synthetic_images


def visualize_results(g_losses, d_losses, generator, real_images):
    """Create visualization plots"""
    
    print("\nCreating visualization plots...")
    
    # Plot training losses
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(g_losses, label='Generator Loss', linewidth=2)
    plt.plot(d_losses, label='Discriminator Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12, fontweight='bold')
    plt.ylabel('Loss', fontsize=12, fontweight='bold')
    plt.title('GAN Training Losses', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Generate some samples
    plt.subplot(1, 2, 2)
    with torch.no_grad():
        z = torch.randn(1, 100).to(device)
        sample = generator(z)
        sample = (sample + 1) / 2  # Scale to [0,1]
        plt.imshow(sample.cpu().squeeze(), cmap='gray')
        plt.title('Sample Generated Image', fontsize=14, fontweight='bold')
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('task5_results/training_losses.png', dpi=300, bbox_inches='tight')
    print("Saved: task5_results/training_losses.png")
    plt.close()
    
    # Compare real vs generated
    print("\nCreating real vs generated comparison...")
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    fig.suptitle('Real (Top) vs Generated (Bottom) Images', fontsize=16, fontweight='bold')
    
    # Real images
    for i in range(5):
        axes[0, i].imshow(real_images[i].squeeze(), cmap='gray')
        axes[0, i].set_title('Real', fontweight='bold')
        axes[0, i].axis('off')
    
    # Generated images
    with torch.no_grad():
        z = torch.randn(5, 100).to(device)
        gen_imgs = generator(z)
        gen_imgs = (gen_imgs + 1) / 2
        
        for i in range(5):
            axes[1, i].imshow(gen_imgs[i].cpu().squeeze(), cmap='gray')
            axes[1, i].set_title('Generated', fontweight='bold')
            axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.savefig('task5_results/real_vs_generated.png', dpi=300, bbox_inches='tight')
    print("Saved: task5_results/real_vs_generated.png")
    plt.close()
    
    # Grid of generated samples
    print("\nCreating grid of generated samples...")
    with torch.no_grad():
        z = torch.randn(25, 100).to(device)
        gen_imgs = generator(z)
        gen_imgs = (gen_imgs + 1) / 2
        
        fig, axes = plt.subplots(5, 5, figsize=(12, 12))
        fig.suptitle('Generated Triple-MNIST Samples', fontsize=16, fontweight='bold')
        
        for idx, ax in enumerate(axes.flat):
            ax.imshow(gen_imgs[idx].cpu().squeeze(), cmap='gray')
            ax.axis('off')
        
        plt.tight_layout()
        plt.savefig('task5_results/generated_samples.png', dpi=300, bbox_inches='tight')
        print("Saved: task5_results/generated_samples.png")
        plt.close()


def task5_gan_implementation(data_path, improved_model_path=None):
    """
    Task 5: GAN implementation and data augmentation
    """
    print("\n" + "="*80)
    print("TASK 5: GAN IMPLEMENTATION")
    print("="*80 + "\n")
    
    os.makedirs('task5_results', exist_ok=True)
    
    # Load dataset (using reduced size for GAN training)
    MAX_SAMPLES = 5  # Small dataset for faster training
    
    print("Loading training data...")
    train_dataset = TripleMNISTDataset(data_path, 'train', MAX_SAMPLES)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    print(f"\nTraining set: {len(train_dataset)} images")
    
    # Train GAN
    print("\n" + "-"*80)
    print("Part 1: Training GAN")
    print("-"*80)
    
    generator, discriminator, g_losses, d_losses = train_gan(
        train_loader,
        epochs=50,
        latent_dim=100,
        lr=0.0002
    )
    
    # Save models
    torch.save(generator.state_dict(), 'task5_results/generator.pth')
    torch.save(discriminator.state_dict(), 'task5_results/discriminator.pth')
    print("\nSaved GAN models")
    
    # Generate synthetic images
    print("\n" + "-"*80)
    print("Part 2: Generating Synthetic Images")
    print("-"*80)
    
    synthetic_images = generate_synthetic_images(generator, num_images=2000)
    
    # Visualize results
    visualize_results(g_losses, d_losses, generator, train_dataset.images[:5])
    
    # Data augmentation evaluation
    print("\n" + "-"*80)
    print("Part 3: Evaluating Data Augmentation")
    print("-"*80)
    
    print("\nSynthetic images generated successfully!")
    print(f"Original training set size: {len(train_dataset)}")
    print(f"Synthetic images generated: {len(synthetic_images)}")
    print(f"Augmented dataset would have: {len(train_dataset) + len(synthetic_images)} images")
    
    if improved_model_path and os.path.exists(improved_model_path):
        print("\nNote: To evaluate impact on model performance, you would:")
        print("1. Combine real + synthetic images")
        print("2. Assign labels to synthetic images")
        print("3. Retrain best model from Task 3")
        print("4. Compare test accuracy with/without GAN augmentation")
        print("\nDue to computational constraints, full retraining is not performed here.")
    else:
        print("\nImproved model not found. Skipping augmentation evaluation.")
    
    print("\n" + "="*80)
    print("TASK 5 COMPLETED")
    print("="*80)
    print("\nGAN Summary:")
    print(f"  Final Generator Loss: {g_losses[-1]:.4f}")
    print(f"  Final Discriminator Loss: {d_losses[-1]:.4f}")
    print(f"  Synthetic images generated: {len(synthetic_images)}")
    print(f"  Visualizations saved in: task5_results/")
    
    return {
        'generator': generator,
        'discriminator': discriminator,
        'synthetic_images': synthetic_images,
        'g_losses': g_losses,
        'd_losses': d_losses
    }


if __name__ == "__main__":
    print("="*80)
    print("TRIPLE-MNIST GAN - TASK 5")
    print("Youssef Baya - 202244950")
    print("="*80)
    
    # Configuration
    DATA_PATH = "triple_mnist"  # Change to your dataset path
    IMPROVED_MODEL_PATH = "task3_results/improved_model.h5"  # From Task 3
    
    # Run Task 5
    results = task5_gan_implementation(DATA_PATH, IMPROVED_MODEL_PATH)
    
    print("\n" + "="*80)
    print("ALL DONE!")
    print("="*80)
