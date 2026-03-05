import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import time
from tqdm import tqdm
import json

from models.slowfast_lsf import SlowFastLSF
from video_preprocessing import extract_frames

from dataset_loader import LSFBVideoDataset

def train_model(num_epochs=50, batch_size=4, lr=0.001, split='mini_sample'):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load dataset
    try:
        train_dataset = LSFBVideoDataset(root_dir='data/lsfb_isol', split=split)
        num_classes = len(train_dataset.sign_to_index)
        
        # Split train/val (simple split for prototype)
        train_size = int(0.8 * len(train_dataset))
        val_size = len(train_dataset) - train_size
        train_subset, val_subset = torch.utils.data.random_split(train_dataset, [train_size, val_size])
        
        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=2)
        
        # Initialize model
        model = SlowFastLSF(num_classes=num_classes).to(device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        
        print(f"Training pipeline initialized for {num_classes} classes.")
        
        # Training loop
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc = validate(model, val_loader, criterion, device)
            
            scheduler.step(val_loss)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                os.makedirs('models', exist_ok=True)
                torch.save(model.state_dict(), 'models/slowfast_lsf_best.pth')
                print("Saved best model weights.")
                
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please ensure the dataset is downloaded using download_dataset.py.")

if __name__ == "__main__":
    train_model(num_epochs=10, batch_size=4, split='mini_sample')
