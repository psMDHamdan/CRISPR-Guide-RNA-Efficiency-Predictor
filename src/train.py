import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from scipy.stats import pearsonr
import numpy as np

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data.dataset import CRISPRDataset, generate_mock_data
from src.models.cnn_predict import CRISPR_CNN
from src.models.transformer_predict import CRISPR_Transformer

def train_model(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    
    for batch in dataloader:
        seq = batch['sequence_encoded'].to(device)
        add_feat = batch['additional_features'].to(device)
        target = batch['efficiency'].to(device)
        
        optimizer.zero_grad()
        output = model(seq, add_feat)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * seq.size(0)
        
    return running_loss / len(dataloader.dataset)

def evaluate_model(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_targets = []
    all_preds = []
    
    with torch.no_grad():
        for batch in dataloader:
            seq = batch['sequence_encoded'].to(device)
            add_feat = batch['additional_features'].to(device)
            target = batch['efficiency'].to(device)
            
            output = model(seq, add_feat)
            loss = criterion(output, target)
            
            running_loss += loss.item() * seq.size(0)
            
            all_targets.append(target.cpu().numpy())
            all_preds.append(output.cpu().numpy())
            
    epoch_loss = running_loss / len(dataloader.dataset)
    all_targets = np.concatenate(all_targets).flatten()
    all_preds = np.concatenate(all_preds).flatten()
    
    # Calculate Pearson correlation
    pearson_corr, _ = pearsonr(all_targets, all_preds)
    
    return epoch_loss, pearson_corr

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Ensure data exists
    data_path = 'data/mock_crispr_data.csv'
    if not os.path.exists(data_path):
        print("Generating mock data...")
        generate_mock_data(data_path, num_samples=5000)
        
    # 2. Load Dataset
    dataset = CRISPRDataset(data_path)
    
    # Train/Val Split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    # 3. Initialize Model (Using CNN by default)
    # model = CRISPR_Transformer().to(device)
    model = CRISPR_CNN().to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    num_epochs = 20
    
    best_val_corr = -1.0
    best_model_path = 'models/best_model.pth'
    os.makedirs('models', exist_ok=True)
    
    print("Starting Training...")
    for epoch in range(num_epochs):
        train_loss = train_model(model, train_loader, criterion, optimizer, device)
        val_loss, val_corr = evaluate_model(model, val_loader, criterion, device)
        
        print(f"Epoch [{epoch+1}/{num_epochs}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val PearsonR: {val_corr:.4f}")
        
        if val_corr > best_val_corr:
            best_val_corr = val_corr
            torch.save(model.state_dict(), best_model_path)
            # print(f"Saved best model with PearsonR: {val_corr:.4f}")
            
    print(f"Training Complete. Best Validation PearsonR: {best_val_corr:.4f}")

if __name__ == '__main__':
    main()
