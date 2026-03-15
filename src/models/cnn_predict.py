import torch
import torch.nn as nn
import torch.nn.functional as F

class CRISPR_CNN(nn.Module):
    def __init__(self, seq_len=23, num_additional_features=3):
        super(CRISPR_CNN, self).__init__()
        
        # Convolutional layers for 1D sequence (4 channels for one-hot A, C, G, T)
        self.conv1 = nn.Conv1d(in_channels=4, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        
        self.pool = nn.MaxPool1d(kernel_size=2)
        
        # The pooling reduces the sequence length. 
        # seq_len=23: after pool1 (kernel 2) -> 11
        pooled_len = seq_len // 2
        
        self.flatten_size = 64 * pooled_len
        
        # Sub-network for sequence
        self.fc_seq = nn.Linear(self.flatten_size, 128)
        self.dropout_seq = nn.Dropout(0.3)
        
        # Sub-network for additional features (GC, Tm, Epigenetic)
        self.fc_add = nn.Linear(num_additional_features, 16)
        
        # Combined network
        self.fc_combined = nn.Linear(128 + 16, 64)
        self.dropout_comb = nn.Dropout(0.2)
        self.out = nn.Linear(64, 1) # Regression output (efficiency score)

    def forward(self, seq, add_feat):
        # seq shape: (batch_size, 4, seq_len)
        x = F.relu(self.bn1(self.conv1(seq)))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        
        x = x.view(-1, self.flatten_size)
        x = F.relu(self.fc_seq(x))
        x = self.dropout_seq(x)
        
        # Additional features branch
        y = F.relu(self.fc_add(add_feat))
        
        # Combine
        combined = torch.cat((x, y), dim=1)
        
        z = F.relu(self.fc_combined(combined))
        z = self.dropout_comb(z)
        
        output = self.out(z)
        return output
