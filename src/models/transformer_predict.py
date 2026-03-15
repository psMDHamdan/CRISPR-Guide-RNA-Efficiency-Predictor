import torch
import torch.nn as nn
import torch.nn.functional as F

class CRISPR_Transformer(nn.Module):
    def __init__(self, seq_len=23, num_additional_features=3, d_model=64, nhead=4, num_layers=2):
        super(CRISPR_Transformer, self).__init__()
        
        # We project the 4-channel one-hot encoding to d_model dimensions
        self.embedding = nn.Linear(4, d_model)
        
        # Positional encoding (learnable)
        self.pos_encoder = nn.Parameter(torch.randn(1, seq_len, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model*2, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Additional features processing
        self.fc_add = nn.Linear(num_additional_features, 16)
        
        # Final combined layers
        # Transformer output (pooling over length) + additional features
        self.fc_combined = nn.Linear(d_model + 16, 64)
        self.dropout = nn.Dropout(0.2)
        self.out = nn.Linear(64, 1)

    def forward(self, seq, add_feat):
        # seq shape: (batch_size, 4, seq_len)
        # Transpose it to (batch_size, seq_len, 4) for embedding
        seq = seq.transpose(1, 2)
        
        x = self.embedding(seq)
        x = x + self.pos_encoder
        
        x = self.transformer_encoder(x)
        
        # Global average pooling over the sequence dimension
        x = x.mean(dim=1)
        
        # Additional features
        y = F.relu(self.fc_add(add_feat))
        
        # Combine
        combined = torch.cat((x, y), dim=1)
        z = F.relu(self.fc_combined(combined))
        z = self.dropout(z)
        
        output = self.out(z)
        return output
