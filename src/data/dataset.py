import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
import sys
import os

# Add src to path to allow importing internal modules if run directly
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from src.features.sequence import encode_sequence, calculate_gc_content, calculate_tm
from src.features.epigenetic import extract_epigenetic_features
import os

class CRISPRDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        """
        Args:
            csv_file (string): Path to the csv file with annotations.
                Expected columns: 'sequence', 'chromatin_accessibility', 'efficiency'
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.data_frame = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        sequence_str = self.data_frame.iloc[idx]['sequence']
        
        # Extract features
        seq_encoded = encode_sequence(sequence_str).astype(np.float32)
        gc_content = np.array([calculate_gc_content(sequence_str)], dtype=np.float32)
        tm = np.array([calculate_tm(sequence_str)], dtype=np.float32)
        
        row = self.data_frame.iloc[idx]
        epigenetic = extract_epigenetic_features(row)
        
        # Combine scalar features with epigenetic
        additional_features = np.concatenate([gc_content, tm, epigenetic])
        
        efficiency = np.array([self.data_frame.iloc[idx]['efficiency']], dtype=np.float32)

        sample = {
            'sequence_encoded': seq_encoded, 
            'additional_features': additional_features, 
            'efficiency': efficiency,
            'sequence_str': sequence_str
        }

        if self.transform:
            sample = self.transform(sample)

        return sample

def generate_mock_data(output_path, num_samples=1000):
    """Generates a mock dataset for testing."""
    np.random.seed(42)
    bases = ['A', 'C', 'G', 'T']
    
    # Generate random 23-mer sequences (20nt guide + 3nt PAM)
    sequences = [''.join(np.random.choice(bases, 23)) for _ in range(num_samples)]
    
    # Mock chromatin accessibility [0, 1]
    accessibility = np.random.rand(num_samples)
    
    # Mock efficiency score (partially dependent on GC content and accessibility to make it learnable)
    efficiencies = []
    for seq, acc in zip(sequences, accessibility):
        gc_content = (seq.count('G') + seq.count('C')) / len(seq)
        # Random efficiency with some correlation to GC and accessibility
        eff = 0.3 * gc_content + 0.4 * acc + 0.3 * np.random.rand()
        efficiencies.append(eff)
        
    df = pd.DataFrame({
        'sequence': sequences,
        'chromatin_accessibility': accessibility,
        'efficiency': efficiencies
    })
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Mock data saved to {output_path}")

if __name__ == '__main__':
    # When run as a script, generate some mock data
    generate_mock_data('data/mock_crispr_data.csv')
