import argparse
import torch
import numpy as np
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from src.features.sequence import encode_sequence, calculate_gc_content, calculate_tm
from src.models.cnn_predict import CRISPR_CNN

def main():
    parser = argparse.ArgumentParser(description="Predict CRISPR gRNA Efficiency")
    parser.add_argument("--sequence", type=str, required=True, help="23-nt gRNA sequence + PAM (e.g., ATCG...)")
    parser.add_argument("--accessibility", type=float, default=0.5, help="Chromatin accessibility score (0.0 to 1.0)")
    parser.add_argument("--model_path", type=str, default="models/best_model.pth", help="Path to trained model weights")
    args = parser.parse_args()
    
    seq = args.sequence.upper()
    if len(seq) != 23:
        print(f"Warning: Expected 23-nt sequence, got {len(seq)}.")
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Extract features
    seq_encoded = encode_sequence(seq).astype(np.float32)
    gc_content = calculate_gc_content(seq)
    tm = calculate_tm(seq)
    
    additional_features = np.array([gc_content, tm, args.accessibility], dtype=np.float32)
    
    # Convert to tensors adding batch dimension
    seq_tensor = torch.tensor(seq_encoded).unsqueeze(0).to(device)
    add_feat_tensor = torch.tensor(additional_features).unsqueeze(0).to(device)
    
    # Load model
    model = CRISPR_CNN().to(device)
    if os.path.exists(args.model_path):
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        model.eval()
    else:
        print(f"Error: Model weights not found at {args.model_path}")
        return
        
    with torch.no_grad():
        prediction = model(seq_tensor, add_feat_tensor)
        
    print(f"--- CRISPR gRNA Efficiency Prediction ---")
    print(f"Sequence: {seq}")
    print(f"GC Content: {gc_content:.2f}")
    print(f"Tm Approx: {tm:.2f} °C")
    print(f"Accessibility: {args.accessibility:.2f}")
    print(f"Predicted Efficiency Score: {prediction.item():.4f}")

if __name__ == "__main__":
    main()
