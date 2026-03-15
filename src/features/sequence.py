import numpy as np

def encode_sequence(seq):
    """
    One-hot encodes a DNA sequence.
    Args:
        seq (str): DNA sequence.
    Returns:
        np.ndarray: One-hot encoded sequence (4 x L).
    """
    mapping = {'A': [1, 0, 0, 0],
               'C': [0, 1, 0, 0],
               'G': [0, 0, 1, 0],
               'T': [0, 0, 0, 1],
               'N': [0.25, 0.25, 0.25, 0.25]} # Handle N's
    
    encoded = np.array([mapping.get(base, [0, 0, 0, 0]) for base in seq.upper()])
    return encoded.T # Output shape (4, L)

def calculate_gc_content(seq):
    """Calculates GC content of a sequence."""
    if not seq:
        return 0.0
    seq = seq.upper()
    gc = seq.count('G') + seq.count('C')
    return gc / len(seq)

def calculate_tm(seq):
    """
    Very basic melting temperature approximation.
    Tm = 4 * (G + C) + 2 * (A + T) for length < 14
    Tm = 64.9 + 41 * (G+C-16.4)/(A+T+G+C) for length >= 14
    """
    seq = seq.upper()
    gc = seq.count('G') + seq.count('C')
    at = seq.count('A') + seq.count('T')
    
    if len(seq) < 14:
        return 4 * gc + 2 * at
    else:
        return 64.9 + 41 * (gc - 16.4) / (gc + at) if (gc+at) > 0 else 0.0
