# CRISPR Guide RNA Efficiency Predictor

## Project Overview
This project develops a deep learning model to predict the on-target efficiency of CRISPR guide RNAs (gRNAs) by integrating sequence features and epigenetic context. Accurate efficiency prediction minimizes trial-and-error in gene editing experiments, accelerating research in therapeutics, agriculture, and synthetic biology.

## Features
- **Sequence Encoding**: One-hot encoding of 23-mer gRNA sequences (20nt guide + 3nt PAM), along with GC content and melting temperature (Tm) estimations.
- **Epigenetic Context**: Integration of chromatin accessibility scores and other potential epigenetic marks as features.
- **Deep Learning Architectures**: Contains implementations of both Convolutional Neural Network (CNN) and Transformer models for efficiency prediction.
- **CLI for Prediction**: Easy-to-use command line interface to predict efficiency of novel guides.

## Repository Structure
- `src/data/`: Data loading and mock data generation (`dataset.py`).
- `src/features/`: Feature engineering scripts for sequence (`sequence.py`) and epigenetic (`epigenetic.py`) data.
- `src/models/`: PyTorch model implementations (`cnn_predict.py`, `transformer_predict.py`).
- `src/train.py`: Main training, validation, and evaluation loop.
- `predict.py`: Command-line tool for inference.

## Installation & Setup
1. Clone the repository and navigate to the project directory:
   ```bash
   git clone https://github.com/psMDHamdan/CRISPR-Guide-RNA-Efficiency-Predictor.git
   cd CRISPR-Guide-RNA-Efficiency-Predictor
   ```

2. Create a virtual environment and activate it:
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Training the Model
To generate mock data and train the model, run:
```bash
python src/train.py
```
This will train the model and save the best weights to `models/best_model.pth`.

### Making a Prediction
Use the `predict.py` script to predict the efficiency of a sequence. You must provide a 23-mer sequence (20nt guide + 3nt PAM).
```bash
python predict.py --sequence "ATCGATCGATCGATCGATCGTGG" --accessibility 0.8
```

## Tech Stack
- Python
- PyTorch
- Pandas
- NumPy
- Scikit-learn
- Biopython
