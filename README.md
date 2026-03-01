# Quick Draw MLP Classification

Deep Learning assignment for classifying Quick Draw doodles using Multi-Layer Perceptrons.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Models

Train each model (Pancake, Tower, Champion):

```bash
# Train Pancake model (Part A: Wide & Shallow)
python main.py --train --model pancake

# Train Tower model (Part B: Deep & Narrow)
python main.py --train --model tower

# Train Champion model (Part C: Best for Leaderboard)
python main.py --train --model champion
```

**What happens during training:**
- Model trains on 48,000 samples, validates on 12,000
- Early stopping prevents overfitting (stops if no improvement for 10 epochs)
- Best model checkpoint saved automatically
- Training history saved to `results/{model}_history.json`

### 3. Compare Models

```bash
python main.py --compare
```

**Generates:**
- Confusion matrices for each model
- Comparison table with parameters and accuracy
- Identifies top 2 most confused class pairs

### 4. Visualize Results

```bash
python main.py --visualize
```

**Creates plots:**
- `results/training_curves.png` - Compare all models
- `results/overfitting_analysis.png` - Train-val gap
- `results/{model}_curves.png` - Individual model curves

### 5. Generate Test Predictions

```bash
python main.py --inference --model champion
```



