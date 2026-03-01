import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from config import config

# Visualization tools for creating plots required for report


def plot_training_curves(model_names, save_path=None):
    # Plot training/validation curves for all models
    # Creates 4 subplots: loss comparison, accuracy comparison, train loss, train accuracy
    print(f'\n{"="*70}')
    print(f'GENERATING TRAINING CURVES')
    print(f'{"="*70}')
    print(f'Purpose: Visualize training progress and compare models')
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    print(f'\nLoading training histories...')
    for idx, model_name in enumerate(model_names):
        # Load training history for this model
        history_path = os.path.join(config.results_dir, f'{model_name}_history.json')
        
        if not os.path.exists(history_path):
            print(f'  ⚠ Skipping {model_name}: History not found')
            continue
        
        print(f'  ✓ Loaded {model_name} history')
        
        # Read JSON file containing training metrics
        with open(history_path, 'r') as f:
            history = json.load(f)
        
        # Extract metrics
        epochs = history['epochs']
        train_loss = history['train_loss']
        val_loss = history['val_loss']
        train_acc = history['train_acc']
        val_acc = history['val_acc']
        
        color = colors[idx % len(colors)]
        
        # Plot on all 4 subplots
        # Subplot 1: Train vs Val Loss (shows overfitting if val increases while train decreases)
        axes[0, 0].plot(epochs, train_loss, label=f'{model_name.capitalize()} (Train)', 
                       color=color, linestyle='-', linewidth=2)
        axes[0, 0].plot(epochs, val_loss, label=f'{model_name.capitalize()} (Val)', 
                       color=color, linestyle='--', linewidth=2)
        
        # Subplot 2: Train vs Val Accuracy (gap shows overfitting)
        axes[0, 1].plot(epochs, train_acc, label=f'{model_name.capitalize()} (Train)', 
                       color=color, linestyle='-', linewidth=2)
        axes[0, 1].plot(epochs, val_acc, label=f'{model_name.capitalize()} (Val)', 
                       color=color, linestyle='--', linewidth=2)
        
        # Subplot 3: Training loss comparison across models
        axes[1, 0].plot(epochs, train_loss, label=f'{model_name.capitalize()}', 
                       color=color, linewidth=2)
        
        # Subplot 4: Training accuracy comparison across models
        axes[1, 1].plot(epochs, train_acc, label=f'{model_name.capitalize()}', 
                       color=color, linewidth=2)
    
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Loss', fontsize=12)
    axes[0, 0].set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('Accuracy', fontsize=12)
    axes[0, 1].set_title('Training & Validation Accuracy', fontsize=14, fontweight='bold')
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('Training Loss', fontsize=12)
    axes[1, 0].set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].set_xlabel('Epoch', fontsize=12)
    axes[1, 1].set_ylabel('Training Accuracy', fontsize=12)
    axes[1, 1].set_title('Training Accuracy Comparison', fontsize=14, fontweight='bold')
    axes[1, 1].legend(fontsize=10)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path is None:
        save_path = os.path.join(config.results_dir, 'training_curves.png')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'\n✓ Saved training curves: {save_path}')
    print(f'  → Use this plot to compare model performance over time')
    plt.close()


def plot_individual_model_curves(model_name, save_path=None):
    history_path = os.path.join(config.results_dir, f'{model_name}_history.json')
    
    if not os.path.exists(history_path):
        print(f'Error: History file not found for {model_name}')
        return
    
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    epochs = history['epochs']
    train_loss = history['train_loss']
    val_loss = history['val_loss']
    train_acc = history['train_acc']
    val_acc = history['val_acc']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(epochs, train_loss, label='Training Loss', color='#1f77b4', 
                linewidth=2, marker='o', markersize=4)
    axes[0].plot(epochs, val_loss, label='Validation Loss', color='#ff7f0e', 
                linewidth=2, marker='s', markersize=4)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title(f'{model_name.capitalize()} Model - Loss', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(epochs, train_acc, label='Training Accuracy', color='#1f77b4', 
                linewidth=2, marker='o', markersize=4)
    axes[1].plot(epochs, val_acc, label='Validation Accuracy', color='#ff7f0e', 
                linewidth=2, marker='s', markersize=4)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title(f'{model_name.capitalize()} Model - Accuracy', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path is None:
        save_path = os.path.join(config.results_dir, f'{model_name}_curves.png')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'{model_name.capitalize()} curves saved to {save_path}')
    plt.close()


def plot_overfitting_analysis(model_names, save_path=None):
    # Plot train-val accuracy gap over time
    # Gap shows overfitting: larger gap = more overfitting
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    for idx, model_name in enumerate(model_names):
        history_path = os.path.join(config.results_dir, f'{model_name}_history.json')
        
        if not os.path.exists(history_path):
            print(f'Warning: History file not found for {model_name}')
            continue
        
        with open(history_path, 'r') as f:
            history = json.load(f)
        
        epochs = history['epochs']
        train_acc = history['train_acc']
        val_acc = history['val_acc']
        
        # Calculate gap: positive gap = overfitting (train > val)
        # Larger gap = model memorizing training data without generalizing
        gap = [t - v for t, v in zip(train_acc, val_acc)]
        
        color = colors[idx % len(colors)]
        ax.plot(epochs, gap, label=f'{model_name.capitalize()}', 
               color=color, linewidth=2, marker='o', markersize=5)
    
    # Reference line at y=0 (no gap = perfect generalization)
    ax.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5, label='No Gap')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Train-Val Accuracy Gap', fontsize=12)
    ax.set_title('Overfitting Analysis (Train-Val Gap)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path is None:
        save_path = os.path.join(config.results_dir, 'overfitting_analysis.png')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Overfitting analysis saved to {save_path}')
    plt.close()


def create_all_visualizations():
    print('\n' + '='*70)
    print('GENERATING ALL VISUALIZATIONS')
    print('='*70)
    print('Purpose: Create plots for report and analysis\n')
    
    model_names = ['pancake', 'tower', 'champion']
    
    print('Checking for trained models...')
    available_models = []
    for model_name in model_names:
        history_path = os.path.join(config.results_dir, f'{model_name}_history.json')
        if os.path.exists(history_path):
            available_models.append(model_name)
            print(f'  Found: {model_name}')
        else:
            print(f'  Missing: {model_name}')
    
    if not available_models:
        print('\nNo training history found. Please train models first.')
        return
    
    print(f'\nGenerating visualizations for {len(available_models)} model(s)...')
    
    if len(available_models) > 1:
        print('\n[1/3] Creating comparison plots...')
        plot_training_curves(available_models)
        plot_overfitting_analysis(available_models)
    
    print(f'\n[2/3] Creating individual model curves...')
    for model_name in available_models:
        plot_individual_model_curves(model_name)
    
    print(f'\n{"="*70}')
    print('ALL VISUALIZATIONS COMPLETED')
    print('='*70)
    print(f'Generated plots:')
    if len(available_models) > 1:
        print(f'  • results/training_curves.png (comparison)')
        print(f'  • results/overfitting_analysis.png (train-val gap)')
    for model_name in available_models:
        print(f'  • results/{model_name}_curves.png (individual)')
    print('='*70 + '\n')


if __name__ == '__main__':
    create_all_visualizations()
