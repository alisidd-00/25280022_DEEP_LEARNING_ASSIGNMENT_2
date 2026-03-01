import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from config import config
from utils.data_loader import get_data_loaders
from utils.metrics import count_parameters, get_predictions, compute_confusion_matrix, find_most_confused_pairs
from train import load_model_checkpoint

# Model evaluation and comparison

def evaluate_model(model, model_name, save_confusion_matrix=True):
    # Evaluate a single trained model on validation set
    # Returns: dictionary with model metrics
    print(f'\n{"="*60}')
    print(f'EVALUATING {model_name.upper()} MODEL')
    print(f'{"="*60}')
    
    # Step 1: Load trained model from checkpoint
    print(f'\n[1/4] Loading model checkpoint...')
    model, checkpoint = load_model_checkpoint(model, model_name)
    model = model.to(config.device)
    model.eval()  # Set to evaluation mode (disables dropout, uses running BatchNorm stats)
    print(f'      Model loaded from checkpoint (epoch {checkpoint.get("epoch", "N/A")})')
    
    # Step 2: Load validation data
    print(f'\n[2/4] Loading validation data...')
    train_loader, val_loader, class_names = get_data_loaders()
    print(f'      Validation set: {len(val_loader.dataset)} samples')
    print(f'      Model parameters: {count_parameters(model):,}')
    
    # Step 3: Generate predictions on validation set
    print(f'\n[3/4] Generating predictions on validation set...')
    val_predictions, val_labels = get_predictions(model, val_loader, config.device)
    
    # Calculate accuracy 
    val_accuracy = (val_predictions == val_labels).mean()
    print(f'      Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)')
    
    if save_confusion_matrix:
        # Step 4: Generate confusion matrix
        print(f'\n[4/4] Generating confusion matrix...')
        cm = compute_confusion_matrix(val_labels, val_predictions, num_classes=config.num_classes)
        print(f'      Computing confusion between {config.num_classes} classes')
        
        # Create heatmap visualization using seaborn
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',  # annot=True shows numbers in cells
                    xticklabels=class_names, yticklabels=class_names,
                    cbar_kws={'label': 'Count'})
        plt.title(f'Confusion Matrix - {model_name.capitalize()} Model')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        # Save as high-resolution PNG for report
        cm_path = os.path.join(config.results_dir, f'{model_name}_confusion_matrix.png')
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        print(f'      Saved confusion matrix: {cm_path}')
        plt.close()
        
        # Find top 2 most confused pairs (required for assignment Part D)
        confused_pairs = find_most_confused_pairs(cm, class_names, top_k=2)
        
        print(f'\n      Top 2 Most Confused Class Pairs:')
        for i, pair in enumerate(confused_pairs, 1):
            print(f'      {i}. True: "{pair["true_class"]}" → Predicted: "{pair["predicted_class"]}" '
                  f'(Confused {pair["count"]} times)')
        print(f'      → This helps identify which classes the model struggles to distinguish')
    
    return {
        'model_name': model_name,
        'parameters': count_parameters(model),
        'val_accuracy': val_accuracy,
        'best_epoch': checkpoint.get('epoch', 'N/A')
    }


def compare_models(model_configs):
    # Compare all three models (Pancake, Tower, Champion)
    
    print('\n' + '='*80)
    print('COMPARING ALL MODELS')
    print('='*80)
    print('Purpose: Evaluate and compare all trained models to identify the best performer')
    
    results = []
    
    # Evaluate each model
    for model_class, model_name, model_config in model_configs:
        try:
            print(f'\n--- Processing {model_name.upper()} model ---')
            # Create model instance with saved configuration
            model = model_class(**model_config)
            # Evaluate and collect results
            result = evaluate_model(model, model_name, save_confusion_matrix=True)
            results.append(result)
        except FileNotFoundError as e:
            # Model not trained yet - skip it
            print(f'Skipping {model_name}: Model not trained yet ({e})')
        except Exception as e:
            print(f'Error evaluating {model_name}: {e}')
    
    if not results:
        print('\n✗ No trained models found. Please train models first.')
        return
    
    # Print comparison table to console
    print('\n\n' + '='*80)
    print('FINAL COMPARISON TABLE')
    print('='*80)
    print(f"{'Model':<15} {'Parameters':<15} {'Best Epoch':<12} {'Val Accuracy':<15}")
    print('-'*80)
    
    for result in results:
        print(f"{result['model_name'].capitalize():<15} "
              f"{result['parameters']:,<15} "
              f"{str(result['best_epoch']):<12} "
              f"{result['val_accuracy']:.4f}")
    
    print('='*80)
    
    # Find best model (highest validation accuracy)
    # Why? Helps identify which architecture worked best
    best_model = max(results, key=lambda x: x['val_accuracy'])
    print(f'\n✓ Best Model: {best_model["model_name"].upper()} '
          f'(Accuracy: {best_model["val_accuracy"]:.4f}, '
          f'Parameters: {best_model["parameters"]:,})')
    
    # Save comparison table to file for report
    # This table is required for assignment Part E
    table_path = os.path.join(config.results_dir, 'model_comparison.txt')
    with open(table_path, 'w') as f:
        f.write('MODEL COMPARISON\n')
        f.write('='*80 + '\n')
        f.write(f"{'Model':<15} {'Parameters':<15} {'Best Epoch':<12} {'Val Accuracy':<15}\n")
        f.write('-'*80 + '\n')
        for result in results:
            f.write(f"{result['model_name'].capitalize():<15} "
                   f"{result['parameters']:,<15} "
                   f"{str(result['best_epoch']):<12} "
                   f"{result['val_accuracy']:.4f}\n")
        f.write('='*80 + '\n')
    
    print(f'\n✓ Comparison table saved: {table_path}')


if __name__ == '__main__':
    from models import PancakeMLP, TowerMLP, ChampionMLP
    
    model_configs = [
        (PancakeMLP, 'pancake', {
            'hidden_layers': config.pancake_config['hidden_layers'],
            'activation': config.pancake_config['activation'],
            'dropout': config.pancake_config['dropout']
        }),
        (TowerMLP, 'tower', {
            'hidden_layers': config.tower_config['hidden_layers'],
            'activation': config.tower_config['activation'],
            'use_batch_norm': config.tower_config['use_batch_norm'],
            'dropout': config.tower_config['dropout']
        }),
        (ChampionMLP, 'champion', {
            'hidden_layers': config.champion_config['hidden_layers'],
            'activation': config.champion_config['activation'],
            'use_batch_norm': config.champion_config['use_batch_norm'],
            'dropout': config.champion_config['dropout']
        })
    ]
    
    compare_models(model_configs)
