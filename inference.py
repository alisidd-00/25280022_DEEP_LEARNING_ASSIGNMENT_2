import torch
import numpy as np
import os
from config import config
from utils.data_loader import load_test_data
from utils.metrics import count_parameters
from train import load_model_checkpoint


def generate_test_predictions(model, model_name, output_file='test_predictions.csv'):
    print(f'\n{"="*70}')
    print(f'GENERATING TEST PREDICTIONS - {model_name.upper()} MODEL')
    print(f'{"="*70}')
    print(f'Purpose: Create predictions for leaderboard submission')
    
    print(f'\n[1/4] Loading trained model...')
    model, checkpoint = load_model_checkpoint(model, model_name)
    model = model.to(config.device)
    model.eval()
    print(f'      Model loaded successfully')
    print(f'      Parameters: {count_parameters(model):,}')
    print(f'      Best validation accuracy: {checkpoint["best_val_acc"]:.4f} ({checkpoint["best_val_acc"]*100:.2f}%)')
    
    print(f'\n[2/4] Loading test data...')
    test_loader, test_images = load_test_data()
    print(f'      Test samples: {len(test_images)}')
    print(f'      These are unlabeled images for leaderboard evaluation')
    
    print(f'\n[3/4] Running inference on test set...')
    all_predictions = []
    
    with torch.no_grad():
        for batch in test_loader:
            images = batch.to(config.device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_predictions.extend(predicted.cpu().numpy())
    
    all_predictions = np.array(all_predictions)
    print(f'      ✓ Generated {len(all_predictions)} predictions')
    
    print(f'\n[4/4] Saving predictions...')
    predictions_str = ','.join(map(str, all_predictions))
    
    output_path = os.path.join(config.results_dir, output_file)
    with open(output_path, 'w') as f:
        f.write(predictions_str)
    
    print(f'      ✓ Saved to: {output_path}')
    print(f'      ✓ Format: CSV (comma-separated class indices)')
    
    print(f'\nPrediction Distribution:')
    unique, counts = np.unique(all_predictions, return_counts=True)
    for class_idx, count in zip(unique, counts):
        class_name = checkpoint['class_names'][class_idx]
        percentage = (count / len(all_predictions)) * 100
        print(f'  Class {class_idx:2d} ({class_name:12s}): {count:5d} predictions ({percentage:5.2f}%)')
    
    print(f'\n{"="*70}')
    print(f'  • Epochs: {checkpoint.get("epoch", "N/A")}')
    print(f'  • Parameters: {count_parameters(model):,}')
    print(f'{"="*70}\n')
    
    return all_predictions, output_path


def verify_predictions(predictions_file):
    with open(predictions_file, 'r') as f:
        content = f.read().strip()
    
    predictions = [int(x) for x in content.split(',')]
    
    print(f'\nVerification:')
    print(f'Total predictions: {len(predictions)}')
    print(f'Expected: 15000')
    print(f'Match: {len(predictions) == 15000}')
    
    print(f'\nValue range: [{min(predictions)}, {max(predictions)}]')
    print(f'Expected range: [0, 14]')
    print(f'Valid: {min(predictions) >= 0 and max(predictions) <= 14}')
    
    return len(predictions) == 15000 and min(predictions) >= 0 and max(predictions) <= 14


if __name__ == '__main__':
    from models import PancakeMLP, TowerMLP, ChampionMLP
    
    print('Select model for test predictions:')
    print('1. Pancake MLP')
    print('2. Tower MLP')
    print('3. Champion MLP (Recommended for leaderboard)')
    
    choice = input('Enter choice (1-3): ')
    
    if choice == '1':
        model = PancakeMLP(
            hidden_layers=config.pancake_config['hidden_layers'],
            activation=config.pancake_config['activation'],
            dropout=config.pancake_config['dropout']
        )
        model_name = 'pancake'
    elif choice == '2':
        model = TowerMLP(
            hidden_layers=config.tower_config['hidden_layers'],
            activation=config.tower_config['activation'],
            use_batch_norm=config.tower_config['use_batch_norm'],
            dropout=config.tower_config['dropout']
        )
        model_name = 'tower'
    elif choice == '3':
        model = ChampionMLP(
            hidden_layers=config.champion_config['hidden_layers'],
            activation=config.champion_config['activation'],
            use_batch_norm=config.champion_config['use_batch_norm'],
            dropout=config.champion_config['dropout']
        )
        model_name = 'champion'
    else:
        print('Invalid choice')
        exit(1)
    
    predictions, output_path = generate_test_predictions(model, model_name)
    
    print('\n' + '='*80)
    is_valid = verify_predictions(output_path)
    
    if is_valid:
        print('\nPredictions file is valid and ready for submission!')
    else:
        print('\nWarning: Predictions file may have issues. Please verify.')
    print('='*80)
