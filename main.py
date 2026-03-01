import argparse
import sys
from config import config
from models import PancakeMLP, TowerMLP, ChampionMLP
from train import Trainer
from evaluate import evaluate_model, compare_models
from inference import generate_test_predictions
from visualize import create_all_visualizations
from utils.metrics import count_parameters

# Main CLI interface for training, evaluation, and inference


def get_model(model_name):
    # Create model instance based on name
    if model_name == 'pancake':
        model = PancakeMLP(
            hidden_layers=config.pancake_config['hidden_layers'],
            activation=config.pancake_config['activation'],
            dropout=config.pancake_config['dropout']
        )
    elif model_name == 'tower':
        model = TowerMLP(
            hidden_layers=config.tower_config['hidden_layers'],
            activation=config.tower_config['activation'],
            use_batch_norm=config.tower_config['use_batch_norm'],
            dropout=config.tower_config['dropout']
        )
    elif model_name == 'champion':
        model = ChampionMLP(
            hidden_layers=config.champion_config['hidden_layers'],
            activation=config.champion_config['activation'],
            use_batch_norm=config.champion_config['use_batch_norm'],
            dropout=config.champion_config['dropout']
        )
    else:
        raise ValueError(f"Unknown model: {model_name}. Choose from: pancake, tower, champion")
    
    return model


def train_model(args):
    # Train a specific model (pancake, tower, or champion)
    
    print(f'\n{"="*80}')
    print(f'TRAINING {args.model.upper()} MODEL')
    print(f'{"="*80}\n')
    
    # Create model instance
    model = get_model(args.model)
    
    print(f'Model architecture: {args.model}')
    print(f'Total parameters: {count_parameters(model):,}')
    
    # Verify parameter constraint (assignment requires < 3M parameters)
    if count_parameters(model) > 3_000_000:
        print(f'\nWARNING: Model has {count_parameters(model):,} parameters (exceeds 3M limit)')
        response = input('Continue anyway? (y/n): ')
        if response.lower() != 'y':
            print('Training cancelled.')
            return
    
    # Create trainer and start training
    # Trainer handles: epochs, early stopping, checkpointing, validation
    trainer = Trainer(model, args.model)
    trainer.train()
    
    print(f'\n{"="*80}')
    print(f'TRAINING COMPLETED')
    print(f'{"="*80}\n')


def evaluate_single_model(args):
    print(f'\n{"="*80}')
    print(f'EVALUATING {args.model.upper()} MODEL')
    print(f'{"="*80}\n')
    
    model = get_model(args.model)
    evaluate_model(model, args.model, save_confusion_matrix=True)
    
    print(f'\n{"="*80}')
    print(f'EVALUATION COMPLETED')
    print(f'{"="*80}\n')


def compare_all_models(args):
    print(f'\n{"="*80}')
    print(f'COMPARING ALL MODELS')
    print(f'{"="*80}\n')
    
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


def generate_predictions(args):
    print(f'\n{"="*80}')
    print(f'GENERATING TEST PREDICTIONS - {args.model.upper()} MODEL')
    print(f'{"="*80}\n')
    
    model = get_model(args.model)
    generate_test_predictions(model, args.model)
    
    print(f'\n{"="*80}')
    print(f'PREDICTIONS GENERATED')
    print(f'{"="*80}\n')


def visualize_results(args):
    print(f'\n{"="*80}')
    print(f'GENERATING VISUALIZATIONS')
    print(f'{"="*80}\n')
    
    create_all_visualizations()
    
    print(f'\n{"="*80}')
    print(f'VISUALIZATIONS COMPLETED')
    print(f'{"="*80}\n')


def show_model_info(args):
    print(f'\n{"="*80}')
    print(f'MODEL INFORMATION')
    print(f'{"="*80}\n')
    
    models = ['pancake', 'tower', 'champion']
    
    for model_name in models:
        model = get_model(model_name)
        params = count_parameters(model)
        
        print(f'{model_name.upper()} Model:')
        print(f'  Parameters: {params:,}')
        print(f'  Within limit: {"✓" if params <= 3_000_000 else "✗"}')
        print()


def main():
    # Main entry point: parse command-line arguments and execute requested action
    # Supports: train, evaluate, compare, inference, visualize, info
    
    parser = argparse.ArgumentParser(
        description='Quick Draw MLP Classification',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python main.py --train --model pancake      # Train Pancake model
  python main.py --evaluate --model champion  # Evaluate Champion model
  python main.py --compare                    # Compare all models
  python main.py --inference --model champion # Generate test predictions
  python main.py --visualize                  # Create all plots
  python main.py --info                       # Show model information
        '''
    )
    
    parser.add_argument('--train', action='store_true', 
                       help='Train a model')
    parser.add_argument('--evaluate', action='store_true', 
                       help='Evaluate a trained model')
    parser.add_argument('--compare', action='store_true', 
                       help='Compare all trained models')
    parser.add_argument('--inference', action='store_true', 
                       help='Generate test predictions')
    parser.add_argument('--visualize', action='store_true', 
                       help='Generate all visualizations')
    parser.add_argument('--info', action='store_true', 
                       help='Show model information')
    parser.add_argument('--model', type=str, choices=['pancake', 'tower', 'champion'],
                       help='Model to use (required for train/evaluate/inference)')
    
    args = parser.parse_args()
    
    if not any([args.train, args.evaluate, args.compare, args.inference, args.visualize, args.info]):
        parser.print_help()
        sys.exit(1)
    
    if (args.train or args.evaluate or args.inference) and not args.model:
        parser.error('--model is required for --train, --evaluate, or --inference')
    
    try:
        if args.train:
            train_model(args)
        
        if args.evaluate:
            evaluate_single_model(args)
        
        if args.compare:
            compare_all_models(args)
        
        if args.inference:
            generate_predictions(args)
        
        if args.visualize:
            visualize_results(args)
        
        if args.info:
            show_model_info(args)
    
    except KeyboardInterrupt:
        print('\n\nOperation cancelled by user.')
        sys.exit(0)
    except Exception as e:
        print(f'\nError: {e}')
        sys.exit(1)


if __name__ == '__main__':
    main()
