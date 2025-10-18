"""
Evaluation script for 2D Poisson super-resolution

Comprehensive evaluation including FEM comparison and frequency analysis.
"""

import argparse
import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from tqdm import tqdm
import json
from datetime import datetime

import datasets
import models
from utils import training_utils as utils
from utils.fem_solver import solve_poisson_fem_2d, compute_fem_error
from utils.sr_utils import compute_laplacian, upsample_2d
from utils.poisson2d_solver import analytical_solution_2d_poisson_sine, create_2d_grid


def log(message):
    """Simple logging function"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")


def evaluate_on_dataset(model, data_loader, config, compute_fem=True):
    """
    Comprehensive evaluation on dataset

    Returns detailed metrics including FEM comparison
    """
    model.eval()

    all_metrics = {
        'sr_mse': [],
        'sr_mae': [],
        'sr_l_inf': [],
        'sr_relative_l2': [],
        'bilinear_mse': [],
        'bilinear_mae': [],
        'bilinear_l_inf': [],
        'bilinear_relative_l2': [],
    }

    if compute_fem:
        all_metrics.update({
            'fem_mse': [],
            'fem_l_inf': [],
            'fem_relative_l2': []
        })

    physics_errors = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(data_loader, desc='Evaluating')):
            lr_solution = batch['lr_solution'].cuda()
            hr_solution = batch['hr_solution'].cuda()
            hr_source = batch['hr_source'].cuda() if 'hr_source' in batch else None

            # Model prediction
            if 'physics' in model.__class__.__name__.lower():
                lr_source = batch.get('lr_source', None)
                if lr_source is not None:
                    lr_source = lr_source.cuda()
                    sr_pred = model(lr_solution, lr_source)
                else:
                    sr_pred = model(lr_solution)
            else:
                sr_pred = model(lr_solution)

            # Bilinear baseline
            bilinear_pred = F.interpolate(lr_solution, size=(256, 256), mode='bilinear', align_corners=False)

            # Compute metrics for SR
            sr_metrics = utils.compute_metrics(sr_pred, hr_solution)
            for key in ['mse', 'mae', 'l_inf', 'relative_l2']:
                all_metrics[f'sr_{key}'].append(sr_metrics[key])

            # Compute metrics for bilinear
            bilinear_metrics = utils.compute_metrics(bilinear_pred, hr_solution)
            for key in ['mse', 'mae', 'l_inf', 'relative_l2']:
                all_metrics[f'bilinear_{key}'].append(bilinear_metrics[key])

            # FEM comparison (expensive, do periodically)
            if compute_fem and batch_idx % 5 == 0 and hr_source is not None:
                fem_errors = compute_fem_error(sr_pred, hr_source, 256)
                all_metrics['fem_mse'].append(fem_errors['mse'])
                all_metrics['fem_l_inf'].append(fem_errors['l_inf'])
                all_metrics['fem_relative_l2'].append(fem_errors['relative_l2'])

            # Physics consistency check
            if hr_source is not None:
                # Compute Laplacian of prediction
                laplacian = compute_laplacian(sr_pred)
                # Physics residual: -∇²u - f
                physics_residual = -laplacian - hr_source
                physics_error = torch.mean(physics_residual ** 2).item()
                physics_errors.append(physics_error)

    # Compute statistics
    results = {}
    for key, values in all_metrics.items():
        if values:  # Only compute if we have values
            results[key] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values)),
                'median': float(np.median(values))
            }

    if physics_errors:
        results['physics_consistency'] = {
            'mean': float(np.mean(physics_errors)),
            'std': float(np.std(physics_errors)),
            'max': float(np.max(physics_errors))
        }

    return results


def evaluate_frequency_response(model, config):
    """
    Evaluate model performance across different frequency components
    """
    log("Evaluating frequency response...")

    frequencies = [(k, l) for k in range(1, 11) for l in range(1, 11)]
    results = []

    model.eval()

    with torch.no_grad():
        for k, l in tqdm(frequencies, desc='Testing frequencies'):
            # Generate high-res test case
            x_hr, y_hr = create_2d_grid(256)
            source_hr = np.sin(2 * np.pi * k * x_hr) * np.sin(2 * np.pi * l * y_hr)
            solution_hr = analytical_solution_2d_poisson_sine(x_hr, y_hr, k, l)

            # Add channel dimension and convert to tensor
            source_hr = torch.from_numpy(source_hr).float().unsqueeze(0).unsqueeze(0)
            solution_hr = torch.from_numpy(solution_hr).float().unsqueeze(0).unsqueeze(0)

            # Downsample to low-res
            from utils.sr_utils import downsample_2d
            solution_lr = downsample_2d(solution_hr, 92, method='bilinear')

            # Move to GPU
            solution_lr = solution_lr.cuda()
            solution_hr = solution_hr.cuda()

            # Model prediction
            sr_pred = model(solution_lr)

            # Compute error
            mse = F.mse_loss(sr_pred, solution_hr).item()
            l_inf = torch.max(torch.abs(sr_pred - solution_hr)).item()

            results.append({
                'k': k,
                'l': l,
                'frequency_magnitude': np.sqrt(k**2 + l**2),
                'mse': mse,
                'l_inf': l_inf
            })

    return results


def visualize_results(model, data_loader, save_path, num_samples=5):
    """Create comprehensive visualization"""
    model.eval()

    samples_shown = 0
    fig, axes = plt.subplots(num_samples, 6, figsize=(24, 4*num_samples))

    if num_samples == 1:
        axes = axes.reshape(1, -1)

    with torch.no_grad():
        for batch in data_loader:
            if samples_shown >= num_samples:
                break

            lr_solution = batch['lr_solution'].cuda()
            hr_solution = batch['hr_solution'].cuda()
            hr_source = batch['hr_source'].cuda() if 'hr_source' in batch else None

            # Model prediction
            if 'physics' in model.__class__.__name__.lower():
                lr_source = batch.get('lr_source', None)
                if lr_source is not None:
                    lr_source = lr_source.cuda()
                    pred = model(lr_solution, lr_source)
                else:
                    pred = model(lr_solution)
            else:
                pred = model(lr_solution)

            batch_size = lr_solution.shape[0]

            for i in range(min(batch_size, num_samples - samples_shown)):
                row = samples_shown

                # Low-res input
                lr_img = lr_solution[i, 0].cpu().numpy()
                im = axes[row, 0].imshow(lr_img, cmap='viridis', aspect='auto')
                axes[row, 0].set_title(f'LR Input (92x92)\nmin={lr_img.min():.3f}, max={lr_img.max():.3f}')
                axes[row, 0].axis('off')

                # Bilinear upsampling
                bilinear = F.interpolate(
                    lr_solution[i:i+1], size=(256, 256), mode='bilinear', align_corners=False
                )[0, 0].cpu().numpy()
                im = axes[row, 1].imshow(bilinear, cmap='viridis', aspect='auto')
                axes[row, 1].set_title(f'Bilinear (256x256)')
                axes[row, 1].axis('off')

                # Model prediction
                pred_img = pred[i, 0].cpu().numpy()
                im = axes[row, 2].imshow(pred_img, cmap='viridis', aspect='auto')
                axes[row, 2].set_title(f'SR Prediction (256x256)')
                axes[row, 2].axis('off')

                # Ground truth
                gt_img = hr_solution[i, 0].cpu().numpy()
                im = axes[row, 3].imshow(gt_img, cmap='viridis', aspect='auto')
                axes[row, 3].set_title(f'Ground Truth (256x256)')
                axes[row, 3].axis('off')

                # SR Error map
                sr_error = np.abs(pred_img - gt_img)
                im = axes[row, 4].imshow(sr_error, cmap='hot', aspect='auto', vmin=0, vmax=sr_error.max())
                axes[row, 4].set_title(f'SR Error\nmax={sr_error.max():.2e}, mean={sr_error.mean():.2e}')
                axes[row, 4].axis('off')
                plt.colorbar(im, ax=axes[row, 4], fraction=0.046)

                # Bilinear Error map
                bilinear_error = np.abs(bilinear - gt_img)
                im = axes[row, 5].imshow(bilinear_error, cmap='hot', aspect='auto', vmin=0, vmax=bilinear_error.max())
                axes[row, 5].set_title(f'Bilinear Error\nmax={bilinear_error.max():.2e}, mean={bilinear_error.mean():.2e}')
                axes[row, 5].axis('off')
                plt.colorbar(im, ax=axes[row, 5], fraction=0.046)

                samples_shown += 1

                if samples_shown >= num_samples:
                    break

    plt.suptitle('Super-Resolution Evaluation Results', fontsize=16)
    plt.tight_layout()

    vis_path = os.path.join(save_path, 'evaluation_visualization.png')
    plt.savefig(vis_path, dpi=100, bbox_inches='tight')
    plt.close()

    log(f'Saved visualization to {vis_path}')


def plot_frequency_analysis(freq_results, save_path):
    """Plot frequency-dependent performance"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Extract data
    freq_mag = [r['frequency_magnitude'] for r in freq_results]
    mse_vals = [r['mse'] for r in freq_results]
    l_inf_vals = [r['l_inf'] for r in freq_results]

    # MSE vs frequency
    ax = axes[0]
    scatter = ax.scatter(freq_mag, mse_vals, c=freq_mag, cmap='viridis', s=50, alpha=0.7)
    ax.set_xlabel('Frequency Magnitude √(k² + l²)')
    ax.set_ylabel('MSE')
    ax.set_title('MSE vs Frequency Content')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax)

    # L∞ vs frequency
    ax = axes[1]
    scatter = ax.scatter(freq_mag, l_inf_vals, c=freq_mag, cmap='viridis', s=50, alpha=0.7)
    ax.set_xlabel('Frequency Magnitude √(k² + l²)')
    ax.set_ylabel('L∞ Error')
    ax.set_title('Maximum Error vs Frequency Content')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax)

    plt.suptitle('Frequency-Dependent Performance Analysis', fontsize=14)
    plt.tight_layout()

    freq_path = os.path.join(save_path, 'frequency_analysis.png')
    plt.savefig(freq_path, dpi=100, bbox_inches='tight')
    plt.close()

    log(f'Saved frequency analysis to {freq_path}')


def main():
    parser = argparse.ArgumentParser(description='Evaluate super-resolution model')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--output_dir', type=str, default='results', help='Output directory')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device ID')
    parser.add_argument('--num_samples', type=int, default=1000, help='Number of samples to evaluate')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for evaluation')
    parser.add_argument('--skip_fem', action='store_true', help='Skip FEM comparison')
    parser.add_argument('--skip_freq', action='store_true', help='Skip frequency analysis')
    args = parser.parse_args()

    # Set GPU
    torch.cuda.set_device(args.gpu)

    # Load config
    config = utils.load_config(args.config)

    # Create output directory
    output_dir = os.path.join(args.output_dir, os.path.splitext(os.path.basename(args.checkpoint))[0])
    os.makedirs(output_dir, exist_ok=True)

    log(f'Evaluating model from: {args.checkpoint}')
    log(f'Output directory: {output_dir}')

    # Load model
    model = models.make(config['model']).cuda()
    checkpoint = torch.load(args.checkpoint, map_location=f'cuda:{args.gpu}')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    log(f'Model: {model.__class__.__name__}')
    log(f'Parameters: {utils.compute_num_params(model, text=True)}')

    # Create test dataset
    test_dataset_spec = config.get('test_dataset', config.get('val_dataset'))
    test_dataset_spec['dataset']['args']['num_samples'] = args.num_samples
    test_dataset_spec['batch_size'] = args.batch_size

    test_dataset = datasets.make(test_dataset_spec['dataset'])
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # Main evaluation
    log('Starting evaluation...')
    results = evaluate_on_dataset(model, test_loader, config, compute_fem=not args.skip_fem)

    # Print results
    log('\n=== Evaluation Results ===')
    log('\nSuper-Resolution Model:')
    for metric in ['sr_mse', 'sr_mae', 'sr_l_inf', 'sr_relative_l2']:
        if metric in results:
            log(f"  {metric}: {results[metric]['mean']:.2e} ± {results[metric]['std']:.2e}")

    log('\nBilinear Baseline:')
    for metric in ['bilinear_mse', 'bilinear_mae', 'bilinear_l_inf', 'bilinear_relative_l2']:
        if metric in results:
            log(f"  {metric}: {results[metric]['mean']:.2e} ± {results[metric]['std']:.2e}")

    if not args.skip_fem and 'fem_mse' in results:
        log('\nFEM Comparison:')
        for metric in ['fem_mse', 'fem_l_inf', 'fem_relative_l2']:
            if metric in results:
                log(f"  {metric}: {results[metric]['mean']:.2e} ± {results[metric]['std']:.2e}")

    if 'physics_consistency' in results:
        log('\nPhysics Consistency:')
        log(f"  Mean physics residual: {results['physics_consistency']['mean']:.2e}")
        log(f"  Max physics residual: {results['physics_consistency']['max']:.2e}")

    # Improvement over baseline
    if 'sr_mse' in results and 'bilinear_mse' in results:
        improvement = (results['bilinear_mse']['mean'] - results['sr_mse']['mean']) / results['bilinear_mse']['mean'] * 100
        log(f'\nImprovement over bilinear: {improvement:.1f}%')

    # Save results
    results_file = os.path.join(output_dir, 'evaluation_results.json')
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    log(f'\nSaved results to {results_file}')

    # Visualizations
    log('\nGenerating visualizations...')
    visualize_results(model, test_loader, output_dir, num_samples=5)

    # Frequency analysis
    if not args.skip_freq:
        log('\nPerforming frequency analysis...')
        freq_results = evaluate_frequency_response(model, config)
        plot_frequency_analysis(freq_results, output_dir)

        # Save frequency results
        freq_file = os.path.join(output_dir, 'frequency_analysis.json')
        with open(freq_file, 'w') as f:
            json.dump(freq_results, f, indent=2)
        log(f'Saved frequency analysis to {freq_file}')

    log('\nEvaluation complete!')


if __name__ == '__main__':
    main()