"""
Test super-resolution accuracy against direct high-resolution solvers

Compares:
1. SR model (92x92 -> 256x256)
2. Direct analytical solution at 256x256
3. Direct FEM solution at 256x256
4. Bilinear interpolation baseline
"""

import argparse
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from datetime import datetime
import json

import models
from utils import training_utils as utils
from utils.poisson2d_solver import create_2d_grid, analytical_solution_2d_poisson_sine
from utils.fem_solver import solve_poisson_fem_2d
from utils.sr_utils import downsample_2d


def log(message):
    """Simple logging function"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")


def test_single_case(model, k, l, visualize=False):
    """
    Test on a single frequency combination

    Returns dict with all error metrics
    """
    # Generate high-resolution analytical solution
    x_hr, y_hr = create_2d_grid(256)
    source_hr = np.sin(2 * np.pi * k * x_hr) * np.sin(2 * np.pi * l * y_hr)
    analytical_hr = analytical_solution_2d_poisson_sine(x_hr, y_hr, k, l)

    # Compute FEM solution at high resolution
    fem_hr = solve_poisson_fem_2d(source_hr, 256)

    # Downsample analytical solution to create low-res input
    analytical_hr_tensor = torch.from_numpy(analytical_hr).float().unsqueeze(0).unsqueeze(0)
    analytical_lr_tensor = downsample_2d(analytical_hr_tensor, 92, method='bilinear')

    # Bilinear baseline
    bilinear_hr = F.interpolate(analytical_lr_tensor, size=(256, 256), mode='bilinear', align_corners=False)

    # Model prediction
    model.eval()
    with torch.no_grad():
        analytical_lr_gpu = analytical_lr_tensor.cuda()
        sr_pred = model(analytical_lr_gpu)

    # Convert everything to numpy for comparison
    sr_pred_np = sr_pred[0, 0].cpu().numpy()
    bilinear_np = bilinear_hr[0, 0].numpy()

    # Compute errors
    results = {
        'frequencies': (k, l),
        'frequency_magnitude': np.sqrt(k**2 + l**2)
    }

    # SR vs Analytical
    diff = sr_pred_np - analytical_hr
    results['sr_vs_analytical'] = {
        'mse': np.mean(diff**2),
        'mae': np.mean(np.abs(diff)),
        'l_inf': np.max(np.abs(diff)),
        'relative_l2': np.linalg.norm(diff) / (np.linalg.norm(analytical_hr) + 1e-10)
    }

    # SR vs FEM
    diff = sr_pred_np - fem_hr
    results['sr_vs_fem'] = {
        'mse': np.mean(diff**2),
        'mae': np.mean(np.abs(diff)),
        'l_inf': np.max(np.abs(diff)),
        'relative_l2': np.linalg.norm(diff) / (np.linalg.norm(fem_hr) + 1e-10)
    }

    # Bilinear vs Analytical
    diff = bilinear_np - analytical_hr
    results['bilinear_vs_analytical'] = {
        'mse': np.mean(diff**2),
        'mae': np.mean(np.abs(diff)),
        'l_inf': np.max(np.abs(diff)),
        'relative_l2': np.linalg.norm(diff) / (np.linalg.norm(analytical_hr) + 1e-10)
    }

    # FEM vs Analytical (ground truth comparison)
    diff = fem_hr - analytical_hr
    results['fem_vs_analytical'] = {
        'mse': np.mean(diff**2),
        'mae': np.mean(np.abs(diff)),
        'l_inf': np.max(np.abs(diff)),
        'relative_l2': np.linalg.norm(diff) / (np.linalg.norm(analytical_hr) + 1e-10)
    }

    if visualize:
        # Create visualization
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))

        # First row: solutions
        im0 = axes[0, 0].imshow(analytical_hr, cmap='viridis', aspect='auto')
        axes[0, 0].set_title(f'Analytical (256x256)\nk={k}, l={l}')
        axes[0, 0].axis('off')
        plt.colorbar(im0, ax=axes[0, 0], fraction=0.046)

        im1 = axes[0, 1].imshow(fem_hr, cmap='viridis', aspect='auto')
        axes[0, 1].set_title('FEM (256x256)')
        axes[0, 1].axis('off')
        plt.colorbar(im1, ax=axes[0, 1], fraction=0.046)

        im2 = axes[0, 2].imshow(sr_pred_np, cmap='viridis', aspect='auto')
        axes[0, 2].set_title('SR Prediction (92→256)')
        axes[0, 2].axis('off')
        plt.colorbar(im2, ax=axes[0, 2], fraction=0.046)

        im3 = axes[0, 3].imshow(bilinear_np, cmap='viridis', aspect='auto')
        axes[0, 3].set_title('Bilinear (92→256)')
        axes[0, 3].axis('off')
        plt.colorbar(im3, ax=axes[0, 3], fraction=0.046)

        # Second row: errors
        err0 = np.abs(fem_hr - analytical_hr)
        im4 = axes[1, 0].imshow(err0, cmap='hot', aspect='auto')
        axes[1, 0].set_title(f'FEM Error\nmax={err0.max():.2e}')
        axes[1, 0].axis('off')
        plt.colorbar(im4, ax=axes[1, 0], fraction=0.046)

        err1 = np.abs(sr_pred_np - analytical_hr)
        im5 = axes[1, 1].imshow(err1, cmap='hot', aspect='auto')
        axes[1, 1].set_title(f'SR Error\nmax={err1.max():.2e}')
        axes[1, 1].axis('off')
        plt.colorbar(im5, ax=axes[1, 1], fraction=0.046)

        err2 = np.abs(bilinear_np - analytical_hr)
        im6 = axes[1, 2].imshow(err2, cmap='hot', aspect='auto')
        axes[1, 2].set_title(f'Bilinear Error\nmax={err2.max():.2e}')
        axes[1, 2].axis('off')
        plt.colorbar(im6, ax=axes[1, 2], fraction=0.046)

        err3 = np.abs(sr_pred_np - fem_hr)
        im7 = axes[1, 3].imshow(err3, cmap='hot', aspect='auto')
        axes[1, 3].set_title(f'SR vs FEM\nmax={err3.max():.2e}')
        axes[1, 3].axis('off')
        plt.colorbar(im7, ax=axes[1, 3], fraction=0.046)

        plt.suptitle(f'Accuracy Comparison: k={k}, l={l}', fontsize=14)
        plt.tight_layout()

        return results, fig

    return results, None


def test_frequency_range(model, freq_range=(1, 10), num_tests=20):
    """Test on multiple frequency combinations"""
    results = []

    # Generate test frequencies
    np.random.seed(42)
    test_frequencies = []
    for _ in range(num_tests):
        k = np.random.randint(freq_range[0], freq_range[1] + 1)
        l = np.random.randint(freq_range[0], freq_range[1] + 1)
        test_frequencies.append((k, l))

    log(f"Testing on {num_tests} frequency combinations...")

    for k, l in test_frequencies:
        result, _ = test_single_case(model, k, l, visualize=False)
        results.append(result)

        # Log progress
        sr_mse = result['sr_vs_analytical']['mse']
        fem_mse = result['fem_vs_analytical']['mse']
        log(f"  k={k}, l={l}: SR MSE={sr_mse:.2e}, FEM MSE={fem_mse:.2e}")

    return results


def analyze_results(results):
    """Compute statistics from test results"""
    stats = {}

    # Categories to analyze
    categories = [
        'sr_vs_analytical',
        'sr_vs_fem',
        'bilinear_vs_analytical',
        'fem_vs_analytical'
    ]

    for cat in categories:
        stats[cat] = {}
        for metric in ['mse', 'mae', 'l_inf', 'relative_l2']:
            values = [r[cat][metric] for r in results]
            stats[cat][metric] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values)),
                'median': float(np.median(values))
            }

    # Check if SR achieves FEM-level accuracy
    sr_mse_mean = stats['sr_vs_analytical']['mse']['mean']
    fem_mse_mean = stats['fem_vs_analytical']['mse']['mean']

    stats['accuracy_comparison'] = {
        'sr_mse_mean': sr_mse_mean,
        'fem_mse_mean': fem_mse_mean,
        'ratio': sr_mse_mean / fem_mse_mean if fem_mse_mean > 0 else float('inf'),
        'achieves_fem_accuracy': sr_mse_mean < 10 * fem_mse_mean,  # Within order of magnitude
        'target_1e8_achieved': sr_mse_mean < 1e-8
    }

    return stats


def plot_accuracy_comparison(stats, save_path):
    """Create comparison plots"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # MSE Comparison
    ax = axes[0, 0]
    methods = ['SR', 'Bilinear', 'FEM']
    mse_means = [
        stats['sr_vs_analytical']['mse']['mean'],
        stats['bilinear_vs_analytical']['mse']['mean'],
        stats['fem_vs_analytical']['mse']['mean']
    ]
    mse_stds = [
        stats['sr_vs_analytical']['mse']['std'],
        stats['bilinear_vs_analytical']['mse']['std'],
        stats['fem_vs_analytical']['mse']['std']
    ]

    bars = ax.bar(methods, mse_means, yerr=mse_stds, capsize=5)
    ax.set_ylabel('MSE vs Analytical')
    ax.set_title('Mean Squared Error Comparison')
    ax.set_yscale('log')
    ax.axhline(y=1e-8, color='r', linestyle='--', label='Target (1e-8)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Add value labels on bars
    for bar, mean in zip(bars, mse_means):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{mean:.2e}', ha='center', va='bottom')

    # L∞ Error Comparison
    ax = axes[0, 1]
    l_inf_means = [
        stats['sr_vs_analytical']['l_inf']['mean'],
        stats['bilinear_vs_analytical']['l_inf']['mean'],
        stats['fem_vs_analytical']['l_inf']['mean']
    ]
    l_inf_stds = [
        stats['sr_vs_analytical']['l_inf']['std'],
        stats['bilinear_vs_analytical']['l_inf']['std'],
        stats['fem_vs_analytical']['l_inf']['std']
    ]

    bars = ax.bar(methods, l_inf_means, yerr=l_inf_stds, capsize=5)
    ax.set_ylabel('L∞ Error vs Analytical')
    ax.set_title('Maximum Error Comparison')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)

    # Relative L2 Error
    ax = axes[1, 0]
    rel_l2_means = [
        stats['sr_vs_analytical']['relative_l2']['mean'],
        stats['bilinear_vs_analytical']['relative_l2']['mean'],
        stats['fem_vs_analytical']['relative_l2']['mean']
    ]

    bars = ax.bar(methods, rel_l2_means)
    ax.set_ylabel('Relative L2 Error')
    ax.set_title('Relative L2 Error Comparison')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)

    # SR vs FEM direct comparison
    ax = axes[1, 1]
    metrics = ['MSE', 'MAE', 'L∞', 'Rel L2']
    sr_vs_fem = [
        stats['sr_vs_fem']['mse']['mean'],
        stats['sr_vs_fem']['mae']['mean'],
        stats['sr_vs_fem']['l_inf']['mean'],
        stats['sr_vs_fem']['relative_l2']['mean']
    ]

    bars = ax.bar(metrics, sr_vs_fem)
    ax.set_ylabel('Error (SR vs FEM)')
    ax.set_title('Super-Resolution vs FEM Direct Comparison')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)

    plt.suptitle('Accuracy Analysis: Super-Resolution vs Direct Solvers', fontsize=14)
    plt.tight_layout()

    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()

    log(f'Saved comparison plot to {save_path}')


def main():
    parser = argparse.ArgumentParser(description='Test SR accuracy against direct solvers')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device ID')
    parser.add_argument('--num_tests', type=int, default=50, help='Number of test cases')
    parser.add_argument('--freq_range', type=int, nargs=2, default=[1, 10], help='Frequency range')
    parser.add_argument('--visualize_cases', type=int, nargs='+', help='Specific (k,l) pairs to visualize')
    parser.add_argument('--output_dir', type=str, default='test_results', help='Output directory')
    args = parser.parse_args()

    # Set GPU
    torch.cuda.set_device(args.gpu)

    # Create output directory
    import os
    os.makedirs(args.output_dir, exist_ok=True)

    log('=' * 60)
    log('Super-Resolution Accuracy Test')
    log('=' * 60)
    log(f'Config: {args.config}')
    log(f'Checkpoint: {args.checkpoint}')
    log(f'Frequency range: {args.freq_range}')
    log(f'Number of tests: {args.num_tests}')

    # Load model
    config = utils.load_config(args.config)
    model = models.make(config['model']).cuda()
    checkpoint = torch.load(args.checkpoint, map_location=f'cuda:{args.gpu}')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    log(f'Model loaded: {model.__class__.__name__}')
    log(f'Parameters: {utils.compute_num_params(model, text=True)}')

    # Visualize specific cases if requested
    if args.visualize_cases:
        log('\nVisualizing specific cases...')
        for i in range(0, len(args.visualize_cases), 2):
            if i + 1 < len(args.visualize_cases):
                k, l = args.visualize_cases[i], args.visualize_cases[i+1]
                log(f'  Testing k={k}, l={l}...')
                result, fig = test_single_case(model, k, l, visualize=True)

                # Save figure
                fig_path = os.path.join(args.output_dir, f'case_k{k}_l{l}.png')
                fig.savefig(fig_path, dpi=100, bbox_inches='tight')
                plt.close(fig)

                # Print results
                log(f'    SR vs Analytical MSE: {result["sr_vs_analytical"]["mse"]:.2e}')
                log(f'    SR vs FEM MSE: {result["sr_vs_fem"]["mse"]:.2e}')
                log(f'    FEM vs Analytical MSE: {result["fem_vs_analytical"]["mse"]:.2e}')
                log(f'    Saved to {fig_path}')

    # Run systematic tests
    log('\nRunning systematic accuracy tests...')
    results = test_frequency_range(model, tuple(args.freq_range), args.num_tests)

    # Analyze results
    log('\nAnalyzing results...')
    stats = analyze_results(results)

    # Print summary
    log('\n' + '=' * 60)
    log('ACCURACY TEST RESULTS')
    log('=' * 60)

    log('\nSuper-Resolution vs Analytical Solution:')
    log(f"  MSE: {stats['sr_vs_analytical']['mse']['mean']:.2e} ± {stats['sr_vs_analytical']['mse']['std']:.2e}")
    log(f"  L∞:  {stats['sr_vs_analytical']['l_inf']['mean']:.2e} ± {stats['sr_vs_analytical']['l_inf']['std']:.2e}")
    log(f"  Relative L2: {stats['sr_vs_analytical']['relative_l2']['mean']:.4f}")

    log('\nFEM vs Analytical Solution (Reference):')
    log(f"  MSE: {stats['fem_vs_analytical']['mse']['mean']:.2e} ± {stats['fem_vs_analytical']['mse']['std']:.2e}")
    log(f"  L∞:  {stats['fem_vs_analytical']['l_inf']['mean']:.2e} ± {stats['fem_vs_analytical']['l_inf']['std']:.2e}")

    log('\nBilinear Interpolation vs Analytical (Baseline):')
    log(f"  MSE: {stats['bilinear_vs_analytical']['mse']['mean']:.2e} ± {stats['bilinear_vs_analytical']['mse']['std']:.2e}")
    log(f"  L∞:  {stats['bilinear_vs_analytical']['l_inf']['mean']:.2e} ± {stats['bilinear_vs_analytical']['l_inf']['std']:.2e}")

    log('\n' + '-' * 60)
    log('ACCURACY ASSESSMENT:')
    log('-' * 60)

    if stats['accuracy_comparison']['target_1e8_achieved']:
        log('✓ TARGET ACHIEVED: SR MSE < 1e-8')
    else:
        log('✗ Target not achieved: SR MSE >= 1e-8')

    if stats['accuracy_comparison']['achieves_fem_accuracy']:
        log('✓ FEM-LEVEL ACCURACY: SR error comparable to FEM')
    else:
        log('✗ SR error significantly higher than FEM')

    improvement = (stats['bilinear_vs_analytical']['mse']['mean'] -
                  stats['sr_vs_analytical']['mse']['mean']) / \
                 stats['bilinear_vs_analytical']['mse']['mean'] * 100
    log(f'\nImprovement over bilinear: {improvement:.1f}%')
    log(f'SR/FEM error ratio: {stats["accuracy_comparison"]["ratio"]:.2f}x')

    # Save results
    results_file = os.path.join(args.output_dir, 'accuracy_test_results.json')
    with open(results_file, 'w') as f:
        json.dump({
            'configuration': {
                'checkpoint': args.checkpoint,
                'freq_range': args.freq_range,
                'num_tests': args.num_tests
            },
            'statistics': stats,
            'detailed_results': results
        }, f, indent=2)
    log(f'\nDetailed results saved to {results_file}')

    # Create comparison plot
    plot_path = os.path.join(args.output_dir, 'accuracy_comparison.png')
    plot_accuracy_comparison(stats, plot_path)

    log('\n' + '=' * 60)
    log('Test complete!')


if __name__ == '__main__':
    main()