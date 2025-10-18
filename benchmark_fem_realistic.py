"""
Benchmark FEM Accuracy on Realistic Training Data

Tests FEM on the same types of problems used in training:
- Single frequency modes
- Pairs of frequencies
- Superpositions of 3-5 frequencies

This gives a true baseline of FEM accuracy for the actual problem distribution.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import json
from datetime import datetime
from tqdm import tqdm
import os

from utils.poisson2d_solver import generate_random_sample_2d
from utils.fem_solver import solve_poisson_fem_2d


def log(message):
    """Simple logging function"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")


def test_fem_on_generated_sample(resolution, freq_range=(1, 10), sample_type='random', seed=None):
    """
    Test FEM on a generated sample (matches training distribution)

    Args:
        resolution: grid resolution
        freq_range: frequency range for generation
        sample_type: 'single', 'pair', 'superposition', or 'random'
        seed: random seed

    Returns:
        dict with error metrics and sample info
    """
    # Generate sample using the same function as training
    source, analytical, metadata = generate_random_sample_2d(
        resolution=resolution,
        freq_range=freq_range,
        sample_type=sample_type,
        seed=seed
    )

    # Remove channel dimension for FEM solver
    source_2d = source[0]  # (H, W)
    analytical_2d = analytical[0]  # (H, W)

    # Solve with FEM
    fem_solution = solve_poisson_fem_2d(source_2d, resolution)

    # Compute errors
    diff = fem_solution - analytical_2d

    results = {
        'resolution': resolution,
        'sample_type': metadata['type'],
        'num_modes': metadata.get('num_modes', 1),
        'frequencies': metadata['frequencies'],
        'mse': np.mean(diff**2),
        'mae': np.mean(np.abs(diff)),
        'l_inf': np.max(np.abs(diff)),
        'relative_l2': np.linalg.norm(diff) / (np.linalg.norm(analytical_2d) + 1e-10)
    }

    return results


def benchmark_fem_realistic(freq_range=(1, 10), num_tests=50, resolutions=[92, 256],
                            sample_types=['single', 'pair', 'superposition']):
    """
    Benchmark FEM on realistic training data distribution
    """
    log(f"Benchmarking FEM on realistic training distribution")
    log(f"Resolutions: {resolutions}")
    log(f"Sample types: {sample_types}")
    log(f"Number of tests: {num_tests}")

    results = {res: [] for res in resolutions}

    # Set seed for reproducibility
    np.random.seed(42)

    for resolution in resolutions:
        log(f"\nTesting FEM at {resolution}×{resolution} resolution...")

        for i in tqdm(range(num_tests), desc=f'FEM {resolution}×{resolution}'):
            # Randomly choose sample type
            sample_type = np.random.choice(sample_types)

            # Generate unique seed for each test
            seed = 42 + i

            result = test_fem_on_generated_sample(
                resolution=resolution,
                freq_range=freq_range,
                sample_type=sample_type,
                seed=seed
            )

            results[resolution].append(result)

        # Compute statistics by sample type
        for stype in ['single', 'pair', 'superposition']:
            type_results = [r for r in results[resolution] if r['sample_type'] == stype]
            if type_results:
                mse_values = [r['mse'] for r in type_results]
                l_inf_values = [r['l_inf'] for r in type_results]

                log(f"  {stype.capitalize():15s}: n={len(type_results):2d}, "
                    f"MSE={np.mean(mse_values):.2e}±{np.std(mse_values):.2e}, "
                    f"L∞={np.mean(l_inf_values):.2e}±{np.std(l_inf_values):.2e}")

        # Overall statistics
        mse_values = [r['mse'] for r in results[resolution]]
        l_inf_values = [r['l_inf'] for r in results[resolution]]
        rel_l2_values = [r['relative_l2'] for r in results[resolution]]

        log(f"  {'Overall':15s}: MSE={np.mean(mse_values):.2e}±{np.std(mse_values):.2e}, "
            f"L∞={np.mean(l_inf_values):.2e}±{np.std(l_inf_values):.2e}, "
            f"RelL2={np.mean(rel_l2_values):.4f}±{np.std(rel_l2_values):.4f}")

    return results


def compute_statistics(results):
    """Compute comprehensive statistics"""
    stats = {}

    for resolution, res_results in results.items():
        stats[resolution] = {'overall': {}, 'by_type': {}}

        # Overall statistics
        for metric in ['mse', 'mae', 'l_inf', 'relative_l2']:
            values = [r[metric] for r in res_results]
            stats[resolution]['overall'][metric] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values)),
                'median': float(np.median(values))
            }

        # Statistics by sample type
        for stype in ['single', 'pair', 'superposition']:
            type_results = [r for r in res_results if r['sample_type'] == stype]
            if type_results:
                stats[resolution]['by_type'][stype] = {}
                for metric in ['mse', 'mae', 'l_inf', 'relative_l2']:
                    values = [r[metric] for r in type_results]
                    stats[resolution]['by_type'][stype][metric] = {
                        'mean': float(np.mean(values)),
                        'std': float(np.std(values)),
                        'count': len(values)
                    }

    return stats


def plot_fem_by_type(results, save_path):
    """Create plots showing FEM accuracy by sample type"""
    resolutions = sorted(results.keys())
    sample_types = ['single', 'pair', 'superposition']

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    colors = {'single': 'blue', 'pair': 'orange', 'superposition': 'green'}

    # MSE by sample type
    ax = axes[0, 0]
    for res in resolutions:
        for stype in sample_types:
            type_results = [r for r in results[res] if r['sample_type'] == stype]
            if type_results:
                mse_values = [r['mse'] for r in type_results]
                ax.scatter([res] * len(mse_values), mse_values,
                          alpha=0.5, s=30, c=colors[stype], label=f'{stype}' if res == resolutions[0] else '')

    ax.set_xlabel('Resolution', fontsize=12)
    ax.set_ylabel('MSE (log scale)', fontsize=12)
    ax.set_title('FEM MSE by Sample Type', fontsize=14, weight='bold')
    ax.set_yscale('log')
    ax.set_xticks(resolutions)
    ax.set_xticklabels([f'{r}×{r}' for r in resolutions])
    ax.grid(True, alpha=0.3)
    ax.legend()

    # L∞ by sample type
    ax = axes[0, 1]
    for res in resolutions:
        for stype in sample_types:
            type_results = [r for r in results[res] if r['sample_type'] == stype]
            if type_results:
                l_inf_values = [r['l_inf'] for r in type_results]
                ax.scatter([res] * len(l_inf_values), l_inf_values,
                          alpha=0.5, s=30, c=colors[stype], label=f'{stype}' if res == resolutions[0] else '')

    ax.set_xlabel('Resolution', fontsize=12)
    ax.set_ylabel('L∞ Error (log scale)', fontsize=12)
    ax.set_title('FEM Maximum Error by Sample Type', fontsize=14, weight='bold')
    ax.set_yscale('log')
    ax.set_xticks(resolutions)
    ax.set_xticklabels([f'{r}×{r}' for r in resolutions])
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Bar chart comparison by type
    ax = axes[1, 0]
    x = np.arange(len(sample_types))
    width = 0.35

    for i, res in enumerate(resolutions):
        mse_means = []
        for stype in sample_types:
            type_results = [r for r in results[res] if r['sample_type'] == stype]
            mse_means.append(np.mean([r['mse'] for r in type_results]) if type_results else 0)

        ax.bar(x + i*width, mse_means, width, label=f'{res}×{res}', alpha=0.7)

    ax.set_xlabel('Sample Type', fontsize=12)
    ax.set_ylabel('Average MSE (log scale)', fontsize=12)
    ax.set_title('Average FEM MSE by Type and Resolution', fontsize=14, weight='bold')
    ax.set_yscale('log')
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(sample_types)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # Number of modes distribution
    ax = axes[1, 1]
    for res in resolutions:
        num_modes_list = [r.get('num_modes', 1) for r in results[res]]
        mse_list = [r['mse'] for r in results[res]]

        ax.scatter(num_modes_list, mse_list, alpha=0.6, s=40, label=f'{res}×{res}')

    ax.set_xlabel('Number of Frequency Modes', fontsize=12)
    ax.set_ylabel('MSE (log scale)', fontsize=12)
    ax.set_title('FEM MSE vs Problem Complexity', fontsize=14, weight='bold')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.suptitle('FEM Accuracy on Realistic Training Distribution', fontsize=16, weight='bold')
    plt.tight_layout()

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    log(f'Saved comparison plot to {save_path}')


def main():
    parser = argparse.ArgumentParser(description='Benchmark FEM on realistic training data')
    parser.add_argument('--resolutions', type=int, nargs='+', default=[92, 256],
                       help='Resolutions to test')
    parser.add_argument('--num_tests', type=int, default=50,
                       help='Number of test cases')
    parser.add_argument('--freq_range', type=int, nargs=2, default=[1, 10],
                       help='Frequency range')
    parser.add_argument('--output_dir', type=str, default='fem_benchmark_realistic',
                       help='Output directory')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    log('=' * 80)
    log('FEM ACCURACY BENCHMARK - REALISTIC TRAINING DISTRIBUTION')
    log('=' * 80)
    log(f'Resolutions: {args.resolutions}')
    log(f'Number of tests: {args.num_tests}')
    log(f'Frequency range: {args.freq_range}')
    log(f'Sample types: single, pair, superposition')
    log('')

    # Run benchmark
    results = benchmark_fem_realistic(
        freq_range=tuple(args.freq_range),
        num_tests=args.num_tests,
        resolutions=args.resolutions,
        sample_types=['single', 'pair', 'superposition']
    )

    # Compute statistics
    log('\nComputing statistics...')
    stats = compute_statistics(results)

    # Save results
    results_file = os.path.join(args.output_dir, 'fem_realistic_results.json')
    with open(results_file, 'w') as f:
        json.dump({
            'configuration': {
                'resolutions': args.resolutions,
                'num_tests': args.num_tests,
                'freq_range': args.freq_range,
                'sample_types': ['single', 'pair', 'superposition']
            },
            'statistics': stats,
            'detailed_results': {str(k): v for k, v in results.items()}
        }, f, indent=2)
    log(f'Saved results to {results_file}')

    # Create plots
    plot_file = os.path.join(args.output_dir, 'fem_realistic_comparison.png')
    plot_fem_by_type(results, plot_file)

    # Print summary
    log('\n' + '=' * 80)
    log('BENCHMARK COMPLETE - SUMMARY')
    log('=' * 80)

    for resolution in sorted(stats.keys()):
        log(f'\n{resolution}×{resolution} Resolution - Overall:')
        log(f"  MSE: {stats[resolution]['overall']['mse']['mean']:.2e} "
            f"± {stats[resolution]['overall']['mse']['std']:.2e}")
        log(f"  L∞:  {stats[resolution]['overall']['l_inf']['mean']:.2e} "
            f"± {stats[resolution]['overall']['l_inf']['std']:.2e}")

        log(f'\n  By Sample Type:')
        for stype in ['single', 'pair', 'superposition']:
            if stype in stats[resolution]['by_type']:
                type_stats = stats[resolution]['by_type'][stype]
                log(f"    {stype.capitalize():15s}: "
                    f"MSE={type_stats['mse']['mean']:.2e}±{type_stats['mse']['std']:.2e} "
                    f"(n={type_stats['mse']['count']})")

    log('\n' + '=' * 80)


if __name__ == '__main__':
    main()
