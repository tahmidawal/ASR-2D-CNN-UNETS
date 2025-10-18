"""
Benchmark FEM Accuracy at Different Resolutions

Computes FEM errors at 92x92 and 256x256 compared to analytical solutions
to establish baseline accuracy targets for the super-resolution system.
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

from utils.poisson2d_solver import create_2d_grid, analytical_solution_2d_poisson_sine
from utils.fem_solver import solve_poisson_fem_2d


def log(message):
    """Simple logging function"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")


def test_fem_single_case(k, l, resolution):
    """
    Test FEM on a single frequency case at given resolution

    Args:
        k, l: frequency parameters
        resolution: grid resolution

    Returns:
        dict with error metrics
    """
    # Create grid
    x, y = create_2d_grid(resolution)

    # Generate source term and analytical solution
    source = np.sin(2 * np.pi * k * x) * np.sin(2 * np.pi * l * y)
    analytical = analytical_solution_2d_poisson_sine(x, y, k, l)

    # Solve with FEM
    fem_solution = solve_poisson_fem_2d(source, resolution)

    # Compute errors
    diff = fem_solution - analytical

    results = {
        'k': k,
        'l': l,
        'resolution': resolution,
        'frequency_magnitude': np.sqrt(k**2 + l**2),
        'mse': np.mean(diff**2),
        'mae': np.mean(np.abs(diff)),
        'l_inf': np.max(np.abs(diff)),
        'relative_l2': np.linalg.norm(diff) / (np.linalg.norm(analytical) + 1e-10)
    }

    return results


def benchmark_fem_resolutions(freq_range=(1, 10), num_tests=50, resolutions=[92, 256]):
    """
    Benchmark FEM accuracy across different resolutions

    Args:
        freq_range: (min_freq, max_freq) for testing
        num_tests: number of random test cases
        resolutions: list of resolutions to test

    Returns:
        dict of results for each resolution
    """
    log(f"Benchmarking FEM accuracy at resolutions: {resolutions}")
    log(f"Frequency range: {freq_range}, Number of tests: {num_tests}")

    # Generate test frequencies
    np.random.seed(42)
    test_frequencies = []
    for _ in range(num_tests):
        k = np.random.randint(freq_range[0], freq_range[1] + 1)
        l = np.random.randint(freq_range[0], freq_range[1] + 1)
        test_frequencies.append((k, l))

    results = {res: [] for res in resolutions}

    for resolution in resolutions:
        log(f"\nTesting FEM at {resolution}×{resolution} resolution...")

        for k, l in tqdm(test_frequencies, desc=f'FEM {resolution}×{resolution}'):
            result = test_fem_single_case(k, l, resolution)
            results[resolution].append(result)

        # Compute statistics
        mse_values = [r['mse'] for r in results[resolution]]
        l_inf_values = [r['l_inf'] for r in results[resolution]]
        rel_l2_values = [r['relative_l2'] for r in results[resolution]]

        log(f"  MSE:         mean={np.mean(mse_values):.2e}, std={np.std(mse_values):.2e}, max={np.max(mse_values):.2e}")
        log(f"  L∞:          mean={np.mean(l_inf_values):.2e}, std={np.std(l_inf_values):.2e}, max={np.max(l_inf_values):.2e}")
        log(f"  Relative L2: mean={np.mean(rel_l2_values):.4f}, std={np.std(rel_l2_values):.4f}")

    return results


def compute_statistics(results):
    """Compute summary statistics for each resolution"""
    stats = {}

    for resolution, res_results in results.items():
        stats[resolution] = {}

        for metric in ['mse', 'mae', 'l_inf', 'relative_l2']:
            values = [r[metric] for r in res_results]
            stats[resolution][metric] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values)),
                'median': float(np.median(values))
            }

    return stats


def plot_fem_comparison(results, save_path):
    """Create comparison plots for FEM accuracy"""
    resolutions = sorted(results.keys())

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # MSE comparison
    ax = axes[0, 0]
    for res in resolutions:
        mse_values = [r['mse'] for r in results[res]]
        freq_mag = [r['frequency_magnitude'] for r in results[res]]
        ax.scatter(freq_mag, mse_values, alpha=0.6, s=30, label=f'{res}×{res}')
    ax.set_xlabel('Frequency Magnitude √(k² + l²)', fontsize=12)
    ax.set_ylabel('MSE', fontsize=12)
    ax.set_title('FEM MSE vs Frequency Content', fontsize=14, weight='bold')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    ax.legend()

    # L∞ comparison
    ax = axes[0, 1]
    for res in resolutions:
        l_inf_values = [r['l_inf'] for r in results[res]]
        freq_mag = [r['frequency_magnitude'] for r in results[res]]
        ax.scatter(freq_mag, l_inf_values, alpha=0.6, s=30, label=f'{res}×{res}')
    ax.set_xlabel('Frequency Magnitude √(k² + l²)', fontsize=12)
    ax.set_ylabel('L∞ Error', fontsize=12)
    ax.set_title('FEM Maximum Error vs Frequency', fontsize=14, weight='bold')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Resolution comparison - MSE
    ax = axes[1, 0]
    positions = np.arange(len(resolutions))
    mse_means = [np.mean([r['mse'] for r in results[res]]) for res in resolutions]
    mse_stds = [np.std([r['mse'] for r in results[res]]) for res in resolutions]

    bars = ax.bar(positions, mse_means, yerr=mse_stds, capsize=5, alpha=0.7)
    ax.set_xticks(positions)
    ax.set_xticklabels([f'{res}×{res}' for res in resolutions])
    ax.set_ylabel('MSE (log scale)', fontsize=12)
    ax.set_title('Average FEM MSE by Resolution', fontsize=14, weight='bold')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for i, (bar, mean) in enumerate(zip(bars, mse_means)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{mean:.2e}', ha='center', va='bottom', fontsize=10)

    # Convergence rate
    ax = axes[1, 1]
    if len(resolutions) >= 2:
        # Plot convergence
        h_values = [1.0 / (res - 1) for res in resolutions]
        mse_means = [np.mean([r['mse'] for r in results[res]]) for res in resolutions]

        ax.loglog(h_values, mse_means, 'o-', linewidth=2, markersize=8, label='FEM MSE')

        # Reference O(h²) line
        h_ref = np.array(h_values)
        mse_ref = mse_means[0] * (h_ref / h_values[0]) ** 2
        ax.loglog(h_ref, mse_ref, 'k--', linewidth=2, alpha=0.5, label='O(h²) reference')

        ax.set_xlabel('Grid spacing h', fontsize=12)
        ax.set_ylabel('MSE', fontsize=12)
        ax.set_title('FEM Convergence Rate', fontsize=14, weight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.invert_xaxis()

    plt.suptitle('FEM Accuracy Benchmark: Multi-Resolution Analysis', fontsize=16, weight='bold')
    plt.tight_layout()

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    log(f'Saved comparison plot to {save_path}')


def create_summary_table(stats, save_path):
    """Create a summary table of FEM accuracy"""

    with open(save_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("FEM ACCURACY BENCHMARK SUMMARY\n")
        f.write("=" * 80 + "\n\n")

        for resolution in sorted(stats.keys()):
            f.write(f"\nResolution: {resolution}×{resolution}\n")
            f.write("-" * 80 + "\n")

            for metric in ['mse', 'mae', 'l_inf', 'relative_l2']:
                metric_stats = stats[resolution][metric]
                f.write(f"\n{metric.upper()}:\n")
                f.write(f"  Mean:   {metric_stats['mean']:.6e}\n")
                f.write(f"  Std:    {metric_stats['std']:.6e}\n")
                f.write(f"  Min:    {metric_stats['min']:.6e}\n")
                f.write(f"  Max:    {metric_stats['max']:.6e}\n")
                f.write(f"  Median: {metric_stats['median']:.6e}\n")

            f.write("\n")

        # Comparison
        if len(stats) >= 2:
            f.write("\n" + "=" * 80 + "\n")
            f.write("RESOLUTION COMPARISON\n")
            f.write("=" * 80 + "\n\n")

            resolutions = sorted(stats.keys())
            for i in range(len(resolutions) - 1):
                res_low = resolutions[i]
                res_high = resolutions[i + 1]

                f.write(f"\n{res_low}×{res_low} vs {res_high}×{res_high}:\n")
                f.write("-" * 40 + "\n")

                for metric in ['mse', 'l_inf']:
                    val_low = stats[res_low][metric]['mean']
                    val_high = stats[res_high][metric]['mean']
                    improvement = (val_low - val_high) / val_low * 100

                    f.write(f"{metric.upper()}: {val_low:.2e} → {val_high:.2e} ")
                    f.write(f"({improvement:+.1f}% improvement)\n")

    log(f'Saved summary table to {save_path}')


def main():
    parser = argparse.ArgumentParser(description='Benchmark FEM accuracy at different resolutions')
    parser.add_argument('--resolutions', type=int, nargs='+', default=[92, 256],
                       help='Resolutions to test (default: 92 256)')
    parser.add_argument('--num_tests', type=int, default=50,
                       help='Number of test cases (default: 50)')
    parser.add_argument('--freq_range', type=int, nargs=2, default=[1, 10],
                       help='Frequency range (default: 1 10)')
    parser.add_argument('--output_dir', type=str, default='fem_benchmark',
                       help='Output directory (default: fem_benchmark)')
    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    log('=' * 80)
    log('FEM ACCURACY BENCHMARK')
    log('=' * 80)
    log(f'Resolutions: {args.resolutions}')
    log(f'Number of tests: {args.num_tests}')
    log(f'Frequency range: {args.freq_range}')
    log(f'Output directory: {args.output_dir}')
    log('')

    # Run benchmark
    results = benchmark_fem_resolutions(
        freq_range=tuple(args.freq_range),
        num_tests=args.num_tests,
        resolutions=args.resolutions
    )

    # Compute statistics
    log('\nComputing statistics...')
    stats = compute_statistics(results)

    # Save detailed results
    results_file = os.path.join(args.output_dir, 'fem_benchmark_results.json')
    with open(results_file, 'w') as f:
        json.dump({
            'configuration': {
                'resolutions': args.resolutions,
                'num_tests': args.num_tests,
                'freq_range': args.freq_range
            },
            'statistics': stats,
            'detailed_results': {str(k): v for k, v in results.items()}
        }, f, indent=2)
    log(f'Saved detailed results to {results_file}')

    # Create plots
    plot_file = os.path.join(args.output_dir, 'fem_benchmark_comparison.png')
    plot_fem_comparison(results, plot_file)

    # Create summary table
    summary_file = os.path.join(args.output_dir, 'fem_benchmark_summary.txt')
    create_summary_table(stats, summary_file)

    # Print final summary
    log('\n' + '=' * 80)
    log('BENCHMARK COMPLETE')
    log('=' * 80)

    for resolution in sorted(stats.keys()):
        log(f'\n{resolution}×{resolution} Resolution:')
        log(f"  MSE:         {stats[resolution]['mse']['mean']:.2e} ± {stats[resolution]['mse']['std']:.2e}")
        log(f"  L∞:          {stats[resolution]['l_inf']['mean']:.2e} ± {stats[resolution]['l_inf']['std']:.2e}")
        log(f"  Relative L2: {stats[resolution]['relative_l2']['mean']:.4f} ± {stats[resolution]['relative_l2']['std']:.4f}")

    # Expected convergence
    if len(args.resolutions) >= 2:
        log('\n' + '-' * 80)
        log('Convergence Analysis:')
        resolutions = sorted(args.resolutions)
        for i in range(len(resolutions) - 1):
            res_low = resolutions[i]
            res_high = resolutions[i + 1]

            mse_low = stats[res_low]['mse']['mean']
            mse_high = stats[res_high]['mse']['mean']

            h_low = 1.0 / (res_low - 1)
            h_high = 1.0 / (res_high - 1)

            # Compute observed order of convergence
            order = np.log(mse_low / mse_high) / np.log(h_low / h_high)

            log(f'  {res_low}×{res_low} → {res_high}×{res_high}: Convergence order ≈ {order:.2f} (expected: 2.0 for O(h²))')

    log('\n' + '=' * 80)
    log(f'All results saved to: {args.output_dir}/')
    log('=' * 80)


if __name__ == '__main__':
    main()
