"""
Compare FEM at different resolutions vs Low-Res FEM + SR Model

This script generates comprehensive comparisons showing:
1. Input source field
2. Analytical solution (ground truth)
3. FEM solution at 256x256 resolution
4. FEM solution at 92x92 resolution upsampled by SR model
5. Error metrics for both approaches

The goal is to determine if LR FEM (92x92) + Model upsample is better than direct HR FEM (256x256).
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

import models
from utils import training_utils as utils
from utils.fem_solver import solve_poisson_fem_2d
from utils.poisson2d_solver import generate_random_sample_2d
from utils.sr_utils import downsample_2d


def log(message):
    """Simple logging function"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")


def compare_single_case(source_2d, analytical_2d, model, resolution_hr=256, resolution_lr=92):
    """
    Compare FEM at HR vs FEM at LR + SR for a single case

    Args:
        source_2d: Source field (256x256)
        analytical_2d: Analytical solution (256x256)
        model: SR model for upsampling
        resolution_hr: High resolution (256)
        resolution_lr: Low resolution (92)

    Returns:
        Dictionary with all solutions and metrics
    """
    # 1. High-resolution FEM (256x256)
    fem_hr = solve_poisson_fem_2d(source_2d, resolution_hr)

    # 2. Low-resolution FEM (92x92)
    # Downsample source to 92x92
    source_lr = downsample_2d(
        torch.from_numpy(source_2d).float().unsqueeze(0).unsqueeze(0),
        resolution_lr,
        method='bilinear'
    )[0, 0].numpy()

    fem_lr = solve_poisson_fem_2d(source_lr, resolution_lr)

    # 3. Upsample LR FEM using SR model
    fem_lr_tensor = torch.from_numpy(fem_lr).float().unsqueeze(0).unsqueeze(0).cuda()

    with torch.no_grad():
        fem_lr_upsampled = model(fem_lr_tensor)
        fem_lr_upsampled = fem_lr_upsampled[0, 0].cpu().numpy()

    # 4. Also compute bilinear upsampling of LR FEM for reference
    fem_lr_bilinear = F.interpolate(
        fem_lr_tensor,
        size=(resolution_hr, resolution_hr),
        mode='bilinear',
        align_corners=False
    )[0, 0].cpu().numpy()

    # Compute errors
    error_fem_hr = fem_hr - analytical_2d
    error_fem_lr_sr = fem_lr_upsampled - analytical_2d
    error_fem_lr_bilinear = fem_lr_bilinear - analytical_2d

    # Metrics
    metrics = {
        'fem_hr': {
            'mse': float(np.mean(error_fem_hr**2)),
            'mae': float(np.mean(np.abs(error_fem_hr))),
            'l_inf': float(np.max(np.abs(error_fem_hr))),
            'relative_l2': float(np.linalg.norm(error_fem_hr) / (np.linalg.norm(analytical_2d) + 1e-10))
        },
        'fem_lr_sr': {
            'mse': float(np.mean(error_fem_lr_sr**2)),
            'mae': float(np.mean(np.abs(error_fem_lr_sr))),
            'l_inf': float(np.max(np.abs(error_fem_lr_sr))),
            'relative_l2': float(np.linalg.norm(error_fem_lr_sr) / (np.linalg.norm(analytical_2d) + 1e-10))
        },
        'fem_lr_bilinear': {
            'mse': float(np.mean(error_fem_lr_bilinear**2)),
            'mae': float(np.mean(np.abs(error_fem_lr_bilinear))),
            'l_inf': float(np.max(np.abs(error_fem_lr_bilinear))),
            'relative_l2': float(np.linalg.norm(error_fem_lr_bilinear) / (np.linalg.norm(analytical_2d) + 1e-10))
        }
    }

    return {
        'source_hr': source_2d,
        'source_lr': source_lr,
        'analytical': analytical_2d,
        'fem_hr': fem_hr,
        'fem_lr': fem_lr,
        'fem_lr_upsampled': fem_lr_upsampled,
        'fem_lr_bilinear': fem_lr_bilinear,
        'error_fem_hr': error_fem_hr,
        'error_fem_lr_sr': error_fem_lr_sr,
        'error_fem_lr_bilinear': error_fem_lr_bilinear,
        'metrics': metrics
    }


def visualize_comparison(results, save_path, title=""):
    """
    Create comprehensive visualization comparing both approaches
    """
    fig = plt.figure(figsize=(24, 16))
    gs = fig.add_gridspec(3, 5, hspace=0.3, wspace=0.3)

    # Row 1: Inputs and Ground Truth
    # Source HR
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(results['source_hr'], cmap='RdBu_r', aspect='auto')
    ax.set_title(f'Source Field (256×256)\nmin={results["source_hr"].min():.3f}, max={results["source_hr"].max():.3f}',
                 fontsize=10, weight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Source LR
    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(results['source_lr'], cmap='RdBu_r', aspect='auto')
    ax.set_title(f'Source Field (92×92)\nDownsampled for LR FEM',
                 fontsize=10, weight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Analytical Solution
    ax = fig.add_subplot(gs[0, 2])
    im = ax.imshow(results['analytical'], cmap='viridis', aspect='auto')
    ax.set_title(f'Analytical Solution (Ground Truth)\nmin={results["analytical"].min():.3f}, max={results["analytical"].max():.3f}',
                 fontsize=10, weight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # FEM LR (92x92)
    ax = fig.add_subplot(gs[0, 3])
    im = ax.imshow(results['fem_lr'], cmap='viridis', aspect='auto')
    ax.set_title(f'FEM Solution (92×92)\nBefore Upsampling',
                 fontsize=10, weight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Legend/Info box
    ax = fig.add_subplot(gs[0, 4])
    ax.axis('off')
    info_text = "Comparison:\n\n"
    info_text += "METHOD 1 (HR FEM):\n"
    info_text += "• Solve at 256×256\n"
    info_text += "• Direct high-res FEM\n\n"
    info_text += "METHOD 2 (LR FEM + SR):\n"
    info_text += "• Solve at 92×92\n"
    info_text += "• Upsample with SR model\n"
    info_text += "  to 256×256\n\n"
    info_text += "Goal: Determine which\n"
    info_text += "method is more accurate"
    ax.text(0.1, 0.5, info_text, fontsize=11, verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    # Row 2: Solutions
    # FEM HR (256x256)
    ax = fig.add_subplot(gs[1, 0])
    im = ax.imshow(results['fem_hr'], cmap='viridis', aspect='auto')
    mse_hr = results['metrics']['fem_hr']['mse']
    mae_hr = results['metrics']['fem_hr']['mae']
    ax.set_title(f'METHOD 1: FEM (256×256)\nMSE={mse_hr:.2e}, MAE={mae_hr:.2e}',
                 fontsize=10, weight='bold', color='darkblue')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # FEM LR + SR Model
    ax = fig.add_subplot(gs[1, 1])
    im = ax.imshow(results['fem_lr_upsampled'], cmap='viridis', aspect='auto')
    mse_lr_sr = results['metrics']['fem_lr_sr']['mse']
    mae_lr_sr = results['metrics']['fem_lr_sr']['mae']
    ax.set_title(f'METHOD 2: FEM (92×92) + SR\nMSE={mse_lr_sr:.2e}, MAE={mae_lr_sr:.2e}',
                 fontsize=10, weight='bold', color='darkgreen')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # FEM LR + Bilinear (baseline)
    ax = fig.add_subplot(gs[1, 2])
    im = ax.imshow(results['fem_lr_bilinear'], cmap='viridis', aspect='auto')
    mse_lr_bil = results['metrics']['fem_lr_bilinear']['mse']
    mae_lr_bil = results['metrics']['fem_lr_bilinear']['mae']
    ax.set_title(f'BASELINE: FEM (92×92) + Bilinear\nMSE={mse_lr_bil:.2e}, MAE={mae_lr_bil:.2e}',
                 fontsize=10, weight='bold', color='gray')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Difference between two methods
    ax = fig.add_subplot(gs[1, 3])
    diff = results['fem_hr'] - results['fem_lr_upsampled']
    im = ax.imshow(diff, cmap='seismic', aspect='auto',
                   vmin=-np.abs(diff).max(), vmax=np.abs(diff).max())
    ax.set_title(f'Difference\n(HR FEM) - (LR FEM + SR)\nRMS={np.sqrt(np.mean(diff**2)):.2e}',
                 fontsize=10, weight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Metrics comparison
    ax = fig.add_subplot(gs[1, 4])
    ax.axis('off')

    metrics_text = "METRICS COMPARISON:\n\n"

    metrics_text += "MSE:\n"
    metrics_text += f"  HR FEM:       {mse_hr:.2e}\n"
    metrics_text += f"  LR FEM + SR:  {mse_lr_sr:.2e}\n"
    ratio = mse_lr_sr / mse_hr if mse_hr > 0 else 0
    better = "✓ BETTER" if mse_lr_sr < mse_hr else "✗ WORSE"
    metrics_text += f"  Ratio:        {ratio:.3f}x {better}\n\n"

    metrics_text += "MAE:\n"
    metrics_text += f"  HR FEM:       {mae_hr:.2e}\n"
    metrics_text += f"  LR FEM + SR:  {mae_lr_sr:.2e}\n"
    ratio_mae = mae_lr_sr / mae_hr if mae_hr > 0 else 0
    better_mae = "✓ BETTER" if mae_lr_sr < mae_hr else "✗ WORSE"
    metrics_text += f"  Ratio:        {ratio_mae:.3f}x {better_mae}\n\n"

    l_inf_hr = results['metrics']['fem_hr']['l_inf']
    l_inf_lr_sr = results['metrics']['fem_lr_sr']['l_inf']
    metrics_text += "L∞ Error:\n"
    metrics_text += f"  HR FEM:       {l_inf_hr:.2e}\n"
    metrics_text += f"  LR FEM + SR:  {l_inf_lr_sr:.2e}\n"
    ratio_linf = l_inf_lr_sr / l_inf_hr if l_inf_hr > 0 else 0
    better_linf = "✓ BETTER" if l_inf_lr_sr < l_inf_hr else "✗ WORSE"
    metrics_text += f"  Ratio:        {ratio_linf:.3f}x {better_linf}\n"

    ax.text(0.1, 0.5, metrics_text, fontsize=10, verticalalignment='center',
            family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

    # Row 3: Error Maps
    # Error for HR FEM
    ax = fig.add_subplot(gs[2, 0])
    error_max = max(np.abs(results['error_fem_hr']).max(),
                    np.abs(results['error_fem_lr_sr']).max())
    im = ax.imshow(np.abs(results['error_fem_hr']), cmap='hot', aspect='auto',
                   vmin=0, vmax=error_max)
    ax.set_title(f'Error: |HR FEM - Analytical|\nMax={np.abs(results["error_fem_hr"]).max():.2e}',
                 fontsize=10, weight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Error for LR FEM + SR
    ax = fig.add_subplot(gs[2, 1])
    im = ax.imshow(np.abs(results['error_fem_lr_sr']), cmap='hot', aspect='auto',
                   vmin=0, vmax=error_max)
    ax.set_title(f'Error: |LR FEM + SR - Analytical|\nMax={np.abs(results["error_fem_lr_sr"]).max():.2e}',
                 fontsize=10, weight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Error for LR FEM + Bilinear
    ax = fig.add_subplot(gs[2, 2])
    im = ax.imshow(np.abs(results['error_fem_lr_bilinear']), cmap='hot', aspect='auto',
                   vmin=0, vmax=error_max)
    ax.set_title(f'Error: |LR FEM + Bilinear - Analytical|\nMax={np.abs(results["error_fem_lr_bilinear"]).max():.2e}',
                 fontsize=10, weight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Error difference (shows where each method is better)
    ax = fig.add_subplot(gs[2, 3])
    error_diff = np.abs(results['error_fem_hr']) - np.abs(results['error_fem_lr_sr'])
    im = ax.imshow(error_diff, cmap='seismic', aspect='auto',
                   vmin=-np.abs(error_diff).max(), vmax=np.abs(error_diff).max())
    ax.set_title(f'Error Difference\n(Positive = LR+SR Better)',
                 fontsize=10, weight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046, label='Error diff')

    # Summary
    ax = fig.add_subplot(gs[2, 4])
    ax.axis('off')

    # Determine winner
    mse_winner = "LR FEM + SR" if mse_lr_sr < mse_hr else "HR FEM"
    mae_winner = "LR FEM + SR" if mae_lr_sr < mae_hr else "HR FEM"
    linf_winner = "LR FEM + SR" if l_inf_lr_sr < l_inf_hr else "HR FEM"

    wins = [mse_lr_sr < mse_hr, mae_lr_sr < mae_hr, l_inf_lr_sr < l_inf_hr]
    overall_winner = "LR FEM + SR" if sum(wins) >= 2 else "HR FEM"

    summary_text = "SUMMARY:\n\n"
    summary_text += f"MSE Winner:\n  {mse_winner}\n\n"
    summary_text += f"MAE Winner:\n  {mae_winner}\n\n"
    summary_text += f"L∞ Winner:\n  {linf_winner}\n\n"
    summary_text += "=" * 25 + "\n"
    summary_text += f"OVERALL WINNER:\n  {overall_winner}\n"
    summary_text += "=" * 25 + "\n"

    bg_color = 'lightgreen' if overall_winner == "LR FEM + SR" else 'lightcoral'
    ax.text(0.1, 0.5, summary_text, fontsize=12, verticalalignment='center',
            weight='bold', family='monospace',
            bbox=dict(boxstyle='round', facecolor=bg_color, alpha=0.5))

    plt.suptitle(title, fontsize=16, weight='bold')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    log(f'Saved comparison visualization to {save_path}')


def run_comparison_benchmark(model, num_tests=10, freq_range=(1, 10),
                            sample_types=['single', 'pair', 'superposition'],
                            output_dir='fem_vs_sr_comparison'):
    """
    Run comprehensive comparison across multiple test cases
    """
    log("=" * 80)
    log("FEM HR (256x256) vs FEM LR (92x92) + SR Model Comparison")
    log("=" * 80)
    log(f"Number of tests: {num_tests}")
    log(f"Sample types: {sample_types}")
    log("")

    os.makedirs(output_dir, exist_ok=True)

    all_results = []

    np.random.seed(42)

    for i in tqdm(range(num_tests), desc='Running comparisons'):
        # Generate test case
        sample_type = np.random.choice(sample_types)
        source, analytical, metadata = generate_random_sample_2d(
            resolution=256,
            freq_range=freq_range,
            sample_type=sample_type,
            seed=42 + i
        )

        # Remove channel dimension
        source_2d = source[0]
        analytical_2d = analytical[0]

        # Run comparison
        result = compare_single_case(source_2d, analytical_2d, model)
        result['metadata'] = metadata

        # Save individual visualization
        viz_path = os.path.join(output_dir, f'comparison_{i:03d}_{sample_type}.png')
        title = f'Test Case {i+1}: {sample_type.capitalize()}'
        if 'frequencies' in metadata:
            title += f' - Frequencies: {metadata["frequencies"]}'
        visualize_comparison(result, viz_path, title=title)

        # Store metrics
        all_results.append({
            'test_id': i,
            'sample_type': sample_type,
            'metadata': metadata,
            'metrics': result['metrics']
        })

    # Compute statistics
    log("\n" + "=" * 80)
    log("STATISTICS ACROSS ALL TESTS")
    log("=" * 80)

    stats = {
        'fem_hr': {'mse': [], 'mae': [], 'l_inf': [], 'relative_l2': []},
        'fem_lr_sr': {'mse': [], 'mae': [], 'l_inf': [], 'relative_l2': []},
        'fem_lr_bilinear': {'mse': [], 'mae': [], 'l_inf': [], 'relative_l2': []}
    }

    for result in all_results:
        for method in ['fem_hr', 'fem_lr_sr', 'fem_lr_bilinear']:
            for metric in ['mse', 'mae', 'l_inf', 'relative_l2']:
                stats[method][metric].append(result['metrics'][method][metric])

    # Print statistics
    for method in ['fem_hr', 'fem_lr_sr', 'fem_lr_bilinear']:
        method_name = {
            'fem_hr': 'HR FEM (256×256)',
            'fem_lr_sr': 'LR FEM (92×92) + SR Model',
            'fem_lr_bilinear': 'LR FEM (92×92) + Bilinear'
        }[method]

        log(f"\n{method_name}:")
        for metric in ['mse', 'mae', 'l_inf', 'relative_l2']:
            values = stats[method][metric]
            log(f"  {metric.upper():12s}: {np.mean(values):.2e} ± {np.std(values):.2e} "
                f"(min={np.min(values):.2e}, max={np.max(values):.2e})")

    # Compute improvement ratios
    log("\n" + "=" * 80)
    log("IMPROVEMENT ANALYSIS")
    log("=" * 80)

    for metric in ['mse', 'mae', 'l_inf', 'relative_l2']:
        hr_mean = np.mean(stats['fem_hr'][metric])
        lr_sr_mean = np.mean(stats['fem_lr_sr'][metric])
        lr_bil_mean = np.mean(stats['fem_lr_bilinear'][metric])

        improvement_sr = (hr_mean - lr_sr_mean) / hr_mean * 100
        improvement_bil = (hr_mean - lr_bil_mean) / hr_mean * 100

        log(f"\n{metric.upper()}:")
        log(f"  LR FEM + SR vs HR FEM:       {improvement_sr:+.2f}% (positive = SR better)")
        log(f"  LR FEM + Bilinear vs HR FEM: {improvement_bil:+.2f}%")

        # Count wins
        sr_wins = sum(1 for i in range(len(stats['fem_hr'][metric]))
                      if stats['fem_lr_sr'][metric][i] < stats['fem_hr'][metric][i])
        log(f"  LR FEM + SR wins: {sr_wins}/{num_tests} cases ({sr_wins/num_tests*100:.1f}%)")

    # Overall winner
    log("\n" + "=" * 80)
    log("OVERALL CONCLUSION")
    log("=" * 80)

    total_wins_sr = 0
    total_tests = num_tests * 4  # 4 metrics

    for metric in ['mse', 'mae', 'l_inf', 'relative_l2']:
        sr_wins = sum(1 for i in range(len(stats['fem_hr'][metric]))
                      if stats['fem_lr_sr'][metric][i] < stats['fem_hr'][metric][i])
        total_wins_sr += sr_wins

    win_rate = total_wins_sr / total_tests * 100

    if win_rate > 60:
        conclusion = "LR FEM (92×92) + SR Model is SIGNIFICANTLY BETTER"
    elif win_rate > 50:
        conclusion = "LR FEM (92×92) + SR Model is SLIGHTLY BETTER"
    elif win_rate > 40:
        conclusion = "Both methods are COMPARABLE"
    else:
        conclusion = "HR FEM (256×256) is BETTER"

    log(f"\nWin rate for LR FEM + SR: {win_rate:.1f}%")
    log(f"\nConclusion: {conclusion}")
    log("=" * 80)

    # Save results to JSON
    results_file = os.path.join(output_dir, 'comparison_results.json')
    with open(results_file, 'w') as f:
        json.dump({
            'configuration': {
                'num_tests': num_tests,
                'freq_range': freq_range,
                'sample_types': sample_types
            },
            'statistics': {
                method: {
                    metric: {
                        'mean': float(np.mean(stats[method][metric])),
                        'std': float(np.std(stats[method][metric])),
                        'min': float(np.min(stats[method][metric])),
                        'max': float(np.max(stats[method][metric]))
                    }
                    for metric in ['mse', 'mae', 'l_inf', 'relative_l2']
                }
                for method in ['fem_hr', 'fem_lr_sr', 'fem_lr_bilinear']
            },
            'detailed_results': all_results
        }, f, indent=2)

    log(f"\nSaved detailed results to {results_file}")

    return all_results, stats


def main():
    parser = argparse.ArgumentParser(
        description='Compare FEM at 256x256 vs FEM at 92x92 + SR Model'
    )
    parser.add_argument('--config', type=str, required=True,
                       help='Path to SR model config file')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to SR model checkpoint')
    parser.add_argument('--num_tests', type=int, default=20,
                       help='Number of test cases to run')
    parser.add_argument('--output_dir', type=str, default='fem_vs_sr_comparison',
                       help='Output directory for results')
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU device ID')
    args = parser.parse_args()

    # Set GPU
    torch.cuda.set_device(args.gpu)

    # Load config
    config = utils.load_config(args.config)

    # Load SR model
    log(f'Loading SR model from: {args.checkpoint}')
    model = models.make(config['model']).cuda()
    checkpoint = torch.load(args.checkpoint, map_location=f'cuda:{args.gpu}')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    log(f'Model: {model.__class__.__name__}')
    log(f'Parameters: {utils.compute_num_params(model, text=True)}')
    log('')

    # Run comparison
    results, stats = run_comparison_benchmark(
        model=model,
        num_tests=args.num_tests,
        freq_range=(1, 10),
        sample_types=['single', 'pair', 'superposition'],
        output_dir=args.output_dir
    )

    log('\nComparison complete!')


if __name__ == '__main__':
    main()
