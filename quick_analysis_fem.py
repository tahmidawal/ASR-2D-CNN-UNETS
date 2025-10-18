"""
Quick analysis of existing FEM benchmark data to provide preliminary insights
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# Load the FEM benchmark results
with open('fem_benchmark_realistic/fem_realistic_results.json', 'r') as f:
    fem_data = json.load(f)

print("=" * 80)
print("FEM BENCHMARK RESULTS ANALYSIS")
print("=" * 80)
print("\nComparing FEM accuracy at different resolutions:")
print("  - 92×92 resolution (Low Resolution)")
print("  - 256×256 resolution (High Resolution)")
print("\n" + "=" * 80)

# Extract statistics
stats_92 = fem_data['statistics']['92']['overall']
stats_256 = fem_data['statistics']['256']['overall']

print("\nOVERALL STATISTICS:")
print("-" * 80)

metrics = ['mse', 'mae', 'l_inf', 'relative_l2']
metric_names = {
    'mse': 'MSE (Mean Squared Error)',
    'mae': 'MAE (Mean Absolute Error)',
    'l_inf': 'L∞ (Maximum Error)',
    'relative_l2': 'Relative L2'
}

for metric in metrics:
    val_92 = stats_92[metric]['mean']
    val_256 = stats_256[metric]['mean']

    # Calculate ratio
    if val_256 > 0:
        ratio = val_92 / val_256
        improvement = (val_92 - val_256) / val_92 * 100
    else:
        ratio = 0
        improvement = 0

    print(f"\n{metric_names[metric]}:")
    print(f"  92×92:   {val_92:.4e}")
    print(f"  256×256: {val_256:.4e}")
    print(f"  Ratio (92/256): {ratio:.3f}x")

    if val_256 < val_92:
        print(f"  → 256×256 is {improvement:.2f}% better (lower error)")
    elif val_92 < val_256:
        print(f"  → 92×92 is {-improvement:.2f}% better (lower error)")
    else:
        print(f"  → Same performance")

print("\n" + "=" * 80)
print("ANALYSIS BY SAMPLE TYPE:")
print("-" * 80)

for sample_type in ['single', 'pair', 'superposition']:
    print(f"\n{sample_type.upper()}:")

    if sample_type in fem_data['statistics']['92']['by_type']:
        stats_92_type = fem_data['statistics']['92']['by_type'][sample_type]
        stats_256_type = fem_data['statistics']['256']['by_type'][sample_type]

        mse_92 = stats_92_type['mse']['mean']
        mse_256 = stats_256_type['mse']['mean']

        print(f"  MSE 92×92:   {mse_92:.4e}")
        print(f"  MSE 256×256: {mse_256:.4e}")

        if mse_256 > 0:
            ratio = mse_92 / mse_256
            improvement = (mse_92 - mse_256) / mse_92 * 100
            print(f"  Ratio: {ratio:.3f}x")
            if mse_256 < mse_92:
                print(f"  → 256×256 is {improvement:.2f}% better")
            else:
                print(f"  → 92×92 is {-improvement:.2f}% better")

print("\n" + "=" * 80)
print("KEY INSIGHTS:")
print("-" * 80)

# Calculate average improvement
mse_improvement = (stats_92['mse']['mean'] - stats_256['mse']['mean']) / stats_92['mse']['mean'] * 100
mae_improvement = (stats_92['mae']['mean'] - stats_256['mae']['mean']) / stats_92['mae']['mean'] * 100
linf_improvement = (stats_92['l_inf']['mean'] - stats_256['l_inf']['mean']) / stats_92['l_inf']['mean'] * 100

print(f"\n1. Direct FEM at 256×256 vs 92×92:")
print(f"   - Average MSE improvement: {mse_improvement:.2f}%")
print(f"   - Average MAE improvement: {mae_improvement:.2f}%")
print(f"   - Average L∞ improvement: {linf_improvement:.2f}%")

avg_improvement = (mse_improvement + mae_improvement + linf_improvement) / 3

if avg_improvement > 10:
    print(f"\n2. CONCLUSION: 256×256 FEM is significantly better (~{avg_improvement:.1f}% improvement)")
    print("   However, the question remains:")
    print("   Can 92×92 FEM + SR model match or beat direct 256×256 FEM?")
elif avg_improvement > 0:
    print(f"\n2. CONCLUSION: 256×256 FEM is slightly better (~{avg_improvement:.1f}% improvement)")
    print("   The gap is small - SR model may be able to close it!")
else:
    print(f"\n2. CONCLUSION: Both resolutions perform similarly")
    print("   92×92 FEM + SR model might be competitive!")

print("\n3. Next Step: Compare 92×92 FEM + SR model vs direct 256×256 FEM")
print("   This comparison is currently running in the submitted job.")

print("\n" + "=" * 80)

# Create visualization
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# MSE comparison
ax = axes[0, 0]
resolutions = [92, 256]
mse_means = [stats_92['mse']['mean'], stats_256['mse']['mean']]
mse_stds = [stats_92['mse']['std'], stats_256['mse']['std']]
ax.bar(resolutions, mse_means, yerr=mse_stds, alpha=0.7, capsize=5)
ax.set_xlabel('Resolution', fontsize=12)
ax.set_ylabel('MSE (log scale)', fontsize=12)
ax.set_title('FEM MSE by Resolution', fontsize=14, weight='bold')
ax.set_yscale('log')
ax.set_xticks(resolutions)
ax.set_xticklabels([f'{r}×{r}' for r in resolutions])
ax.grid(True, alpha=0.3, axis='y')

# MAE comparison
ax = axes[0, 1]
mae_means = [stats_92['mae']['mean'], stats_256['mae']['mean']]
mae_stds = [stats_92['mae']['std'], stats_256['mae']['std']]
ax.bar(resolutions, mae_means, yerr=mae_stds, alpha=0.7, capsize=5, color='orange')
ax.set_xlabel('Resolution', fontsize=12)
ax.set_ylabel('MAE', fontsize=12)
ax.set_title('FEM MAE by Resolution', fontsize=14, weight='bold')
ax.set_xticks(resolutions)
ax.set_xticklabels([f'{r}×{r}' for r in resolutions])
ax.grid(True, alpha=0.3, axis='y')

# L∞ comparison
ax = axes[1, 0]
linf_means = [stats_92['l_inf']['mean'], stats_256['l_inf']['mean']]
linf_stds = [stats_92['l_inf']['std'], stats_256['l_inf']['std']]
ax.bar(resolutions, linf_means, yerr=linf_stds, alpha=0.7, capsize=5, color='green')
ax.set_xlabel('Resolution', fontsize=12)
ax.set_ylabel('L∞ Error', fontsize=12)
ax.set_title('FEM Maximum Error by Resolution', fontsize=14, weight='bold')
ax.set_xticks(resolutions)
ax.set_xticklabels([f'{r}×{r}' for r in resolutions])
ax.grid(True, alpha=0.3, axis='y')

# Improvement percentages
ax = axes[1, 1]
metrics_list = ['MSE', 'MAE', 'L∞']
improvements = [mse_improvement, mae_improvement, linf_improvement]
colors = ['blue' if imp > 0 else 'red' for imp in improvements]
bars = ax.bar(metrics_list, improvements, alpha=0.7, color=colors)
ax.axhline(y=0, color='black', linestyle='--', linewidth=1)
ax.set_xlabel('Metric', fontsize=12)
ax.set_ylabel('Improvement (%)', fontsize=12)
ax.set_title('256×256 Improvement over 92×92', fontsize=14, weight='bold')
ax.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar, imp in zip(bars, improvements):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{imp:.1f}%', ha='center', va='bottom' if imp > 0 else 'top',
            fontsize=10, weight='bold')

plt.suptitle('FEM Accuracy Analysis: 92×92 vs 256×256', fontsize=16, weight='bold')
plt.tight_layout()

plt.savefig('fem_resolution_comparison.png', dpi=150, bbox_inches='tight')
print("\nVisualization saved to: fem_resolution_comparison.png")
print("=" * 80)
