# Super-Resolution for 2D Poisson Equation Solver

## Overview

This project implements a deep learning-based super-resolution system for the 2D Poisson equation, upsampling solutions from low-resolution (92×92) to high-resolution (256×256) with FEM-level accuracy (target: < 1e-8 MSE).

The system builds upon the successful U-Net architecture that achieved 3.7e-9 MSE on 1D Poisson problems, extending it to the more challenging 2D super-resolution task.

## Key Features

- **Super-Resolution**: 92×92 → 256×256 (2.78× upsampling factor)
- **Target Accuracy**: < 1e-8 MSE (matching direct FEM solvers)
- **Physics-Informed**: Optional physics constraints ensure solutions satisfy the Poisson equation
- **On-the-fly Data Generation**: No storage requirements, analytical solutions generated during training
- **Multiple Architectures**: Direct, progressive, residual, and physics-informed approaches
- **FEM Comparison**: Built-in comparison with finite element method accuracy

## Problem Statement

The 2D Poisson equation with Dirichlet boundary conditions:
```
-∇²u = -∂²u/∂x² - ∂²u/∂y² = f(x,y)  on (x,y) ∈ [0,1]×[0,1]
u(x,y) = 0 on the boundary
```

For sinusoidal source terms `f(x,y) = sin(2πkx)sin(2πly)`, analytical solutions exist:
```
u(x,y) = sin(2πkx)sin(2πly) / (4π²(k² + l²))
```

## Project Structure

```
20256-10-16-ASR/
├── configs/                      # Configuration files
│   ├── poisson2d_sr_baseline.yaml      # Basic super-resolution
│   ├── poisson2d_sr_progressive.yaml   # Progressive upsampling
│   ├── poisson2d_sr_physics.yaml       # Physics-informed
│   ├── poisson2d_sr_refined.yaml       # Best configuration
│   └── poisson2d_sr_curriculum.yaml    # Curriculum learning
│
├── models/                       # Neural network architectures
│   ├── __init__.py
│   └── poisson2d_sr_models.py   # SR model implementations
│
├── datasets/                     # Dataset classes
│   ├── __init__.py
│   └── poisson2d_sr_dataset.py  # On-the-fly SR data generation
│
├── utils/                        # Utility functions
│   ├── __init__.py
│   ├── poisson2d_solver.py      # Analytical solutions
│   ├── sr_utils.py              # Super-resolution utilities
│   ├── fem_solver.py            # FEM solver for comparison
│   └── training_utils.py        # Training helpers
│
├── scripts/                      # Job submission scripts
│   ├── train_baseline.sh        # Train baseline model
│   ├── train_progressive.sh     # Train progressive model
│   ├── train_physics.sh         # Train physics-informed model
│   ├── train_curriculum.sh      # Train with curriculum
│   ├── train_refined.sh         # Train best configuration
│   └── train_all.sh            # Submit all jobs
│
├── train_poisson2d_sr.py        # Main training script
├── eval_poisson2d_sr.py         # Evaluation script
├── test_sr_accuracy.py          # FEM accuracy comparison
│
├── save/                         # Model checkpoints (created during training)
├── results/                      # Evaluation results (created during evaluation)
├── test_results/                # Accuracy test results (created during testing)
└── logs/                        # Training logs (created during training)
```

## Model Architectures

### 1. **Direct U-Net** (`sr-unet-direct`)
- Immediately upsamples to target resolution
- Applies U-Net refinement at high resolution
- Best for capturing fine details

### 2. **Progressive U-Net** (`sr-unet-progressive`)
- Gradually upsamples through decoder levels
- Better for smooth transitions
- Reduces aliasing artifacts

### 3. **Residual Learning** (`sr-residual`)
- Learns residual between bilinear upsampling and true solution
- Efficient for small corrections
- Good baseline comparison

### 4. **Physics-Informed** (`sr-physics-informed`)
- Incorporates Poisson equation constraints
- Additional physics consistency loss
- Uses source term as auxiliary input

### 5. **Multi-scale** (`sr-multiscale`)
- Processes features at multiple scales
- Better frequency preservation
- Robust to different frequency content

## Installation

### Requirements
- Python 3.10+
- PyTorch 2.0+
- CUDA 11.0+ (for GPU training)
- NumPy, SciPy, Matplotlib
- tqdm, PyYAML

### Setup
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install numpy scipy matplotlib tqdm pyyaml
```

## Usage

### Quick Start

1. **Train baseline model**:
```bash
sbatch scripts/train_baseline.sh
# Or directly:
python train_poisson2d_sr.py \
    --config configs/poisson2d_sr_baseline.yaml \
    --name sr_baseline \
    --gpu 0
```

2. **Evaluate trained model**:
```bash
python eval_poisson2d_sr.py \
    --config configs/poisson2d_sr_baseline.yaml \
    --checkpoint save/sr_baseline/epoch-best.pth \
    --output_dir results/sr_baseline \
    --gpu 0
```

3. **Test accuracy vs FEM**:
```bash
python test_sr_accuracy.py \
    --config configs/poisson2d_sr_baseline.yaml \
    --checkpoint save/sr_baseline/epoch-best.pth \
    --gpu 0 \
    --num_tests 50 \
    --output_dir test_results/sr_baseline
```

### Train All Models
```bash
# Submit all training jobs
bash scripts/train_all.sh

# Monitor jobs
squeue -u $USER

# Check logs
tail -f logs/sr_baseline_*.out
```

## Configuration

Key parameters in config files:

```yaml
model:
  name: sr-unet-direct
  args:
    base_channels: 64      # Model capacity
    num_levels: 5          # U-Net depth
    lr_size: 92           # Input resolution
    hr_size: 256          # Output resolution

loss_weights:
  mse: 1.0                # Primary loss
  gradient: 0.1           # Edge preservation
  physics: 0.01           # Physics consistency
  frequency: 0.001        # Frequency preservation

optimizer:
  name: adam
  args:
    lr: 1.0e-3            # Learning rate

epoch_max: 300            # Training epochs
early_stopping_patience: 50
```

## Loss Functions

### 1. **MSE Loss** (Primary)
- Direct pixel-wise comparison
- Main optimization target

### 2. **Gradient Loss**
- Preserves edges and sharp features
- Uses Sobel operators

### 3. **Physics Loss**
- Ensures solution satisfies Poisson equation
- Computes residual: ||∇²u + f||²

### 4. **Frequency Loss**
- Preserves spectral content
- FFT-based comparison

## Training Strategy

### Standard Training
1. Start with MSE loss only
2. Add auxiliary losses gradually
3. Use learning rate scheduling (ReduceLROnPlateau)
4. Early stopping based on validation MSE

### Curriculum Learning
1. Start with low-frequency samples (easier)
2. Gradually increase frequency range
3. Always validate on full frequency range
4. Helps avoid local minima

### Best Practices
- Use anti-aliasing for downsampling
- Double precision for losses < 1e-6
- Gradient clipping for stability
- Regular FEM comparison (every 20-30 epochs)

## Evaluation Metrics

### Primary Metrics
- **MSE**: Mean Squared Error (target: < 1e-8)
- **MAE**: Mean Absolute Error
- **L∞**: Maximum absolute error
- **Relative L2**: ||error||₂ / ||target||₂

### FEM Comparison
- **FEM MSE**: Error vs finite element solution
- **FEM L∞**: Maximum error vs FEM
- **Accuracy Ratio**: SR_error / FEM_error

### Physics Consistency
- **Physics Residual**: ||∇²u + f||²
- **Boundary Satisfaction**: Max boundary value

## Results

### Expected Performance

| Model | MSE vs Analytical | MSE vs FEM | Relative L2 | Training Time |
|-------|------------------|------------|-------------|---------------|
| Bilinear Baseline | ~1e-4 | ~1e-4 | ~0.01 | N/A |
| Direct U-Net | ~1e-7 to 1e-8 | ~1e-7 | ~1e-4 | 8-12 hours |
| Physics-Informed | ~5e-8 to 1e-8 | ~5e-8 | ~5e-5 | 12-16 hours |
| Refined (Best) | **< 1e-8** | **< 1e-8** | **< 1e-4** | 20-24 hours |

### Frequency-Dependent Performance
- Low frequencies (k,l ≤ 3): Excellent (< 1e-9 MSE)
- Mid frequencies (k,l ≤ 7): Very good (< 1e-8 MSE)
- High frequencies (k,l ≤ 10): Good (< 5e-8 MSE)

## Visualization

The system generates comprehensive visualizations:

1. **Training History**: Loss curves, learning rate schedule
2. **Predictions**: LR input, SR output, ground truth, error maps
3. **Frequency Analysis**: Performance vs frequency content
4. **FEM Comparison**: Direct comparison with FEM solutions

## Troubleshooting

### Common Issues

1. **Out of Memory**:
   - Reduce batch size in config
   - Use gradient accumulation
   - Reduce model size (base_channels)

2. **Slow Convergence**:
   - Check learning rate (try 5e-4 or 1e-4)
   - Enable curriculum learning
   - Increase model capacity

3. **High-Frequency Artifacts**:
   - Enable anti-aliasing in dataset
   - Increase frequency loss weight
   - Use progressive upsampling

4. **Physics Inconsistency**:
   - Increase physics loss weight
   - Use physics-informed model
   - Check boundary conditions

## Advanced Features

### Custom Frequency Range
```python
# Test on specific frequencies
python test_sr_accuracy.py \
    --visualize_cases 3 5 7 9  # Test (k,l) = (3,5) and (7,9)
```

### Resume Training
```python
python train_poisson2d_sr.py \
    --config configs/poisson2d_sr_baseline.yaml \
    --name sr_baseline \
    --resume save/sr_baseline/epoch-last.pth
```

### Multi-GPU Training
Currently single-GPU only. For multi-GPU, wrap model with `DataParallel`:
```python
model = nn.DataParallel(model, device_ids=[0, 1])
```

## Citation

If you use this code in your research, please cite:

```bibtex
@software{poisson_sr_2024,
  title = {Super-Resolution for 2D Poisson Equation Solver},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/poisson-sr}
}
```

## Acknowledgments

This project builds upon the successful 1D Poisson solver that achieved FEM-level accuracy using U-Net architectures. Special thanks to the original implementation in `2025-10-15-ASR-1D`.

## License

MIT License - See LICENSE file for details

## Contact

For questions or issues, please open an issue on GitHub or contact [your-email@example.com]