# Quick Start Guide - Super-Resolution System

## 🚀 Current Running Jobs

### Training Jobs (A100 GPUs)
1. **Job 19307713**: 20k training samples, 2k validation
2. **Job 19308372**: 10k training samples, 1k validation
3. **Job 19308894**: FEM baseline benchmark (CPU)

## 📊 What's Being Tested

### Super-Resolution Training
- **Task**: Upsample 92×92 → 256×256
- **Target**: < 1e-8 MSE (FEM-level accuracy)
- **Model**: U-Net Direct (20.55M parameters)
- **GPU**: A100 (much faster than P100)
- **Batch Size**: 16

### FEM Baseline Benchmark
- **Purpose**: Measure FEM accuracy at both resolutions
- **Resolutions**: 92×92 and 256×256
- **Comparisons**: FEM vs Analytical solutions
- **Tests**: 100 random frequency combinations
- **Output**: `fem_benchmark/` directory

## 📈 Expected Results

### FEM Baseline (from benchmark)
At **92×92** resolution:
- Expected MSE: ~1e-5 to 1e-6
- Expected L∞: ~1e-4 to 1e-5
- Convergence: O(h²)

At **256×256** resolution:
- Expected MSE: ~1e-7 to 1e-8
- Expected L∞: ~1e-5 to 1e-6
- This sets our SR target

### Super-Resolution Goals
- **Beat bilinear**: ~90%+ improvement
- **Match FEM**: < 10× FEM error at 256×256
- **Target MSE**: < 1e-8

## 📂 Output Structure

```
20256-10-16-ASR/
├── save/
│   ├── sr_baseline/          # 20k samples model
│   │   ├── epoch-best.pth
│   │   ├── epoch-last.pth
│   │   └── training_history.png
│   └── sr_baseline_10k/      # 10k samples model
│       └── ...
│
├── results/
│   ├── sr_baseline/          # Evaluation results
│   └── sr_baseline_10k/
│
├── test_results/
│   ├── sr_baseline/          # FEM comparison tests
│   └── sr_baseline_10k/
│
├── fem_benchmark/            # FEM baseline results
│   ├── fem_benchmark_results.json
│   ├── fem_benchmark_comparison.png
│   └── fem_benchmark_summary.txt
│
└── logs/                     # Training logs
```

## 🔍 Monitor Progress

### Check Job Status
```bash
squeue -u $USER
```

### Watch Training Logs
```bash
# 20k samples
tail -f logs/sr_baseline_19307713.out

# 10k samples
tail -f logs/sr_baseline_10k_19308372.out

# FEM benchmark
tail -f logs/fem_benchmark_19308894.out
```

### Check Errors
```bash
tail -f logs/sr_baseline_10k_19308372.err
```

## 📊 Key Metrics to Track

### During Training
- **MSE**: Should decrease to < 1e-7
- **Relative L2**: Should be < 1e-4
- **Learning Rate**: Will decrease with plateau
- **FEM Error**: Checked every 20 epochs

### After Training
1. **SR vs Analytical**: How close to ground truth?
2. **SR vs FEM**: Is it FEM-level accurate?
3. **SR vs Bilinear**: How much improvement?
4. **Frequency Analysis**: Performance on different frequencies

## 🎯 Success Criteria

✅ **Primary Goal**: MSE < 1e-8 (matching direct 256×256 FEM)

✅ **Secondary Goals**:
- L∞ error < 1e-6
- Relative L2 < 1e-4
- > 90% improvement over bilinear
- Consistent across frequency range [1, 10]

## 📝 FEM Benchmark Output

The FEM benchmark (Job 19308894) will produce:

1. **JSON Results**: Detailed metrics for all test cases
2. **Comparison Plots**:
   - MSE vs frequency
   - L∞ vs frequency
   - Resolution comparison
   - Convergence rate analysis
3. **Summary Table**: Statistics for each resolution

This establishes the baseline accuracy that FEM achieves, which our SR model should match or exceed.

## 🔬 What This Tells Us

### From FEM Benchmark:
- **92×92 FEM Error**: How accurate is low-res FEM?
- **256×256 FEM Error**: Our target accuracy
- **Convergence Rate**: Confirms O(h²) theoretical rate
- **Frequency Dependence**: Which frequencies are harder?

### From SR Training:
- **Can we match FEM?**: SR error ≈ FEM error at 256×256
- **Is 10k enough?**: Compare 10k vs 20k results
- **Training efficiency**: A100 speedup over P100

## 🚀 Next Steps

1. **Wait for FEM benchmark** (~1-2 hours)
   - Review `fem_benchmark/fem_benchmark_summary.txt`
   - Note the MSE at 256×256 (this is our target)

2. **Monitor SR training** (~4-6 hours)
   - Check validation MSE every epoch
   - Watch for learning rate reductions
   - Verify FEM comparisons every 20 epochs

3. **Compare results**
   - Which dataset size (10k vs 20k) performs better?
   - Does SR achieve < 10× FEM error?
   - What's the improvement over bilinear?

4. **If needed, refine**
   - Adjust loss weights (gradient, physics)
   - Try curriculum learning
   - Use refined config with double precision

## 📞 Quick Commands

```bash
# Submit more training jobs
sbatch scripts/train_progressive.sh
sbatch scripts/train_physics.sh

# Check specific job
squeue -j 19308372

# Cancel job
scancel 19308372

# Check GPU usage
nvidia-smi  # (if on compute node)

# Quick test
python benchmark_fem_accuracy.py --resolutions 92 --num_tests 10
```

## 🎓 Understanding the Results

**FEM Error at 256×256** = Theoretical best we can achieve
**SR Error at 256×256** = What our model achieves
**Goal**: SR Error ≤ FEM Error × 10

If FEM at 256×256 has MSE of 1e-7, then:
- ✅ SR MSE < 1e-6 would be acceptable
- ✅ SR MSE < 1e-7 would be excellent
- 🎯 SR MSE < 1e-8 would exceed FEM!

The benchmark will tell us exactly what target to aim for!
