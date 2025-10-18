#!/bin/bash
# Submit all training jobs

echo "Submitting all super-resolution training jobs..."

# Submit baseline
JOB1=$(sbatch scripts/train_baseline.sh | awk '{print $4}')
echo "Baseline job submitted: $JOB1"

# Submit progressive (can run in parallel)
JOB2=$(sbatch scripts/train_progressive.sh | awk '{print $4}')
echo "Progressive job submitted: $JOB2"

# Submit physics-informed (can run in parallel)
JOB3=$(sbatch scripts/train_physics.sh | awk '{print $4}')
echo "Physics-informed job submitted: $JOB3"

# Submit curriculum (can run in parallel)
JOB4=$(sbatch scripts/train_curriculum.sh | awk '{print $4}')
echo "Curriculum job submitted: $JOB4"

# Submit refined (depends on baseline for initialization)
JOB5=$(sbatch --dependency=afterok:$JOB1 scripts/train_refined.sh | awk '{print $4}')
echo "Refined job submitted (after baseline): $JOB5"

echo ""
echo "All jobs submitted!"
echo "Monitor with: squeue -u $USER"
echo "Check logs in: logs/"