"""
Training utilities for super-resolution models
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import yaml
import os
from typing import Dict, Any, Optional


class Averager:
    """Compute average of a stream of values"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0
        self.count = 0

    def add(self, value, count=1):
        self.sum += value * count
        self.count += count

    def item(self):
        if self.count == 0:
            return 0
        return self.sum / self.count


def compute_num_params(model, text=True):
    """Count number of parameters in model"""
    n_params = sum(p.numel() for p in model.parameters())
    if text:
        if n_params >= 1e6:
            return f'{n_params/1e6:.2f}M'
        elif n_params >= 1e3:
            return f'{n_params/1e3:.2f}K'
        else:
            return str(n_params)
    return n_params


def make_optimizer(params, optimizer_spec):
    """Create optimizer from config specification"""
    name = optimizer_spec['name']
    args = optimizer_spec.get('args', {})

    if name == 'adam':
        return optim.Adam(params, **args)
    elif name == 'adamw':
        return optim.AdamW(params, **args)
    elif name == 'sgd':
        return optim.SGD(params, **args)
    elif name == 'rmsprop':
        return optim.RMSprop(params, **args)
    else:
        raise ValueError(f"Unknown optimizer: {name}")


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_checkpoint(model, optimizer, epoch, save_path, metrics=None, is_best=False):
    """Save model checkpoint - only saves best and last to avoid disk clutter"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }

    if metrics is not None:
        checkpoint['metrics'] = metrics

    # Don't save individual epoch files, only best and last
    # This prevents accumulating hundreds of checkpoint files

    # Save as best if specified
    if is_best:
        best_path = os.path.join(save_path, 'epoch-best.pth')
        torch.save(checkpoint, best_path)
        checkpoint_path = best_path
    else:
        checkpoint_path = os.path.join(save_path, 'epoch-last.pth')

    # Always save as last
    last_path = os.path.join(save_path, 'epoch-last.pth')
    torch.save(checkpoint, last_path)

    return checkpoint_path


def load_checkpoint(checkpoint_path, model, optimizer=None):
    """Load model checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    epoch = checkpoint.get('epoch', 0)
    metrics = checkpoint.get('metrics', {})

    return epoch, metrics


def set_random_seed(seed):
    """Set random seed for reproducibility"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_learning_rate(optimizer):
    """Get current learning rate from optimizer"""
    for param_group in optimizer.param_groups:
        return param_group['lr']
    return None


class EarlyStopping:
    """Early stopping to prevent overfitting"""

    def __init__(self, patience=50, delta=0, mode='min'):
        self.patience = patience
        self.delta = delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score):
        if self.mode == 'min':
            score = -score

        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0

        return self.early_stop


def compute_metrics(pred, target):
    """
    Compute comprehensive error metrics

    Args:
        pred: (B, C, H, W) predicted tensor
        target: (B, C, H, W) target tensor

    Returns:
        dict of metrics
    """
    with torch.no_grad():
        # MSE
        mse = torch.mean((pred - target) ** 2).item()

        # MAE
        mae = torch.mean(torch.abs(pred - target)).item()

        # L∞ (max absolute error)
        l_inf = torch.max(torch.abs(pred - target)).item()

        # Relative L2 error
        batch_size = pred.shape[0]
        relative_l2_batch = []

        for i in range(batch_size):
            pred_i = pred[i].view(-1)
            target_i = target[i].view(-1)

            l2_error = torch.sqrt(torch.sum((pred_i - target_i) ** 2))
            l2_norm = torch.sqrt(torch.sum(target_i ** 2))
            relative_l2_batch.append((l2_error / (l2_norm + 1e-10)).item())

        relative_l2 = np.mean(relative_l2_batch)

    return {
        'mse': mse,
        'mae': mae,
        'l_inf': l_inf,
        'relative_l2': relative_l2
    }


def print_metrics(metrics, prefix=''):
    """Print metrics in a formatted way"""
    if prefix:
        prefix = f"{prefix} - "

    parts = []
    for key, value in metrics.items():
        if key in ['mse', 'mae', 'l_inf']:
            parts.append(f"{key}: {value:.2e}")
        elif key == 'relative_l2':
            parts.append(f"rel_L2: {value:.4f}")
        else:
            parts.append(f"{key}: {value:.4f}")

    print(prefix + " | ".join(parts))