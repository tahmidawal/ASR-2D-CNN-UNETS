"""
Training script for 2D Poisson super-resolution

Trains models to upsample from 92x92 to 256x256 with FEM-level accuracy.
Includes FEM error comparison during validation.
"""

import argparse
import os
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import time
from datetime import datetime

import datasets
import models
from utils import training_utils as utils
from utils.fem_solver import compute_fem_error
from utils.sr_utils import compute_laplacian


def log(message):
    """Simple logging function"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")


def make_data_loader(spec, tag='', epoch=0):
    """Create data loader with on-the-fly generation"""
    if spec is None:
        return None

    dataset = datasets.make(spec['dataset'])

    # Set epoch for training dataset to get variety
    if tag == 'train' and hasattr(dataset, 'set_epoch'):
        dataset.set_epoch(epoch)

    log(f'{tag} dataset: size={len(dataset)}')

    # Sample one item to show structure
    sample = dataset[0]
    for k, v in sample.items():
        if isinstance(v, torch.Tensor):
            log(f'  {k}: shape={tuple(v.shape)}')
        elif isinstance(v, dict):
            log(f'  {k}: dict with {len(v)} items')

    loader = DataLoader(
        dataset,
        batch_size=spec['batch_size'],
        shuffle=(tag == 'train'),
        num_workers=4,
        pin_memory=True
    )
    return loader


def make_data_loaders(config, epoch=0):
    train_loader = make_data_loader(config.get('train_dataset'), tag='train', epoch=epoch)
    val_loader = make_data_loader(config.get('val_dataset'), tag='val')
    return train_loader, val_loader


def prepare_training(config):
    model = models.make(config['model']).cuda()
    optimizer = utils.make_optimizer(model.parameters(), config['optimizer'])
    epoch_start = 1

    # Learning rate scheduler
    lr_scheduler = None
    if config.get('reduce_lr_on_plateau') is not None:
        lr_scheduler = ReduceLROnPlateau(optimizer, **config['reduce_lr_on_plateau'])

    # Early stopping
    early_stopping = None
    if config.get('early_stopping_patience') is not None:
        early_stopping = utils.EarlyStopping(
            patience=config['early_stopping_patience'],
            mode='min'
        )

    log(f'Model: #params={utils.compute_num_params(model, text=True)}')
    return model, optimizer, epoch_start, lr_scheduler, early_stopping


def compute_losses(pred, target, source_hr=None, config=None):
    """
    Compute multiple loss components for super-resolution

    Args:
        pred: (B, 1, H, W) predicted high-res solution
        target: (B, 1, H, W) ground truth high-res solution
        source_hr: (B, 1, H, W) high-res source term (optional, for physics loss)
        config: configuration dict with loss weights

    Returns:
        total_loss: weighted sum of all losses
        loss_components: dict of individual loss values
    """
    loss_weights = config.get('loss_weights', {'mse': 1.0}) if config else {'mse': 1.0}
    loss_components = {}
    total_loss = 0

    # MSE loss (primary)
    if loss_weights.get('mse', 0) > 0:
        mse_loss = F.mse_loss(pred, target)
        loss_components['mse'] = mse_loss.item()
        total_loss += loss_weights['mse'] * mse_loss

    # MAE loss
    if loss_weights.get('mae', 0) > 0:
        mae_loss = F.l1_loss(pred, target)
        loss_components['mae'] = mae_loss.item()
        total_loss += loss_weights['mae'] * mae_loss

    # Gradient loss (preserve edges)
    if loss_weights.get('gradient', 0) > 0:
        # Sobel filters for gradient computation
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3).cuda()
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3).cuda()

        # Compute gradients
        pred_grad_x = F.conv2d(pred, sobel_x, padding=1)
        pred_grad_y = F.conv2d(pred, sobel_y, padding=1)
        target_grad_x = F.conv2d(target, sobel_x, padding=1)
        target_grad_y = F.conv2d(target, sobel_y, padding=1)

        grad_loss = F.mse_loss(pred_grad_x, target_grad_x) + F.mse_loss(pred_grad_y, target_grad_y)
        loss_components['gradient'] = grad_loss.item()
        total_loss += loss_weights['gradient'] * grad_loss

    # Physics loss (solution should satisfy Poisson equation)
    if loss_weights.get('physics', 0) > 0 and source_hr is not None:
        # Compute Laplacian of predicted solution
        laplacian_pred = compute_laplacian(pred)

        # Physics residual: -∇²u - f
        physics_residual = -laplacian_pred - source_hr

        physics_loss = torch.mean(physics_residual ** 2)
        loss_components['physics'] = physics_loss.item()
        total_loss += loss_weights['physics'] * physics_loss

    # Frequency domain loss (preserve spectral content)
    if loss_weights.get('frequency', 0) > 0:
        # Apply FFT
        pred_fft = torch.fft.rfft2(pred)
        target_fft = torch.fft.rfft2(target)

        # Compute magnitude spectrum
        pred_mag = torch.abs(pred_fft)
        target_mag = torch.abs(target_fft)

        freq_loss = F.mse_loss(pred_mag, target_mag)
        loss_components['frequency'] = freq_loss.item()
        total_loss += loss_weights['frequency'] * freq_loss

    return total_loss, loss_components


def train(train_loader, model, optimizer, config, epoch):
    """Train for one epoch"""
    model.train()

    # Use double precision for loss computation if specified
    use_double = config.get('use_double_precision', False)

    metrics_acc = {
        'total_loss': utils.Averager(),
        'mse': utils.Averager(),
        'mae': utils.Averager(),
        'l_inf': utils.Averager(),
        'relative_l2': utils.Averager()
    }

    # Add averagers for additional loss components
    for loss_name in config.get('loss_weights', {}).keys():
        if loss_name not in metrics_acc:
            metrics_acc[f'loss_{loss_name}'] = utils.Averager()

    progress_bar = tqdm(train_loader, desc=f'Train Epoch {epoch}')
    for batch in progress_bar:
        # Move data to GPU
        lr_solution = batch['lr_solution'].cuda()
        hr_solution = batch['hr_solution'].cuda()
        hr_source = batch.get('hr_source', None)
        if hr_source is not None:
            hr_source = hr_source.cuda()

        # Forward pass
        if 'physics' in model.__class__.__name__.lower() and hr_source is not None:
            # Physics-informed model might use source term
            lr_source = batch.get('lr_source', None)
            if lr_source is not None:
                lr_source = lr_source.cuda()
                pred = model(lr_solution, lr_source)
            else:
                pred = model(lr_solution)
        else:
            pred = model(lr_solution)

        # Compute loss
        if use_double:
            pred_double = pred.double()
            hr_solution_double = hr_solution.double()
            hr_source_double = hr_source.double() if hr_source is not None else None
            total_loss, loss_components = compute_losses(
                pred_double, hr_solution_double, hr_source_double, config
            )
        else:
            total_loss, loss_components = compute_losses(
                pred, hr_solution, hr_source, config
            )

        # Backward
        optimizer.zero_grad()
        total_loss.backward()

        # Optional gradient clipping
        if config.get('grad_clip') is not None:
            nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])

        optimizer.step()

        # Compute metrics (on float32 for consistency)
        with torch.no_grad():
            metrics = utils.compute_metrics(pred.float(), hr_solution.float())
            metrics_acc['total_loss'].add(total_loss.item())
            for k, v in metrics.items():
                metrics_acc[k].add(v)
            for k, v in loss_components.items():
                key = f'loss_{k}'
                if key not in metrics_acc:
                    metrics_acc[key] = utils.Averager()
                metrics_acc[key].add(v)

        # Update progress bar
        progress_bar.set_postfix({
            'loss': f"{total_loss.item():.2e}",
            'mse': f"{metrics['mse']:.2e}"
        })

    return {k: v.item() for k, v in metrics_acc.items()}


def evaluate(val_loader, model, config, check_fem=False):
    """Evaluate model on validation set"""
    model.eval()

    metrics_acc = {
        'mse': utils.Averager(),
        'mae': utils.Averager(),
        'l_inf': utils.Averager(),
        'relative_l2': utils.Averager()
    }

    if check_fem:
        metrics_acc['fem_mse'] = utils.Averager()
        metrics_acc['fem_l_inf'] = utils.Averager()

    with torch.no_grad():
        progress_bar = tqdm(val_loader, desc='Validation')
        for batch_idx, batch in enumerate(progress_bar):
            lr_solution = batch['lr_solution'].cuda()
            hr_solution = batch['hr_solution'].cuda()
            hr_source = batch.get('hr_source', None)

            # Forward pass
            if 'physics' in model.__class__.__name__.lower():
                lr_source = batch.get('lr_source', None)
                if lr_source is not None:
                    lr_source = lr_source.cuda()
                    pred = model(lr_solution, lr_source)
                else:
                    pred = model(lr_solution)
            else:
                pred = model(lr_solution)

            # Compute metrics
            metrics = utils.compute_metrics(pred.float(), hr_solution.float())
            for k, v in metrics.items():
                metrics_acc[k].add(v)

            # Compute FEM error periodically (expensive)
            if check_fem and batch_idx % 10 == 0 and hr_source is not None:
                fem_errors = compute_fem_error(pred, hr_source, config['model']['args']['hr_size'])
                metrics_acc['fem_mse'].add(fem_errors['mse'])
                metrics_acc['fem_l_inf'].add(fem_errors['l_inf'])

            # Update progress bar
            progress_bar.set_postfix({
                'mse': f"{metrics['mse']:.2e}",
                'rel_L2': f"{metrics['relative_l2']:.4f}"
            })

    return {k: v.item() for k, v in metrics_acc.items()}


def visualize_predictions(model, val_loader, epoch, save_path, num_samples=3):
    """Create visualization of model predictions"""
    model.eval()

    samples_shown = 0
    fig, axes = plt.subplots(num_samples, 5, figsize=(20, 4*num_samples))

    if num_samples == 1:
        axes = axes.reshape(1, -1)

    with torch.no_grad():
        for batch in val_loader:
            if samples_shown >= num_samples:
                break

            lr_solution = batch['lr_solution'].cuda()
            hr_solution = batch['hr_solution'].cuda()
            hr_source = batch['hr_source'].cuda() if 'hr_source' in batch else None

            # Forward pass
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
                axes[row, 0].set_title(f'LR Input (92x92)')
                axes[row, 0].axis('off')
                plt.colorbar(im, ax=axes[row, 0], fraction=0.046)

                # Bilinear upsampling (baseline)
                bilinear = F.interpolate(
                    lr_solution[i:i+1], size=(256, 256), mode='bilinear', align_corners=False
                )[0, 0].cpu().numpy()
                im = axes[row, 1].imshow(bilinear, cmap='viridis', aspect='auto')
                axes[row, 1].set_title('Bilinear (256x256)')
                axes[row, 1].axis('off')
                plt.colorbar(im, ax=axes[row, 1], fraction=0.046)

                # Model prediction
                pred_img = pred[i, 0].cpu().numpy()
                im = axes[row, 2].imshow(pred_img, cmap='viridis', aspect='auto')
                axes[row, 2].set_title('SR Prediction (256x256)')
                axes[row, 2].axis('off')
                plt.colorbar(im, ax=axes[row, 2], fraction=0.046)

                # Ground truth
                gt_img = hr_solution[i, 0].cpu().numpy()
                im = axes[row, 3].imshow(gt_img, cmap='viridis', aspect='auto')
                axes[row, 3].set_title('Ground Truth (256x256)')
                axes[row, 3].axis('off')
                plt.colorbar(im, ax=axes[row, 3], fraction=0.046)

                # Error map
                error = np.abs(pred_img - gt_img)
                im = axes[row, 4].imshow(error, cmap='hot', aspect='auto')
                axes[row, 4].set_title(f'Abs Error (max: {error.max():.2e})')
                axes[row, 4].axis('off')
                plt.colorbar(im, ax=axes[row, 4], fraction=0.046)

                samples_shown += 1

                if samples_shown >= num_samples:
                    break

    plt.suptitle(f'Super-Resolution Results - Epoch {epoch}', fontsize=16)
    plt.tight_layout()

    vis_path = os.path.join(save_path, f'predictions_epoch_{epoch:04d}.png')
    plt.savefig(vis_path, dpi=100, bbox_inches='tight')
    plt.close()

    log(f'Saved visualization to {vis_path}')


def plot_training_history(history, save_path):
    """Plot training metrics history"""
    epochs = range(1, len(history['train_mse']) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # MSE Loss
    ax = axes[0, 0]
    ax.semilogy(epochs, history['train_mse'], 'b-', label='Train', linewidth=2)
    ax.semilogy(epochs, history['val_mse'], 'r-', label='Val', linewidth=2)
    if 'val_fem_mse' in history and any(history['val_fem_mse']):
        valid_fem = [(e, v) for e, v in zip(epochs, history['val_fem_mse']) if v is not None]
        if valid_fem:
            fem_epochs, fem_vals = zip(*valid_fem)
            ax.semilogy(fem_epochs, fem_vals, 'g--', label='FEM Error', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MSE Loss')
    ax.set_title('Mean Squared Error')
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Relative L2 Error
    ax = axes[0, 1]
    ax.plot(epochs, history['train_relative_l2'], 'b-', label='Train', linewidth=2)
    ax.plot(epochs, history['val_relative_l2'], 'r-', label='Val', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Relative L2 Error')
    ax.set_title('Relative L2 Error')
    ax.grid(True, alpha=0.3)
    ax.legend()

    # L∞ Error
    ax = axes[1, 0]
    ax.semilogy(epochs, history['train_l_inf'], 'b-', label='Train', linewidth=2)
    ax.semilogy(epochs, history['val_l_inf'], 'r-', label='Val', linewidth=2)
    if 'val_fem_l_inf' in history and any(history['val_fem_l_inf']):
        valid_fem = [(e, v) for e, v in zip(epochs, history['val_fem_l_inf']) if v is not None]
        if valid_fem:
            fem_epochs, fem_vals = zip(*valid_fem)
            ax.semilogy(fem_epochs, fem_vals, 'g--', label='FEM L∞', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('L∞ Error')
    ax.set_title('Maximum Absolute Error')
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Learning Rate
    ax = axes[1, 1]
    if 'learning_rate' in history:
        ax.semilogy(epochs, history['learning_rate'], 'k-', linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Learning Rate')
        ax.set_title('Learning Rate Schedule')
        ax.grid(True, alpha=0.3)

    plt.suptitle('Training History', fontsize=16)
    plt.tight_layout()

    history_path = os.path.join(save_path, 'training_history.png')
    plt.savefig(history_path, dpi=100, bbox_inches='tight')
    plt.close()

    log(f'Saved training history to {history_path}')


def main():
    parser = argparse.ArgumentParser(description='Train super-resolution model for 2D Poisson')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--name', type=str, required=True, help='Name for this run')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device ID')
    parser.add_argument('--resume', type=str, help='Path to checkpoint to resume from')
    parser.add_argument('--check_fem_every', type=int, default=20, help='Check FEM error every N epochs')
    args = parser.parse_args()

    # Set GPU
    torch.cuda.set_device(args.gpu)

    # Load config
    config = utils.load_config(args.config)

    # Set random seed
    if config.get('seed') is not None:
        utils.set_random_seed(config['seed'])

    # Create save directory
    save_path = os.path.join('save', args.name)
    os.makedirs(save_path, exist_ok=True)

    # Save config
    config_save_path = os.path.join(save_path, 'config.yaml')
    with open(config_save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

    # Prepare training
    model, optimizer, epoch_start, lr_scheduler, early_stopping = prepare_training(config)

    # Resume from checkpoint if specified
    if args.resume:
        epoch_start, _ = utils.load_checkpoint(args.resume, model, optimizer)
        epoch_start += 1
        log(f'Resumed from epoch {epoch_start}')

    # Training history
    history = {
        'train_mse': [], 'val_mse': [],
        'train_mae': [], 'val_mae': [],
        'train_l_inf': [], 'val_l_inf': [],
        'train_relative_l2': [], 'val_relative_l2': [],
        'val_fem_mse': [], 'val_fem_l_inf': [],
        'learning_rate': []
    }

    best_val_mse = float('inf')
    epoch_max = config.get('epoch_max', 300)
    epoch_val = config.get('epoch_val', 1)
    epoch_vis = config.get('epoch_vis', 10)

    # Training loop
    log('Starting training...')
    for epoch in range(epoch_start, epoch_max + 1):
        # Create data loaders (with epoch for data variety)
        train_loader, val_loader = make_data_loaders(config, epoch)

        # Train
        train_start = time.time()
        train_metrics = train(train_loader, model, optimizer, config, epoch)
        train_time = time.time() - train_start

        # Log training metrics
        log(f'Epoch {epoch}/{epoch_max} - Train ({train_time:.1f}s)')
        utils.print_metrics(train_metrics, prefix='  Train')

        # Validation
        if epoch % epoch_val == 0:
            val_start = time.time()
            check_fem = (epoch % args.check_fem_every == 0)
            val_metrics = evaluate(val_loader, model, config, check_fem=check_fem)
            val_time = time.time() - val_start

            log(f'  Val ({val_time:.1f}s)')
            utils.print_metrics(val_metrics, prefix='  Val')

            # Update history
            for key in ['mse', 'mae', 'l_inf', 'relative_l2']:
                history[f'train_{key}'].append(train_metrics.get(key, 0))
                history[f'val_{key}'].append(val_metrics.get(key, 0))

            if check_fem:
                history['val_fem_mse'].append(val_metrics.get('fem_mse', None))
                history['val_fem_l_inf'].append(val_metrics.get('fem_l_inf', None))
            else:
                history['val_fem_mse'].append(None)
                history['val_fem_l_inf'].append(None)

            history['learning_rate'].append(utils.get_learning_rate(optimizer))

            # Save checkpoint
            is_best = val_metrics['mse'] < best_val_mse
            if is_best:
                best_val_mse = val_metrics['mse']
                log(f'  New best model! MSE: {best_val_mse:.2e}')

            utils.save_checkpoint(
                model, optimizer, epoch, save_path,
                metrics=val_metrics, is_best=is_best
            )

            # Learning rate scheduling
            if lr_scheduler is not None:
                lr_scheduler.step(val_metrics['mse'])
                current_lr = utils.get_learning_rate(optimizer)
                if len(history['learning_rate']) > 1 and current_lr != history['learning_rate'][-2]:
                    log(f'  Learning rate reduced to {current_lr:.2e}')

            # Early stopping
            if early_stopping is not None:
                if early_stopping(val_metrics['mse']):
                    log('Early stopping triggered!')
                    break

        # Visualization
        if epoch % epoch_vis == 0:
            visualize_predictions(model, val_loader, epoch, save_path)

        # Plot training history
        if len(history['train_mse']) > 0:
            plot_training_history(history, save_path)

            # Save history as numpy
            np.save(os.path.join(save_path, 'history.npy'), history)

    log('Training completed!')
    log(f'Best validation MSE: {best_val_mse:.2e}')


if __name__ == '__main__':
    main()