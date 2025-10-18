"""
Super-Resolution Utilities

Contains downsampling and upsampling functions for creating SR training pairs.
"""

import torch
import torch.nn.functional as F
import numpy as np


def downsample_2d(high_res, target_size, method='bilinear'):
    """
    Downsample high-resolution data to low-resolution

    Args:
        high_res: (B, C, H, W) or (C, H, W) or (H, W) high-resolution tensor/array
        target_size: (H_target, W_target) or int for square output
        method: 'bilinear', 'nearest', 'area', or 'bicubic'

    Returns:
        low_res: downsampled data with shape (..., H_target, W_target)
    """
    if isinstance(target_size, int):
        target_size = (target_size, target_size)

    # Convert numpy to torch if needed
    is_numpy = isinstance(high_res, np.ndarray)
    if is_numpy:
        high_res = torch.from_numpy(high_res).float()

    # Handle different input dimensions
    original_shape = high_res.shape
    if high_res.dim() == 2:
        high_res = high_res.unsqueeze(0).unsqueeze(0)  # Add batch and channel dims
    elif high_res.dim() == 3:
        high_res = high_res.unsqueeze(0)  # Add batch dim

    # Perform downsampling
    if method == 'area':
        # Area interpolation (good for downsampling)
        low_res = F.interpolate(high_res, size=target_size, mode='area')
    elif method == 'bilinear':
        low_res = F.interpolate(high_res, size=target_size, mode='bilinear', align_corners=False)
    elif method == 'bicubic':
        low_res = F.interpolate(high_res, size=target_size, mode='bicubic', align_corners=False)
    elif method == 'nearest':
        low_res = F.interpolate(high_res, size=target_size, mode='nearest')
    else:
        raise ValueError(f"Unknown downsampling method: {method}")

    # Restore original shape structure
    if len(original_shape) == 2:
        low_res = low_res.squeeze(0).squeeze(0)
    elif len(original_shape) == 3:
        low_res = low_res.squeeze(0)

    # Convert back to numpy if input was numpy
    if is_numpy:
        low_res = low_res.numpy()

    return low_res


def upsample_2d(low_res, target_size, method='bilinear'):
    """
    Upsample low-resolution data to high-resolution

    Args:
        low_res: (B, C, H, W) or (C, H, W) or (H, W) low-resolution tensor/array
        target_size: (H_target, W_target) or int for square output
        method: 'bilinear', 'nearest', or 'bicubic'

    Returns:
        high_res: upsampled data with shape (..., H_target, W_target)
    """
    if isinstance(target_size, int):
        target_size = (target_size, target_size)

    # Convert numpy to torch if needed
    is_numpy = isinstance(low_res, np.ndarray)
    if is_numpy:
        low_res = torch.from_numpy(low_res).float()

    # Handle different input dimensions
    original_shape = low_res.shape
    if low_res.dim() == 2:
        low_res = low_res.unsqueeze(0).unsqueeze(0)  # Add batch and channel dims
    elif low_res.dim() == 3:
        low_res = low_res.unsqueeze(0)  # Add batch dim

    # Perform upsampling
    if method == 'bilinear':
        high_res = F.interpolate(low_res, size=target_size, mode='bilinear', align_corners=False)
    elif method == 'bicubic':
        high_res = F.interpolate(low_res, size=target_size, mode='bicubic', align_corners=False)
    elif method == 'nearest':
        high_res = F.interpolate(low_res, size=target_size, mode='nearest')
    else:
        raise ValueError(f"Unknown upsampling method: {method}")

    # Restore original shape structure
    if len(original_shape) == 2:
        high_res = high_res.squeeze(0).squeeze(0)
    elif len(original_shape) == 3:
        high_res = high_res.squeeze(0)

    # Convert back to numpy if input was numpy
    if is_numpy:
        high_res = high_res.numpy()

    return high_res


def compute_laplacian(u, dx=None, dy=None):
    """
    Compute the Laplacian of a 2D field using finite differences

    Args:
        u: (B, C, H, W) or (H, W) tensor/array
        dx: grid spacing in x direction (if None, assumes 1/(W-1))
        dy: grid spacing in y direction (if None, assumes 1/(H-1))

    Returns:
        laplacian: ∇²u = ∂²u/∂x² + ∂²u/∂y²
    """
    if isinstance(u, np.ndarray):
        u = torch.from_numpy(u).float()

    # Handle dimensions
    if u.dim() == 2:
        u = u.unsqueeze(0).unsqueeze(0)
        squeeze_output = True
    elif u.dim() == 3:
        u = u.unsqueeze(0)
        squeeze_output = True
    else:
        squeeze_output = False

    B, C, H, W = u.shape

    # Default grid spacing
    if dx is None:
        dx = 1.0 / (W - 1)
    if dy is None:
        dy = 1.0 / (H - 1)

    # Compute second derivatives using central differences
    # Pad the tensor to handle boundaries
    u_padded = F.pad(u, (1, 1, 1, 1), mode='replicate')

    # ∂²u/∂x²
    d2u_dx2 = (u_padded[:, :, 1:-1, 2:] - 2*u_padded[:, :, 1:-1, 1:-1] + u_padded[:, :, 1:-1, :-2]) / (dx**2)

    # ∂²u/∂y²
    d2u_dy2 = (u_padded[:, :, 2:, 1:-1] - 2*u_padded[:, :, 1:-1, 1:-1] + u_padded[:, :, :-2, 1:-1]) / (dy**2)

    # Laplacian
    laplacian = d2u_dx2 + d2u_dy2

    if squeeze_output:
        laplacian = laplacian.squeeze(0)
        if laplacian.dim() > 2:
            laplacian = laplacian.squeeze(0)

    return laplacian


def compute_gradient(u, dx=None, dy=None):
    """
    Compute the gradient of a 2D field

    Args:
        u: (B, C, H, W) or (H, W) tensor/array
        dx: grid spacing in x direction
        dy: grid spacing in y direction

    Returns:
        grad_x: ∂u/∂x
        grad_y: ∂u/∂y
    """
    if isinstance(u, np.ndarray):
        u = torch.from_numpy(u).float()

    # Handle dimensions
    if u.dim() == 2:
        u = u.unsqueeze(0).unsqueeze(0)
        squeeze_output = True
    elif u.dim() == 3:
        u = u.unsqueeze(0)
        squeeze_output = True
    else:
        squeeze_output = False

    B, C, H, W = u.shape

    # Default grid spacing
    if dx is None:
        dx = 1.0 / (W - 1)
    if dy is None:
        dy = 1.0 / (H - 1)

    # Compute gradients using central differences
    # Pad the tensor to handle boundaries
    u_padded = F.pad(u, (1, 1, 1, 1), mode='replicate')

    # ∂u/∂x
    grad_x = (u_padded[:, :, 1:-1, 2:] - u_padded[:, :, 1:-1, :-2]) / (2 * dx)

    # ∂u/∂y
    grad_y = (u_padded[:, :, 2:, 1:-1] - u_padded[:, :, :-2, 1:-1]) / (2 * dy)

    if squeeze_output:
        grad_x = grad_x.squeeze(0)
        grad_y = grad_y.squeeze(0)
        if grad_x.dim() > 2:
            grad_x = grad_x.squeeze(0)
            grad_y = grad_y.squeeze(0)

    return grad_x, grad_y


def create_gaussian_kernel(size=5, sigma=1.0):
    """
    Create a 2D Gaussian kernel for anti-aliasing

    Args:
        size: kernel size (should be odd)
        sigma: standard deviation of Gaussian

    Returns:
        kernel: (1, 1, size, size) Gaussian kernel tensor
    """
    if size % 2 == 0:
        size += 1  # Make sure size is odd

    # Create coordinate grids
    x = torch.arange(size).float() - size // 2
    y = torch.arange(size).float() - size // 2
    x, y = torch.meshgrid(x, y, indexing='xy')

    # Gaussian kernel
    kernel = torch.exp(-(x**2 + y**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()

    # Reshape for convolution
    kernel = kernel.unsqueeze(0).unsqueeze(0)

    return kernel


def antialias_downsample(high_res, target_size, sigma=None):
    """
    Downsample with anti-aliasing using Gaussian blur

    Args:
        high_res: (B, C, H, W) or (C, H, W) or (H, W) high-resolution tensor
        target_size: target resolution
        sigma: Gaussian kernel sigma (if None, computed based on downsampling factor)

    Returns:
        low_res: anti-aliased downsampled tensor
    """
    if isinstance(high_res, np.ndarray):
        high_res = torch.from_numpy(high_res).float()
        return_numpy = True
    else:
        return_numpy = False

    # Handle dimensions
    original_shape = high_res.shape
    if high_res.dim() == 2:
        high_res = high_res.unsqueeze(0).unsqueeze(0)
    elif high_res.dim() == 3:
        high_res = high_res.unsqueeze(0)

    B, C, H, W = high_res.shape

    if isinstance(target_size, int):
        target_h = target_w = target_size
    else:
        target_h, target_w = target_size

    # Compute downsampling factors
    factor_h = H / target_h
    factor_w = W / target_w

    # Compute sigma if not provided
    if sigma is None:
        sigma = max(factor_h, factor_w) / 2

    # Create Gaussian kernel
    kernel_size = int(2 * np.ceil(3 * sigma) + 1)
    kernel = create_gaussian_kernel(kernel_size, sigma)
    kernel = kernel.repeat(C, 1, 1, 1)

    # Apply Gaussian blur
    blurred = F.conv2d(high_res, kernel, padding=kernel_size//2, groups=C)

    # Downsample
    low_res = F.interpolate(blurred, size=(target_h, target_w), mode='bilinear', align_corners=False)

    # Restore original shape structure
    if len(original_shape) == 2:
        low_res = low_res.squeeze(0).squeeze(0)
    elif len(original_shape) == 3:
        low_res = low_res.squeeze(0)

    if return_numpy:
        low_res = low_res.numpy()

    return low_res