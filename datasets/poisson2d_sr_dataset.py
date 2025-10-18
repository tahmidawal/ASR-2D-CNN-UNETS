"""
Super-Resolution Dataset for 2D Poisson Problem

Generates high-resolution solutions on-the-fly and downsamples them
to create super-resolution training pairs.
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.poisson2d_solver import generate_random_sample_2d
from utils.sr_utils import downsample_2d, antialias_downsample

# Import register from parent module properly
from . import register


@register('poisson2d-sr-online')
class Poisson2DSuperResDataset(Dataset):
    """
    On-the-fly super-resolution dataset for 2D Poisson equation

    Generates high-resolution (256x256) solutions and downsamples to low-resolution (92x92)
    """

    def __init__(
        self,
        num_samples=10000,
        hr_resolution=256,  # High-resolution
        lr_resolution=92,   # Low-resolution
        freq_range=(1, 10),
        sample_types=['single', 'pair', 'superposition'],
        downsample_method='bilinear',  # 'bilinear', 'area', 'antialias'
        use_antialias=False,
        seed=None,
        epoch_offset=0
    ):
        self.num_samples = num_samples
        self.hr_resolution = hr_resolution
        self.lr_resolution = lr_resolution
        self.freq_range = freq_range
        self.sample_types = sample_types
        self.downsample_method = downsample_method
        self.use_antialias = use_antialias
        self.base_seed = seed
        self.epoch = epoch_offset

    def set_epoch(self, epoch):
        """Set epoch for data variety"""
        self.epoch = epoch

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Compute seed for this sample
        if self.base_seed is not None:
            seed = self.base_seed + self.epoch * self.num_samples + idx
        else:
            seed = None

        # Generate high-resolution sample
        source_hr, solution_hr, metadata = generate_random_sample_2d(
            resolution=self.hr_resolution,
            freq_range=self.freq_range,
            sample_type=np.random.choice(self.sample_types) if seed is None else self.sample_types[idx % len(self.sample_types)],
            seed=seed
        )

        # Convert to tensors
        source_hr = torch.from_numpy(source_hr).float()
        solution_hr = torch.from_numpy(solution_hr).float()

        # Downsample to create low-resolution input
        if self.use_antialias:
            solution_lr = antialias_downsample(solution_hr, self.lr_resolution)
            source_lr = antialias_downsample(source_hr, self.lr_resolution)
        else:
            solution_lr = downsample_2d(solution_hr, self.lr_resolution, method=self.downsample_method)
            source_lr = downsample_2d(source_hr, self.lr_resolution, method=self.downsample_method)

        # Ensure tensor format
        if not torch.is_tensor(solution_lr):
            solution_lr = torch.from_numpy(solution_lr).float()
        if not torch.is_tensor(source_lr):
            source_lr = torch.from_numpy(source_lr).float()

        return {
            'lr_solution': solution_lr,      # Low-res input (92x92)
            'hr_solution': solution_hr,      # High-res target (256x256)
            'lr_source': source_lr,          # Low-res source term (92x92)
            'hr_source': source_hr           # High-res source term (256x256)
            # Note: metadata removed as it causes collation issues
        }


@register('poisson2d-sr-online-fixed')
class Poisson2DSuperResDatasetFixed(Poisson2DSuperResDataset):
    """
    Fixed super-resolution dataset for validation

    Uses fixed seed for consistent validation
    """

    def __init__(self, **kwargs):
        # Force a fixed seed for validation
        kwargs['seed'] = kwargs.get('seed', 123456)
        kwargs['epoch_offset'] = 0
        super().__init__(**kwargs)

    def set_epoch(self, epoch):
        """Override to keep data fixed"""
        pass  # Don't change epoch for validation


@register('poisson2d-sr-multiscale')
class Poisson2DSuperResMultiscaleDataset(Dataset):
    """
    Multi-scale super-resolution dataset

    Generates samples at multiple intermediate resolutions for progressive training
    """

    def __init__(
        self,
        num_samples=10000,
        hr_resolution=256,
        lr_resolution=92,
        intermediate_resolutions=[128, 192],  # Intermediate scales
        freq_range=(1, 10),
        sample_types=['single', 'pair', 'superposition'],
        downsample_method='bilinear',
        seed=None,
        epoch_offset=0
    ):
        self.num_samples = num_samples
        self.hr_resolution = hr_resolution
        self.lr_resolution = lr_resolution
        self.intermediate_resolutions = sorted(intermediate_resolutions)
        self.freq_range = freq_range
        self.sample_types = sample_types
        self.downsample_method = downsample_method
        self.base_seed = seed
        self.epoch = epoch_offset

    def set_epoch(self, epoch):
        """Set epoch for data variety"""
        self.epoch = epoch

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Compute seed for this sample
        if self.base_seed is not None:
            seed = self.base_seed + self.epoch * self.num_samples + idx
        else:
            seed = None

        # Generate high-resolution sample
        source_hr, solution_hr, metadata = generate_random_sample_2d(
            resolution=self.hr_resolution,
            freq_range=self.freq_range,
            sample_type=np.random.choice(self.sample_types) if seed is None else self.sample_types[idx % len(self.sample_types)],
            seed=seed
        )

        # Convert to tensors
        source_hr = torch.from_numpy(source_hr).float()
        solution_hr = torch.from_numpy(solution_hr).float()

        # Create multi-scale pyramid
        solutions = {'hr': solution_hr}
        sources = {'hr': source_hr}

        # Downsample to intermediate resolutions
        for res in self.intermediate_resolutions:
            solutions[f'res_{res}'] = downsample_2d(solution_hr, res, method=self.downsample_method)
            sources[f'res_{res}'] = downsample_2d(source_hr, res, method=self.downsample_method)

        # Downsample to low-resolution
        solutions['lr'] = downsample_2d(solution_hr, self.lr_resolution, method=self.downsample_method)
        sources['lr'] = downsample_2d(source_hr, self.lr_resolution, method=self.downsample_method)

        return {
            'solutions': solutions,  # Multi-scale solutions
            'sources': sources       # Multi-scale sources
            # Note: metadata removed as it causes collation issues
        }


@register('poisson2d-sr-curriculum')
class Poisson2DSuperResCurriculumDataset(Dataset):
    """
    Curriculum learning dataset for super-resolution

    Starts with easier (low-frequency) samples and gradually increases difficulty
    """

    def __init__(
        self,
        num_samples=10000,
        hr_resolution=256,
        lr_resolution=92,
        initial_freq_range=(1, 3),
        final_freq_range=(1, 10),
        curriculum_epochs=50,  # Number of epochs to reach final difficulty
        sample_types=['single', 'pair', 'superposition'],
        downsample_method='bilinear',
        seed=None
    ):
        self.num_samples = num_samples
        self.hr_resolution = hr_resolution
        self.lr_resolution = lr_resolution
        self.initial_freq_range = initial_freq_range
        self.final_freq_range = final_freq_range
        self.curriculum_epochs = curriculum_epochs
        self.sample_types = sample_types
        self.downsample_method = downsample_method
        self.base_seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        """Set epoch for curriculum progression"""
        self.epoch = epoch

    def get_current_freq_range(self):
        """Get frequency range based on current epoch"""
        if self.epoch >= self.curriculum_epochs:
            return self.final_freq_range

        # Linear interpolation
        progress = self.epoch / self.curriculum_epochs
        min_freq = self.initial_freq_range[0] + progress * (self.final_freq_range[0] - self.initial_freq_range[0])
        max_freq = self.initial_freq_range[1] + progress * (self.final_freq_range[1] - self.initial_freq_range[1])

        return (int(min_freq), int(max_freq))

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Compute seed for this sample
        if self.base_seed is not None:
            seed = self.base_seed + self.epoch * self.num_samples + idx
        else:
            seed = None

        # Get current frequency range based on curriculum
        freq_range = self.get_current_freq_range()

        # Generate high-resolution sample
        source_hr, solution_hr, metadata = generate_random_sample_2d(
            resolution=self.hr_resolution,
            freq_range=freq_range,
            sample_type=np.random.choice(self.sample_types) if seed is None else self.sample_types[idx % len(self.sample_types)],
            seed=seed
        )

        # Convert to tensors
        source_hr = torch.from_numpy(source_hr).float()
        solution_hr = torch.from_numpy(solution_hr).float()

        # Downsample to create low-resolution input
        solution_lr = downsample_2d(solution_hr, self.lr_resolution, method=self.downsample_method)
        source_lr = downsample_2d(source_hr, self.lr_resolution, method=self.downsample_method)

        # Note: Removed curriculum info from metadata to avoid collation issues

        return {
            'lr_solution': solution_lr,      # Low-res input (92x92)
            'hr_solution': solution_hr,      # High-res target (256x256)
            'lr_source': source_lr,          # Low-res source term (92x92)
            'hr_source': source_hr           # High-res source term (256x256)
            # Note: metadata removed as it causes collation issues
        }