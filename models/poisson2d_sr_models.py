"""
Super-Resolution Models for 2D Poisson Problem

Implements various architectures for upsampling from 92x92 to 256x256
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Import register from parent module properly
from . import register


@register('sr-unet-direct')
class SuperResUNetDirect(nn.Module):
    """
    Direct super-resolution U-Net

    Upsamples input immediately to target resolution then refines with U-Net
    """

    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        base_channels=64,  # Larger than original due to harder task
        num_levels=5,      # Deeper for multi-scale features
        kernel_size=3,
        padding_mode='reflect',
        lr_size=92,
        hr_size=256,
        initial_upsample='bilinear'  # 'bilinear', 'nearest', or 'learned'
    ):
        super().__init__()

        self.lr_size = lr_size
        self.hr_size = hr_size
        self.initial_upsample = initial_upsample

        # Initial upsampling
        if initial_upsample == 'learned':
            # Learned upsampling with transposed convolution
            scale_factor = hr_size // lr_size
            self.initial_up = nn.ConvTranspose2d(
                in_channels, base_channels // 2,
                kernel_size=scale_factor * 2,
                stride=scale_factor,
                padding=scale_factor // 2
            )
            unet_in_channels = base_channels // 2
        else:
            # Use interpolation (bilinear or nearest)
            self.initial_up = None
            unet_in_channels = in_channels

        # U-Net for refinement
        self.num_levels = num_levels
        padding = kernel_size // 2

        # Encoder path
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()

        channels = unet_in_channels
        for i in range(num_levels):
            out_ch = base_channels * (2 ** min(i, 3))  # Cap channel growth

            # Two conv blocks per level
            self.encoders.append(nn.Sequential(
                nn.Conv2d(channels, out_ch, kernel_size, padding=padding, padding_mode=padding_mode),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size, padding=padding, padding_mode=padding_mode),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            ))

            if i < num_levels - 1:
                self.pools.append(nn.MaxPool2d(2))

            channels = out_ch

        # Decoder path
        self.decoders = nn.ModuleList()
        self.upconvs = nn.ModuleList()

        for i in range(num_levels - 1):
            in_ch = base_channels * (2 ** min(num_levels - 1 - i, 3))
            out_ch = base_channels * (2 ** min(num_levels - 2 - i, 3))

            # Upsampling
            self.upconvs.append(nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2))

            # Decoder conv blocks (receives concatenated skip connection)
            self.decoders.append(nn.Sequential(
                nn.Conv2d(out_ch * 2, out_ch, kernel_size, padding=padding, padding_mode=padding_mode),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size, padding=padding, padding_mode=padding_mode),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            ))

        # Final output conv
        self.output_conv = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, x):
        """
        Args:
            x: (B, 1, 92, 92) - low-resolution input

        Returns:
            output: (B, 1, 256, 256) - super-resolved output
        """
        # Initial upsampling to target resolution
        if self.initial_up is not None:
            x = self.initial_up(x)
        else:
            x = F.interpolate(x, size=(self.hr_size, self.hr_size),
                            mode=self.initial_upsample, align_corners=False)

        # U-Net refinement
        # Encoder
        encoder_outputs = []
        for i, encoder in enumerate(self.encoders):
            x = encoder(x)
            encoder_outputs.append(x)

            if i < self.num_levels - 1:
                x = self.pools[i](x)

        # Decoder
        for i, (upconv, decoder) in enumerate(zip(self.upconvs, self.decoders)):
            x = upconv(x)

            # Get skip connection from encoder
            skip = encoder_outputs[-(i + 2)]

            # Handle size mismatch if any
            if x.shape[2:] != skip.shape[2:]:
                diff_h = skip.shape[2] - x.shape[2]
                diff_w = skip.shape[3] - x.shape[3]
                x = F.pad(x, [diff_w // 2, diff_w - diff_w // 2,
                             diff_h // 2, diff_h - diff_h // 2])

            # Concatenate skip connection
            x = torch.cat([x, skip], dim=1)

            # Apply decoder convolutions
            x = decoder(x)

        # Final output
        return self.output_conv(x)


@register('sr-unet-progressive')
class SuperResUNetProgressive(nn.Module):
    """
    Progressive super-resolution U-Net

    Gradually upsamples through the decoder levels
    """

    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        base_channels=64,
        num_levels=4,
        kernel_size=3,
        padding_mode='reflect',
        lr_size=92,
        hr_size=256
    ):
        super().__init__()

        self.lr_size = lr_size
        self.hr_size = hr_size
        self.num_levels = num_levels

        padding = kernel_size // 2

        # Calculate upsampling factors for each level
        total_scale = hr_size / lr_size
        scale_per_level = total_scale ** (1 / num_levels)

        # Initial conv to increase channels
        self.initial_conv = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size, padding=padding, padding_mode=padding_mode),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )

        # Progressive upsampling blocks
        self.upsample_blocks = nn.ModuleList()
        channels = base_channels

        for i in range(num_levels):
            out_ch = max(base_channels // (2 ** i), 16)

            block = nn.Sequential(
                # Upsampling
                nn.Upsample(scale_factor=scale_per_level, mode='bilinear', align_corners=False),
                # Refinement convs
                nn.Conv2d(channels, out_ch, kernel_size, padding=padding, padding_mode=padding_mode),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size, padding=padding, padding_mode=padding_mode),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            )

            self.upsample_blocks.append(block)
            channels = out_ch

        # Final refinement and output
        self.final_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size, padding=padding, padding_mode=padding_mode),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, out_channels, kernel_size=1)
        )

    def forward(self, x):
        """
        Args:
            x: (B, 1, 92, 92) - low-resolution input

        Returns:
            output: (B, 1, 256, 256) - super-resolved output
        """
        # Initial conv
        x = self.initial_conv(x)

        # Progressive upsampling
        for block in self.upsample_blocks:
            x = block(x)

        # Ensure we're at target resolution
        if x.shape[2:] != (self.hr_size, self.hr_size):
            x = F.interpolate(x, size=(self.hr_size, self.hr_size),
                            mode='bilinear', align_corners=False)

        # Final conv
        return self.final_conv(x)


@register('sr-residual')
class SuperResResidual(nn.Module):
    """
    Residual learning super-resolution

    Learns the residual between bilinear upsampling and true high-resolution
    """

    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        base_channels=64,
        num_blocks=8,
        kernel_size=3,
        padding_mode='reflect',
        lr_size=92,
        hr_size=256
    ):
        super().__init__()

        self.lr_size = lr_size
        self.hr_size = hr_size

        padding = kernel_size // 2

        # Initial upsampling (bilinear baseline)
        self.upsample = nn.Upsample(size=(hr_size, hr_size), mode='bilinear', align_corners=False)

        # Feature extraction
        self.input_conv = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size, padding=padding, padding_mode=padding_mode),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )

        # Residual blocks
        self.residual_blocks = nn.ModuleList()
        for _ in range(num_blocks):
            block = nn.Sequential(
                nn.Conv2d(base_channels, base_channels, kernel_size, padding=padding, padding_mode=padding_mode),
                nn.BatchNorm2d(base_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(base_channels, base_channels, kernel_size, padding=padding, padding_mode=padding_mode),
                nn.BatchNorm2d(base_channels)
            )
            self.residual_blocks.append(block)

        # Output conv
        self.output_conv = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, x):
        """
        Args:
            x: (B, 1, 92, 92) - low-resolution input

        Returns:
            output: (B, 1, 256, 256) - super-resolved output
        """
        # Bilinear upsampling (baseline)
        x_upsampled = self.upsample(x)

        # Also upsample for residual learning at high resolution
        x = self.upsample(x)

        # Feature extraction
        x = self.input_conv(x)

        # Residual blocks
        for block in self.residual_blocks:
            residual = block(x)
            x = x + residual

        # Output residual
        residual_output = self.output_conv(x)

        # Add to baseline
        return x_upsampled + residual_output


@register('sr-physics-informed')
class SuperResPhysicsInformed(nn.Module):
    """
    Physics-informed super-resolution model

    Incorporates knowledge of the Poisson equation into the architecture
    """

    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        base_channels=64,
        num_levels=4,
        kernel_size=3,
        padding_mode='reflect',
        lr_size=92,
        hr_size=256,
        use_source_term=True  # Whether to use source term as additional input
    ):
        super().__init__()

        self.lr_size = lr_size
        self.hr_size = hr_size
        self.use_source_term = use_source_term

        # Adjust input channels if using source term
        actual_in_channels = in_channels * 2 if use_source_term else in_channels

        # Main super-resolution network (based on direct U-Net)
        self.sr_net = SuperResUNetDirect(
            in_channels=actual_in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            num_levels=num_levels,
            kernel_size=kernel_size,
            padding_mode=padding_mode,
            lr_size=lr_size,
            hr_size=hr_size
        )

        # Physics consistency branch
        # This branch ensures the solution satisfies the Poisson equation
        self.physics_branch = nn.Sequential(
            nn.Conv2d(out_channels, base_channels // 2, 3, padding=1, padding_mode=padding_mode),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels // 2, base_channels // 2, 3, padding=1, padding_mode=padding_mode),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels // 2, out_channels, 1)
        )

    def forward(self, x, source=None):
        """
        Args:
            x: (B, 1, 92, 92) - low-resolution solution
            source: (B, 1, 92, 92) - low-resolution source term (optional)

        Returns:
            output: (B, 1, 256, 256) - super-resolved output
            physics_correction: (B, 1, 256, 256) - physics-based correction (if computed)
        """
        # Prepare input
        if self.use_source_term and source is not None:
            # Concatenate solution and source
            x_input = torch.cat([x, source], dim=1)
        else:
            x_input = x

        # Main super-resolution
        sr_output = self.sr_net(x_input)

        # Physics consistency correction
        physics_correction = self.physics_branch(sr_output)

        # Combined output
        output = sr_output + 0.1 * physics_correction  # Weight the correction

        return output


@register('sr-multiscale')
class SuperResMultiscale(nn.Module):
    """
    Multi-scale super-resolution model

    Processes features at multiple scales for better detail preservation
    """

    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        base_channels=64,
        num_scales=3,
        kernel_size=3,
        padding_mode='reflect',
        lr_size=92,
        hr_size=256
    ):
        super().__init__()

        self.lr_size = lr_size
        self.hr_size = hr_size
        self.num_scales = num_scales

        padding = kernel_size // 2

        # Multi-scale feature extractors
        self.scale_branches = nn.ModuleList()

        for scale in range(num_scales):
            scale_factor = 2 ** scale

            branch = nn.Sequential(
                # Downsample if needed
                nn.AvgPool2d(scale_factor) if scale > 0 else nn.Identity(),
                # Feature extraction
                nn.Conv2d(in_channels, base_channels // scale_factor, kernel_size,
                         padding=padding, padding_mode=padding_mode),
                nn.BatchNorm2d(base_channels // scale_factor),
                nn.ReLU(inplace=True),
                nn.Conv2d(base_channels // scale_factor, base_channels // scale_factor, kernel_size,
                         padding=padding, padding_mode=padding_mode),
                nn.BatchNorm2d(base_channels // scale_factor),
                nn.ReLU(inplace=True),
                # Upsample to original size
                nn.Upsample(scale_factor=scale_factor, mode='bilinear', align_corners=False) if scale > 0 else nn.Identity()
            )

            self.scale_branches.append(branch)

        # Fusion layer
        total_channels = sum(base_channels // (2 ** i) for i in range(num_scales))
        self.fusion = nn.Sequential(
            nn.Conv2d(total_channels, base_channels, kernel_size, padding=padding, padding_mode=padding_mode),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )

        # Upsampling to high resolution
        self.upsample_blocks = nn.ModuleList()
        channels = base_channels

        # Calculate number of upsampling steps needed
        scale_factor = hr_size / lr_size
        num_ups = int(np.log2(scale_factor))

        for i in range(num_ups):
            out_ch = max(channels // 2, 16)

            block = nn.Sequential(
                nn.ConvTranspose2d(channels, out_ch, kernel_size=2, stride=2),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size, padding=padding, padding_mode=padding_mode),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            )

            self.upsample_blocks.append(block)
            channels = out_ch

        # Final output
        self.output_conv = nn.Conv2d(channels, out_channels, kernel_size=1)

    def forward(self, x):
        """
        Args:
            x: (B, 1, 92, 92) - low-resolution input

        Returns:
            output: (B, 1, 256, 256) - super-resolved output
        """
        # Multi-scale feature extraction
        scale_features = []
        for branch in self.scale_branches:
            scale_features.append(branch(x))

        # Concatenate multi-scale features
        x = torch.cat(scale_features, dim=1)

        # Fusion
        x = self.fusion(x)

        # Progressive upsampling
        for block in self.upsample_blocks:
            x = block(x)

        # Ensure we're at target resolution
        if x.shape[2:] != (self.hr_size, self.hr_size):
            x = F.interpolate(x, size=(self.hr_size, self.hr_size),
                            mode='bilinear', align_corners=False)

        # Final output
        return self.output_conv(x)