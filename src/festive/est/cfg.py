from dataclasses import dataclass, field
from typing import Union, Optional, Literal

import torch

from .models import ComplexLatentFestiveMLP, FestiveModel


@dataclass
class FestiveModelConfig:
    target: FestiveModel = ComplexLatentFestiveMLP
    params: dict = field(
        default_factory=lambda: dict(num_layers=3, latent_width=32, hidden_widths=128)
    )

    # Basic hyperparameters
    lr: float = 0.001
    epochs: int = 100
    num_steps: Optional[int] = None # overrides epochs by doing total steps instead
    batch_size: int = 2**12
    max_step_per_epoch: int = None  # Default is all training points
    log_interval: int = 100
    kernel_initialization: Literal["none", "clustered"] = "none"

    # Loss Function
    criterion: type = torch.nn.L1Loss
    criterion_params: dict = field(default_factory=lambda: dict(reduction="none"))

    # Optimizer
    optimizer: type = torch.optim.Adam
    optimizer_params: dict = field(default_factory=lambda: dict(betas=[0.9, 0.999]))

    # Regularizer Params
    regularizers: dict = field(
        default_factory=lambda: {
            "TikonovRegularizer": dict(lamda=1e-7, epoch_start=None),
            # "LaplacianRegularizer": dict(
            #     lamda = 0,
            #     epoch_start = None,
            # ),
            # "SphericalHarmonicRegularizer": dict(
            #     lamda_projection = 0,
            #     lambda_coefficients = 0,
            #     subsample_factor = 10,
            #     loss_type = "SSIM",
            #     epoch_start = None,
            # ),
        }
    )

    # Model weights initialization
    init_kernel_weights: Union[dict, None] = None  # 'sh' or None for now
