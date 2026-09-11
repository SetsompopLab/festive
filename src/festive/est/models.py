import gc
from time import perf_counter
from typing import Literal, Optional, Union, Tuple

import numpy as np
import torch
import torch.nn as nn
from einops import einsum, rearrange
from loguru import logger
from tqdm import tqdm

from ..utils import batch_iterator
from .model_utils import (
    ComplexBatchNorm,
    ComplexReLU,
    CosineActivation,
    FourierLayer,
    build_feature_mapping,
 )
from .regularizers import FestiveRegularizer


class FestiveModel(nn.Module):
    """
    Parent class for generic kspace operator Multiple layer perceptron for field-estimation kernel learning.
    """

    def __init__(
        self,
        input_width: int,
        n_coil_in: int,
        n_coil_out: int,
        n_src: int,
        device: Optional[torch.device] = torch.device("cpu"),
    ):
        """
        Parameters
        ----------
        n_coil_in : int
            number of coils for the source.
        n_coil_out : int
            number of coil channels for target. May be 1 for using coil projection onto first PCA.
        n_src : int
            number of source points in the field-estimation kernel
        device: torch.device, optional
        """

        super().__init__()

        # store parameters
        self.n_coil_in = n_coil_in
        self.n_coil_out = n_coil_out
        self.n_src = n_src
        self.input_width = input_width
        self.device = device

        # to popualate
        self.layers = None

    def forward(self, x):
        """
        Forward pass of model

        Parameters
        ----------
        x : torch.Tensor
            feature input to the MLP. Shape (NtBa, Nfeat). Nfeat is 1 for time encoding, >1 for other features.

        Returns
        -------
        kernels : torch.Tensor
            FEST kernels with shape (NtBa, NcIn, Nsrc, NcOut). If going to body coil, NcOut=1.
        """
        raise NotImplementedError("Implement me!")

    def apply_model(self, x, src):
        """
        Applies the FEST model to source points at given timepoints

        Parameters
        ----------
        x : torch.Tensor
            feature input to the MLP. Shape (NtBa, Nfeat)

        src : torch.Tensor
            Source points. Shape (NtBa, NcIn, Nsrc).
            --> NtBa is the batch size of timepoints, which we batch the MLP forward pass over

        Returns
        -------
        kernels : torch.Tensor
            FEST kernels with shape (NtBa, NcIn, Nsrc, NcOut)

        targs : torch.Tensor
            Target points with shape (NtBa, NcOut)
        """

        # Query model for time kernels
        kernels = self(x)

        # apply kernels to source points
        targs = einsum(src, kernels, "NtBa NcIn Nsrc, NtBa NcIn Nsrc NcOut -> NtBa NcOut")

        return targs, kernels

    def forward_return_lowdim_decomp(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Save the low-dimensional decomposition of the kernels

        Parameters
        ----------
        x : torch.Tensor
            Feature input to the MLP. Shape (B, Nfeat)

        Returns
        -------
        temporal_features : torch.Tensor
            Temporal features. Shape (B, K)
        basis_kernels : torch.Tensor
            Basis kernels. Shape (K, NcIn, Nsrc, NcOut)
        """
        raise NotImplementedError("Implement me!")

    def initialize_kernels(self, init_kernels: torch.Tensor, freeze: Optional[bool] = False):
        """
        Method to initialize kernels of the model with a given set of input kernels

        Parameters
        ----------
        init_kernels : torch.Tensor
            Initial kernels to set the model to. Shape (NKernels, NcIn, Nsrc, NcOut)
        freeze : bool
            If True, freezes the kernels so they are not updated during training
        """

        raise NotImplementedError("Implement me!")

    def fit(
        self,
        src: torch.Tensor,
        targ: torch.Tensor,
        feats: torch.Tensor,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        epochs: int,
        batch_size: int,
        max_step_per_epoch: Optional[int] = None,
        num_steps: Optional[int] = None,
        regularizers: Optional[list[FestiveRegularizer]] = None,
        src_vecs: Optional[torch.Tensor] = None,
        times: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        log_interval: int = 100,
        **kwargs,
    ):
        """
        Params
        ------
        src : torch.Tensor
            Source points. Shape (Ntrain, NcIn, Nsrc)
        targ : torch.Tensor
            Target points. Shape (Ntrain, NcOut)
        feats : torch.Tensor
            Features per training point. Shape (Ntrain,) or (Ntrain,Nfeat) if using multiple input features
        criterion : nn.Module
            Loss function
        optimizer : torch.optim.Optimizer
            Initialized optimizer, including its learning rate and other options.
        epochs : int
            Number of epochs to train
        batch_size : int
            Number of training points to batch over
        max_step_per_epoch : int
            Maximum number of points to use per epoch (to allow for Stochastic batching). If None, uses all training points.
        num_steps : int, optional
            Exact optimizer-update count, overriding epochs, including a partial final epoch.
        log_interval : int
            Synchronize/log every this many updates, plus the first and final updates.
        regularizers : Optional[list[FestiveRegularizer]]
            List of regularizers to apply during training.
        src_vecs : Optional[torch.Tensor]
            Source vecs used in image-domain smoothing regularization methods.
            Shape (Ntrain, Nsrc, d). Can also be provided as (1, Nsrc, d) if same for all training points.
            Required if regularizers is not None
        times: Optional[torch.Tensor]
            Timepoints within trajectory at which kernel points are estimated, in shape (Ntrain,)
            For temporal regularizers. Expected in seconds.
            Required if regularizers is not None
        weights: Optional[torch.Tensor]
            Weights for each training point. Shape (Ntrain,). If None, all points are weighted equally.
        """

        if feats.ndim == 1:
            feats = feats.unsqueeze(-1)
        assert feats.ndim == 2, "Feats must be 2D"
        assert (
            feats.shape[1] == self.input_width
        ), f"Feats must have {self.input_width} features, got {feats.shape[1]}"

        # reshape source and target
        Ntrain, NcIn, Nsrc = src.shape
        NtrainTarget, NcOut = targ.shape

        assert (
            NcIn == self.n_coil_in
        ), f"Number of coils in source does not match model. Got {NcIn} source and {self.n_coil_in} model"
        assert (
            NcOut == self.n_coil_out
        ), f"Number of coils in target does not match model. Got {NcOut} target and {self.n_coil_out} model"
        assert (
            Nsrc == self.n_src
        ), f"Number of source points does not match model. Got {Nsrc} source and {self.n_src} model"
        assert (
            feats.shape[0] == Ntrain == NtrainTarget
        ), f"Number of training points supplied does not match target. Got {Ntrain} source and {NtrainTarget} target and {feats.shape[0]} feats"

        if weights is not None:
            weights = weights.to(self.device)
            assert weights.shape == (
                Ntrain,
            ), f"Weights must be shape (Ntrain,) or None. Got {weights.shape}"
            weights = weights.flatten()
        else:
            weights = torch.ones(Ntrain, device=self.device)

        if not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Training weights must be finite and nonnegative")
        if batch_size < 1 or log_interval < 1 or epochs < 0:
            raise ValueError("Batch/log sizes must be positive and epochs nonnegative")
        if num_steps is not None and num_steps < 0:
            raise ValueError("num_steps must be nonnegative")
        if times is not None:
            times = times.flatten()
            if len(times) != Ntrain:
                raise ValueError("Times must match the training examples")
        if src_vecs is not None and src_vecs.shape[0] not in (1, Ntrain):
            raise ValueError("Source vectors must be shared or match the training examples")

        # Keep data, regularizer coordinates and times aligned after masking.
        if (weights == 0).any():
            train_mask = weights > 0
            logger.info(
                f"Removing {(train_mask.numel() - train_mask.sum()) / train_mask.numel() * 100:0.1f}% of training points with zero weighting"
            )
            feats = feats[train_mask.to(feats.device)]
            src = src[train_mask.to(src.device)]
            targ = targ[train_mask.to(targ.device)]
            if times is not None:
                times = times[train_mask.to(times.device)]
            if src_vecs is not None and src_vecs.shape[0] != 1:
                src_vecs = src_vecs[train_mask.to(src_vecs.device)]
            weights = weights[train_mask.to(weights.device)]
            Ntrain = len(feats)
        if Ntrain == 0:
            raise ValueError("No valid training examples remain")
        uniform_weights = bool((weights == weights[0]).all())

        # to device here (after possible masking out of invalid data)
        feats = feats.to(self.device).float()
        src = src.to(self.device)
        targ = targ.to(self.device)
        self = self.to(self.device).train()

        epoch_examples = Ntrain if max_step_per_epoch is None else min(max_step_per_epoch, Ntrain)
        if epoch_examples < 1:
            raise ValueError("max_step_per_epoch must select at least one example")

        # check regularizers
        if regularizers:
            assert src_vecs is not None, "Regularizers require source vecs"
            assert times is not None, "Regularizers require times"
            src_vecs = src_vecs.to(self.device)
            assert (
                src_vecs.shape[1] == Nsrc
            ), f"Number of source points in source vecs does not match model. Got {src_vecs.shape[1]} source and {Nsrc} model"
            times = times.to(self.device)
            times = times.flatten()

        batches_per_epoch = (epoch_examples + batch_size - 1) // batch_size
        total_steps = epochs * batches_per_epoch if num_steps is None else num_steps
        total_epochs = (total_steps + batches_per_epoch - 1) // batches_per_epoch
        losses, history = [], []
        started = perf_counter()
        step = 0
        with tqdm(total=total_steps, desc=f"{self.__class__.__name__} Training") as progress:
            for epoch in range(total_epochs):
                indices = torch.randperm(Ntrain, device=self.device)[:epoch_examples]
                for start in range(0, epoch_examples, batch_size):
                    if step == total_steps:
                        break
                    selected = indices[start:start + batch_size]
                    optimizer.zero_grad(set_to_none=True)
                    predicted, kernels = self.apply_model(feats[selected], src[selected])
                    point_loss = criterion(predicted, targ[selected])
                    if point_loss.ndim == 0:
                        if not uniform_weights:
                            raise ValueError("Nonuniform weights require a criterion with reduction='none'")
                        data_loss = point_loss * weights[selected].mean()
                    else:
                        if point_loss.shape[0] != len(selected):
                            raise ValueError("Criterion output must align with training examples")
                        loss_weights = weights[selected].reshape(-1, *([1] * (point_loss.ndim - 1)))
                        data_loss = (point_loss * loss_weights).mean()
                    loss = data_loss
                    for regularizer in regularizers or ():
                        vectors = src_vecs if src_vecs.shape[0] == 1 else src_vecs[selected]
                        loss = loss + regularizer(epoch, kernels, vectors, times[selected])

                    loss.backward()
                    optimizer.step()
                    losses.append(loss.detach())
                    step += 1
                    if step == 1 or step % log_interval == 0 or step == total_steps:
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f"Nonfinite FESTiVE objective at step {step}")
                        history.append(dict(step=step, objective=float(loss), data_loss=float(data_loss)))
                        progress.update(step - progress.n)
                        progress.set_postfix(loss=f"{float(loss):.4e}")

        losses = torch.stack(losses).cpu().div(epoch_examples).tolist() if losses else []
        self.training_info = dict(
            steps=step, valid_examples=Ntrain, epoch_examples=epoch_examples,
            training_seconds=perf_counter() - started, history=history,
            loss_weight_min=float(weights.min()), loss_weight_max=float(weights.max()),
            loss_weight_mean=float(weights.mean()),
            loss_weight_effective_examples=float(weights.sum().square() / weights.square().sum()),
        )

        # put things back on CPU
        feats = feats.cpu()
        src = src.cpu()
        targ = targ.cpu()
        weights = weights.cpu()
        self = self.cpu()
        if torch.device(self.device).type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
        gc.collect()
        for param in self.parameters():
            param.detach_()
        self = self.eval()


        return losses


class FestiveTemporalMLP(FestiveModel):
    """
    First case of Festive MLP, which takes time as an input to the network.
    """

    def __init__(
        self,
        input_width: int,
        n_coil_in: int,
        n_coil_out: int,
        n_src: int,
        num_layers: int,
        latent_width: int,
        hidden_widths: Union[int, list[int]],
        time_encoding_width: Optional[int] = 1,
        device: Optional[torch.device] = torch.device("cpu"),
    ):
        """
        Parameters
        ----------
        n_coil_in : int
            number of coils for the source.
        n_coil_out : int
            number of coil channels for target. May be 1 for using coil projection onto first PCA.
        n_src : int
            number of source points in the field-estimation kernel
        num_layers : int
            number of layers in the MLP
        latent_width : int
            width of the final hidden layer
        hidden_widths : Union[int, list[int]]
            width of the hidden layers. If int, all hidden layers have the same width.
        time_encoding_width: Optional[int]
            Dimension of the time encoding layer, >=1. No time encoding if width=1. By default, no time encoding is used.
        """

        super().__init__(input_width, n_coil_in, n_coil_out, n_src, device)

        # validation of network widths
        assert input_width == 1, "Requested {input_width} but Only 1D input is supported for time."
        if isinstance(hidden_widths, int):
            hidden_widths = [hidden_widths] * (num_layers - 1)
        else:
            assert (
                len(hidden_widths) == num_layers
            ), "hidden_widths must be an int or a list of length num_layers"

        # store parameters
        self.num_layers = num_layers
        self.latent_width = latent_width
        self.hidden_widths = hidden_widths
        self.time_encoding_width = time_encoding_width

        # Construct MLP dimensions.
        # first layer --> just time input
        # inside: hidden widths
        # penultimate layer: latent width
        # last layer: gets flattened kernels for each coil split into real and imaginary parts
        dimensions = (
            [self.time_encoding_width]
            + self.hidden_widths
            + [latent_width, 2 * (n_coil_in * n_src * n_coil_out)]
        )

        # Use ReLU + identity at the end.
        activations = [nn.LeakyReLU()] * num_layers + [nn.Identity()]

        # construct MLP
        self.layers = nn.ModuleList()

        # time encoding.
        if time_encoding_width > 1:
            print("Setting up time encoding layer...")
            self.layers.append(CosineActivation(1, self.time_encoding_width))

        for k in range(0, len(dimensions) - 1):

            self.layers.append(nn.Linear(dimensions[k], dimensions[k + 1], dtype=torch.float32))

            # Batch norm on all relus
            if not isinstance(activations[k], nn.Linear):
                self.layers.append(nn.BatchNorm1d(dimensions[k + 1]))

            self.layers.append(activations[k])

    def forward(self, x):
        """
        Forward pass of model

        Parameters
        ----------
        x : torch.Tensor
            feature input to the MLP. Shape (NtBa, Nfeat). Nfeat is 1 for time encoding, >1 for other features.

        Returns
        -------
        kernels : torch.Tensor
            FEST kernels with shape (NtBa, NcIn, Nsrc, NcOut). If going to body coil, NcOut=1.
        """

        # forward pass
        for layer in self.layers:
            x = layer(x)

        # convert to complex
        half = x.shape[-1] // 2
        kern_flat = x[..., :half] + 1j * x[..., half:]

        # unflatten kernels
        kernels = rearrange(
            kern_flat,
            "... (NcIn Nsrc NcOut) -> ... NcIn Nsrc NcOut",
            NcIn=self.n_coil_in,
            Nsrc=self.n_src,
            NcOut=self.n_coil_out,
        )

        return kernels

    def initialize_kernels(self, init_kernels: torch.Tensor, freeze: Optional[bool] = False):

        ishp = init_kernels.shape

        assert (
            ishp[0] == self.latent_width
        ), f"Model has latent width {self.latent_width}, tried to initialize with {ishp[0]} kernels"
        assert (
            ishp[1] == self.n_coil_in
        ), f"Model has {self.n_coil_in} input coils, tried to initialize with {ishp[1]}"
        assert (
            ishp[2] == self.n_src
        ), f"Model has {self.n_src} source points, tried to initialize with {ishp[2]}"
        assert (
            ishp[3] == self.n_coil_out
        ), f"Model has {self.n_coil_out} output coils, tried to initialize with {ishp[3]}"

        kern_flat = rearrange(init_kernels, "N NcIn Nsrc NcOut -> N (NcIn Nsrc NcOut)")
        kern_real = torch.real(kern_flat)
        kern_imag = torch.imag(kern_flat)
        kernels = torch.cat([kern_real, kern_imag], -1)

        with torch.no_grad():
            self.layers[-2].weight = nn.Parameter(kernels.T, requires_grad=not freeze)


class ExtraFestiveMLP(FestiveModel):
    """
    General Multiple layer perceptron for field-estimation kernel learning.
    Can use multiple features besides time (e.g. gradient, slew, etc.)

    Go from input features (N, Features) to output kernel (N, coil, kernel_size, )
    """

    def __init__(
        self,
        input_width: int,
        n_coil_in: int,
        n_coil_out: int,
        n_src: int,
        num_layers: int,
        latent_width: int,
        hidden_widths: Union[int, list[int]],
        device: Optional[torch.device] = torch.device("cpu"),
    ):
        """
        Parameters
        ----------
        n_coil_in : int
            number of coils for the source.
        n_coil_out : int
            number of coil channels for target. May be 1 for using coil projection onto first PCA.
        n_src : int
            number of source points in the field-estimation kernel
        num_layers : int
            number of layers in the MLP
        latent_width : int
            width of the final hidden layer
        hidden_widths : Union[int, list[int]]
            width of the hidden layers. If int, all hidden layers have the same width.
        """

        logger.info(f"Initializing ExtraFestive MLP with {input_width} input features")

        super().__init__(input_width, n_coil_in, n_coil_out, n_src, device)

        activation = nn.ReLU()  # nn.LeakyReLU()

        # validation of hidden widths
        if isinstance(hidden_widths, int):
            hidden_widths = [hidden_widths] * (num_layers - 1)
        else:
            assert (
                len(hidden_widths) == num_layers
            ), "hidden_widths must be an int or a list of length num_layers"

        # store parameters
        self.n_coil_in = n_coil_in
        self.n_coil_out = n_coil_out
        self.n_src = n_src
        self.num_layers = num_layers
        self.latent_width = latent_width
        self.hidden_widths = hidden_widths
        self.input_width = input_width
        self.device = device

        # Construct MLP dimensions.
        # first layer --> just time input
        # inside: hidden widths
        # penultimate layer: latent width
        # last layer: gets flattened kernels for each coil split into real and imaginary parts
        dimensions = (
            [self.input_width]
            + self.hidden_widths
            + [latent_width, 2 * (n_coil_in * n_src * n_coil_out)]
        )

        # Use ReLU + identity at the end.
        activations = [activation] * num_layers + [nn.Identity()]

        # construct MLP
        self.layers = nn.ModuleList()

        for k in range(0, len(dimensions) - 1):

            self.layers.append(nn.Linear(dimensions[k], dimensions[k + 1], dtype=torch.float32))

            # Batch norm on all relus
            if not isinstance(activations[k], nn.Linear):
                self.layers.append(nn.BatchNorm1d(dimensions[k + 1]))

            self.layers.append(activations[k])

    def forward(self, x):
        """
        Forward pass of model

        Parameters
        ----------
        x : torch.Tensor
            feature input to the MLP. Shape (NtBa, Nfeat).

        Returns
        -------
        kernels : torch.Tensor
            FEST kernels with shape (NtBa, NcIn, Nsrc, NcOut).
        """

        # forward pass
        for layer in self.layers:
            x = layer(x)

        # convert to complex
        half = x.shape[-1] // 2
        kern_flat = x[..., :half] + 1j * x[..., half:]

        # unflatten kernels
        kernels = rearrange(
            kern_flat,
            "... (NcIn Nsrc NcOut) -> ... NcIn Nsrc NcOut",
            NcIn=self.n_coil_in,
            Nsrc=self.n_src,
            NcOut=self.n_coil_out,
        )

        return kernels

    def initialize_kernels(self, init_kernels: torch.Tensor, freeze: Optional[bool] = False):

        ishp = init_kernels.shape

        assert (
            ishp[0] == self.latent_width
        ), f"Model has latent width {self.latent_width}, tried to initialize with {ishp[0]} kernels"
        assert (
            ishp[1] == self.n_coil_in
        ), f"Model has {self.n_coil_in} input coils, tried to initialize with {ishp[1]}"
        assert (
            ishp[2] == self.n_src
        ), f"Model has {self.n_src} source points, tried to initialize with {ishp[2]}"
        assert (
            ishp[3] == self.n_coil_out
        ), f"Model has {self.n_coil_out} output coils, tried to initialize with {ishp[3]}"

        kern_flat = rearrange(init_kernels, "N NcIn Nsrc NcOut -> N (NcIn Nsrc NcOut)")
        kern_real = torch.real(kern_flat)
        kern_imag = torch.imag(kern_flat)
        kernels = torch.cat([kern_real, kern_imag], -1)

        with torch.no_grad():
            self.layers[-2].weight = nn.Parameter(kernels.T, requires_grad=not freeze)


class ComplexLatentFestiveMLP(FestiveModel):
    """
    General Multiple layer perceptron for field-estimation kernel learning.
    Can use multiple features besides time (e.g. gradient, slew, etc.)

    Go from input features (N, Features) to output kernel (N, coil, kernel_size, )

    The last (latent) layer of the network is complex.
    """

    def __init__(
        self,
        input_width: int,
        n_coil_in: int,
        n_coil_out: int,
        n_src: int,
        num_layers: int,
        latent_width: int,
        hidden_widths: Union[int, list[int]],
        activation: Optional[nn.Module] = nn.ReLU(),
        use_batch_norm: Optional[bool] = False,
        input_mapping: Literal["none", "basic", "positional", "gaussian"] = "gaussian",
        mapping_size: int = 64,
        mapping_sigma: float = 1.0,
        mapping_input_scale: Union[float, list[float], torch.Tensor] = 1.0,
        mapping_include_input: bool = True,
        mapping_seed: Optional[int] = None,
        
        device: Optional[torch.device] = torch.device("cpu"),
    ):
        """
        Parameters
        ----------
        n_coil_in : int
            number of coils for the source.
        n_coil_out : int
            number of coil channels for target. May be 1 for using coil projection onto first PCA.
        n_src : int
            number of source points in the field-estimation kernel
        num_layers : int
            number of layers in the MLP
        latent_width : int
            width of the final hidden layer
        hidden_widths : Union[int, list[int]]
            width of the hidden layers. If int, all hidden layers have the same width.
        """

        logger.info(
            "Initializing ComplexLatentFestiveMLP with "
            f"{input_width} input features (mapping={input_mapping})"
        )

        super().__init__(input_width, n_coil_in, n_coil_out, n_src, device)

        # validation of hidden widths
        if isinstance(hidden_widths, int):
            hidden_widths = [hidden_widths] * (num_layers - 1)
        else:
            assert (
                len(hidden_widths) == num_layers
            ), "hidden_widths must be an int or a list of length num_layers"

        # store parameters
        self.num_layers = num_layers
        self.latent_width = latent_width
        self.hidden_widths = hidden_widths
        self.input_width = input_width
        self.activation = activation
        self.use_batch_norm = use_batch_norm

        # Input feature mapping (Fourier features / positional encoding).
        self.input_mapping = build_feature_mapping(
            input_mapping,
            in_features=input_width,
            mapping_size=mapping_size,
            sigma=mapping_sigma,
            input_scale=mapping_input_scale,
            include_input=mapping_include_input,
            seed=mapping_seed,
        )
        self.mapped_input_width = self.input_mapping.out_features

        # Construct MLP dimensions.
        dimensions = (
            [self.mapped_input_width]
            + self.hidden_widths
            + [latent_width, (n_coil_in * n_src * n_coil_out)]
        )

        # construct MLP
        self.layers = nn.ModuleList()

        for k in range(0, len(dimensions) - 2):

            self.layers.append(nn.Linear(dimensions[k], dimensions[k + 1], dtype=torch.float32))

            if self.use_batch_norm:
                self.layers.append(nn.BatchNorm1d(dimensions[k + 1]))

            self.layers.append(activation)

        # last layer is complex
        self.last_layer = nn.Linear(dimensions[-2], dimensions[-1], dtype=torch.complex64)

    def forward(self, x):
        """
        Forward pass of model

        Parameters
        ----------
        x : torch.Tensor
            feature input to the MLP. Shape (NtBa, Nfeat).

        Returns
        -------
        kernels : torch.Tensor
            FEST kernels with shape (NtBa, NcIn, Nsrc, NcOut).
        """

        # input mapping
        x = self.input_mapping(x)

        # forward pass
        for layer in self.layers:
            x = layer(x)

        # complex layer
        kernels_flat = self.last_layer(x.to(torch.complex64))

        # unflatten kernels
        kernels = rearrange(
            kernels_flat,
            "... (NcIn Nsrc NcOut) -> ... NcIn Nsrc NcOut",
            NcIn=self.n_coil_in,
            Nsrc=self.n_src,
            NcOut=self.n_coil_out,
        )

        return kernels

    def forward_return_lowdim_decomp(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Save the low-dimensional decomposition of the kernels

        Parameters
        ----------
        x : torch.Tensor
            Feature input to the MLP. Shape (B, Nfeat)

        Returns
        -------
        temporal_features : torch.Tensor
            Temporal features. Shape (B, K)
        basis_kernels : torch.Tensor
            Basis kernels. Shape (K, NcIn, Nsrc, NcOut)
        """

        # input mapping
        x = self.input_mapping(x)

        # Get temporal features
        for layer in self.layers:
            x = layer(x) # (B, K)

        # add bias
        if self.last_layer.bias is not None:
            x = torch.cat([x, torch.ones_like(x[..., :1])], dim=-1)

        # temporal features
        x = x.to(torch.complex64)

        # basis kernels
        W = self.last_layer.weight.T.clone() # (K, B)
        if self.last_layer.bias is not None:
            B = self.last_layer.bias.clone() # (B)
            W = torch.cat([W, B[None, :]], dim=0) # (K+1, B)
        W = rearrange(W, "b (NcIn Nsrc NcOut) -> b NcIn Nsrc NcOut", NcIn=self.n_coil_in, Nsrc=self.n_src, NcOut=self.n_coil_out)

        return x, W

    def initialize_kernels(self, init_kernels: torch.Tensor, freeze: Optional[bool] = False):

        ishp = init_kernels.shape

        assert (
            ishp[0] == self.latent_width
        ), f"Model has latent width {self.latent_width}, tried to initialize with {ishp[0]} kernels"
        assert (
            ishp[1] == self.n_coil_in
        ), f"Model has {self.n_coil_in} input coils, tried to initialize with {ishp[1]}"
        assert (
            ishp[2] == self.n_src
        ), f"Model has {self.n_src} source points, tried to initialize with {ishp[2]}"
        assert (
            ishp[3] == self.n_coil_out
        ), f"Model has {self.n_coil_out} output coils, tried to initialize with {ishp[3]}"

        kern_flat = rearrange(init_kernels, "N NcIn Nsrc NcOut -> N (NcIn Nsrc NcOut)")

        with torch.no_grad():
            self.last_layer.weight = nn.Parameter(kern_flat.T, requires_grad=not freeze)


class ComplexFestiveMLP(FestiveModel):
    """
    General Multiple layer perceptron for field-estimation kernel learning.
    Can use multiple features besides time (e.g. gradient, slew, etc.)

    Go from input features (N, Features) to output kernel (N, coil, kernel_size, )

    ALL layers of the network are complex.
    """

    def __init__(
        self,
        input_width: int,
        n_coil_in: int,
        n_coil_out: int,
        n_src: int,
        num_layers: int,
        latent_width: int,
        hidden_widths: Union[int, list[int]],
        activation: Optional[nn.Module] = ComplexReLU(),
        use_batch_norm: Optional[bool] = False,
        device: Optional[torch.device] = torch.device("cpu"),
    ):
        """
        Parameters
        ----------
        n_coil_in : int
            number of coils for the source.
        n_coil_out : int
            number of coil channels for target. May be 1 for using coil projection onto first PCA.
        n_src : int
            number of source points in the field-estimation kernel
        num_layers : int
            number of layers in the MLP
        latent_width : int
            width of the final hidden layer
        hidden_widths : Union[int, list[int]]
            width of the hidden layers. If int, all hidden layers have the same width.
        """

        logger.info(f"Initializing ComplexFestiveMLP with {input_width} input features")

        super().__init__(input_width, n_coil_in, n_coil_out, n_src, device)

        # validation of hidden widths
        if isinstance(hidden_widths, int):
            hidden_widths = [hidden_widths] * (num_layers - 1)
        else:
            assert (
                len(hidden_widths) == num_layers
            ), "hidden_widths must be an int or a list of length num_layers"

        # store parameters
        self.num_layers = num_layers
        self.latent_width = latent_width
        self.hidden_widths = hidden_widths
        self.input_width = input_width
        self.activation = activation
        self.use_batch_norm = use_batch_norm

        # Construct MLP dimensions.
        dimensions = (
            [self.input_width]
            + self.hidden_widths
            + [latent_width, (n_coil_in * n_src * n_coil_out)]
        )

        # construct MLP
        self.layers = nn.ModuleList()

        for k in range(0, len(dimensions) - 2):

            self.layers.append(nn.Linear(dimensions[k], dimensions[k + 1], dtype=torch.complex64))

            if self.use_batch_norm:
                self.layers.append(ComplexBatchNorm(dimensions[k + 1]))

            self.layers.append(activation)

        # last layer is complex
        self.layers.append(nn.Linear(dimensions[-2], dimensions[-1], dtype=torch.complex64))

    def forward(self, x):
        """
        Forward pass of model

        Parameters
        ----------
        x : torch.Tensor
            feature input to the MLP. Shape (NtBa, Nfeat).

        Returns
        -------
        kernels : torch.Tensor
            FEST kernels with shape (NtBa, NcIn, Nsrc, NcOut).
        """

        if x.dtype != torch.complex64:
            x = x.to(torch.complex64)

        # forward pass
        for layer in self.layers:
            x = layer(x)

        # unflatten kernels
        kernels = rearrange(
            x,
            "... (NcIn Nsrc NcOut) -> ... NcIn Nsrc NcOut",
            NcIn=self.n_coil_in,
            Nsrc=self.n_src,
            NcOut=self.n_coil_out,
        )

        return kernels

    def forward_return_lowdim_decomp(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Save the low-dimensional decomposition of the kernels

        Parameters
        ----------
        x : torch.Tensor
            Feature input to the MLP. Shape (B, Nfeat)

        Returns
        -------
        temporal_features : torch.Tensor
            Temporal features. Shape (B, K)
        basis_kernels : torch.Tensor
            Basis kernels. Shape (K, NcIn, Nsrc, NcOut)
        """

        last_layer = self.layers[-1]

        if x.dtype != torch.complex64:
            x = x.to(torch.complex64)

        # Get temporal features
        for layer in self.layers[:-1]:
            x = layer(x) # (B, K)

        # add bias
        if last_layer.bias is not None:
            x = torch.cat([x, torch.ones_like(x[..., :1])], dim=-1)

        # basis kernels
        W = last_layer.weight.T.clone() # (K, B)
        if last_layer.bias is not None:
            B = last_layer.bias.clone() # (B)
            W = torch.cat([W, B[None, :]], dim=0) # (K+1, B)
        W = rearrange(W, "b (NcIn Nsrc NcOut) -> b NcIn Nsrc NcOut", NcIn=self.n_coil_in, Nsrc=self.n_src, NcOut=self.n_coil_out)

        return x, W

    def initialize_kernels(self, init_kernels: torch.Tensor, freeze: Optional[bool] = False):

        ishp = init_kernels.shape

        assert (
            ishp[0] == self.latent_width
        ), f"Model has latent width {self.latent_width}, tried to initialize with {ishp[0]} kernels"
        assert (
            ishp[1] == self.n_coil_in
        ), f"Model has {self.n_coil_in} input coils, tried to initialize with {ishp[1]}"
        assert (
            ishp[2] == self.n_src
        ), f"Model has {self.n_src} source points, tried to initialize with {ishp[2]}"
        assert (
            ishp[3] == self.n_coil_out
        ), f"Model has {self.n_coil_out} output coils, tried to initialize with {ishp[3]}"

        kern_flat = rearrange(init_kernels, "N NcIn Nsrc NcOut -> N (NcIn Nsrc NcOut)")

        with torch.no_grad():
            self.layers[-1].weight = nn.Parameter(kern_flat.T, requires_grad=not freeze)


class FestiveBACON(FestiveModel):
    """
    From David Lindell at CVPR 2022
    """

    def __init__(
        self,
        input_width: int,
        n_coil_in: int,
        n_coil_out: int,
        n_src: int,
        num_layers: int,
        latent_width: int,
        hidden_widths: Union[int, list[int]],
        bias: bool = True,
        output_act: nn.Module = None,  # TODO: try ReLU, Sin,
        # TODO: figure out how to set bandlimit and quantization intervals based on features normalized [-0.5, 0.5]
        frequency: Union[int, float, tuple] = 128,
        quantization_interval: float = 2 * np.pi,  # assumes data range [-.5,.5]
        device: Optional[torch.device] = torch.device("cpu"),
    ):

        super().__init__(input_width, n_coil_in, n_coil_out, n_src, device)

        logger.error(
            "Warning: BACON model not fully validated. Need to come back to this at a later date."
        )

        # validation of model dims
        if isinstance(hidden_widths, int):
            hidden_widths = [hidden_widths] * (num_layers - 1)
        else:
            hidden_widths = list(hidden_widths)
            assert (
                len(hidden_widths) == num_layers - 1
            ), "hidden_widths must be an int or a list of length num_layers"
        if type(frequency) in [int, float]:
            frequency = [frequency] * input_width
        else:
            frequency = list(frequency)
            assert (
                len(frequency) == input_width
            ), "Frequency bandlimit must be the same length as input width"

        # store sizes
        self.input_width = input_width
        self.output_width = n_coil_in * n_src * n_coil_out
        self.num_layers = num_layers
        self.hidden_widths = hidden_widths
        self.latent_width = latent_width
        self.hidden_dims = self.hidden_widths + [latent_width]
        self.dims = [self.input_width] + self.hidden_dims + [self.output_width]

        # MFN Params
        self.frequency = frequency
        self.quantization_interval = quantization_interval
        self.output_act = output_act

        """
        MFN Setup
        """
        # Linear layers for MFN
        self.linear = nn.ModuleList(
            [nn.Linear(self.dims[i + 1], self.dims[i + 2], bias) for i in range(self.num_layers)]
        )

        # Initialization method from paper
        self.linear.apply(self.__mfn_weights_init)

        # last layer is complex to take MFN output to kernel dimensions
        self.last_layer = nn.Linear(latent_width, self.output_width, dtype=torch.complex64)

        # TODO: replace last layer initialization with guess of GRAPPA kernels
        self.last_layer.apply(self.__mfn_weights_init)

        # Input scales for Fourier layers.
        input_scales = np.pi * np.array(frequency) / (num_layers + 1)
        if quantization_interval is not None:
            input_scales = np.round(input_scales / quantization_interval) * quantization_interval

        # Fourier layers are band-limiting filters on input
        self.filters = nn.ModuleList(
            [
                FourierLayer(input_width, d, input_scales, quantization_interval)
                for d in self.hidden_dims
            ]
        )

    def forward(self, x):
        """
        Get kernels from MFN
        """

        y = self.filters[0](x)

        for i in range(1, len(self.filters)):
            y = self.filters[i](x) * self.linear[i - 1](y)

        # complex layer
        kernels_flat = self.last_layer(y.to(torch.complex64))

        if self.output_act is not None:
            kernels_flat = self.output_act(kernels_flat)

        # unflatten kernels
        kernels = rearrange(
            kernels_flat,
            "... (NcIn Nsrc NcOut) -> ... NcIn Nsrc NcOut",
            NcIn=self.n_coil_in,
            Nsrc=self.n_src,
            NcOut=self.n_coil_out,
        )

        return kernels

    def __mfn_weights_init(self, m: nn.Module):
        # Uniform weight initialization method for all multiplicative layers
        with torch.no_grad():
            if hasattr(m, "weight"):
                num_input = m.weight.size(-1)
                m.weight.uniform_(-np.sqrt(6 / num_input), np.sqrt(6 / num_input))

    def initialize_kernels(self, init_kernels: torch.Tensor, freeze: Optional[bool] = False):

        ishp = init_kernels.shape

        assert (
            ishp[0] == self.latent_width
        ), f"Model has latent width {self.latent_width}, tried to initialize with {ishp[0]} kernels"
        assert (
            ishp[1] == self.n_coil_in
        ), f"Model has {self.n_coil_in} input coils, tried to initialize with {ishp[1]}"
        assert (
            ishp[2] == self.n_src
        ), f"Model has {self.n_src} source points, tried to initialize with {ishp[2]}"
        assert (
            ishp[3] == self.n_coil_out
        ), f"Model has {self.n_coil_out} output coils, tried to initialize with {ishp[3]}"

        kern_flat = rearrange(init_kernels, "N NcIn Nsrc NcOut -> N (NcIn Nsrc NcOut)")

        with torch.no_grad():
            self.last_layer.weight = nn.Parameter(kern_flat.T, requires_grad=not freeze)
