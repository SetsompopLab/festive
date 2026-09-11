from typing import Literal, Optional, Union

import torch
import torch.nn.functional as F
from torch import nn


class FeatureMapping(nn.Module):
    """
    Base class for input feature mappings.

    All mappings transform an input tensor of shape (..., in_features) into a tensor of shape
    (..., out_features).
    """

    out_features: int


class IdentityMapping(FeatureMapping):
    def __init__(self, in_features: int):
        super().__init__()
        self.out_features = int(in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class BasicFourierFeatures(FeatureMapping):
    """
    Basic mapping from the paper:
      γ(v) = [cos(2π v), sin(2π v)]^T   (applied elementwise)
    """

    def __init__(self, in_features: int, include_input: bool = False):
        super().__init__()
        self.in_features = int(in_features)
        self.include_input = bool(include_input)
        self.out_features = (self.in_features if self.include_input else 0) + 2 * self.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ang = 2.0 * torch.pi * x
        y = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)
        return torch.cat([x, y], dim=-1) if self.include_input else y


class PositionalEncodingFourierFeatures(FeatureMapping):
    """
    Positional encoding style mapping from the paper (log-linearly spaced frequencies):
      γ(v) = [..., cos(2π σ^j / m_v * v), sin(2π σ^j / m_v * v), ...]^T
      for j = 0, ..., m-1   (applied elementwise per input dimension)

    Notes:
    - `sigma` here is the exponential base σ.
    - `input_scale` corresponds to m_v (can be scalar or per-dimension).
    """

    def __init__(
        self,
        in_features: int,
        num_frequencies: int,
        sigma: float = 2.0,
        input_scale: Union[float, list[float], torch.Tensor] = 1.0,
        include_input: bool = False,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.num_frequencies = int(num_frequencies)
        if self.num_frequencies <= 0:
            raise ValueError(f"num_frequencies must be > 0, got {self.num_frequencies}")
        self.include_input = bool(include_input)

        freqs = (float(sigma) ** torch.arange(self.num_frequencies, dtype=torch.float32)).contiguous()
        self.register_buffer("freqs", freqs, persistent=False)

        if isinstance(input_scale, torch.Tensor):
            scale = input_scale.detach().to(dtype=torch.float32)
        else:
            scale = torch.as_tensor(input_scale, dtype=torch.float32)
        if scale.numel() == 1:
            scale = scale.repeat(self.in_features)
        if scale.numel() != self.in_features:
            raise ValueError(
                f"input_scale must be scalar or have length in_features={self.in_features}; got {tuple(scale.shape)}"
            )
        self.register_buffer("input_scale", scale.reshape(1, self.in_features), persistent=False)

        mapped = 2 * self.in_features * self.num_frequencies
        self.out_features = (self.in_features if self.include_input else 0) + mapped

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., D)
        x_scaled = x / self.input_scale  # (..., D)
        ang = 2.0 * torch.pi * x_scaled[..., :, None] * self.freqs  # (..., D, M)
        c = torch.cos(ang).reshape(*x.shape[:-1], -1)
        s = torch.sin(ang).reshape(*x.shape[:-1], -1)
        y = torch.cat([c, s], dim=-1)
        return torch.cat([x, y], dim=-1) if self.include_input else y


class GaussianFourierFeatures(FeatureMapping):
    """
    Gaussian random Fourier feature mapping from the paper:
      γ(v) = [cos(2π B v), sin(2π B v)]^T
      where B ∈ R^{m×d}, B_ij ~ N(0, σ^2)
    """

    def __init__(
        self,
        in_features: int,
        num_features: int,
        sigma: float = 1.0,
        include_input: bool = False,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.num_features = int(num_features)
        if self.num_features <= 0:
            raise ValueError(f"num_features must be > 0, got {self.num_features}")
        self.include_input = bool(include_input)

        gen = None
        if seed is not None:
            gen = torch.Generator()
            gen.manual_seed(int(seed))
        B = torch.randn(self.num_features, self.in_features, dtype=torch.float32, generator=gen) * float(sigma)
        self.register_buffer("B", B, persistent=False)

        mapped = 2 * self.num_features
        self.out_features = (self.in_features if self.include_input else 0) + mapped

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = x @ self.B.T  # (..., M)
        ang = 2.0 * torch.pi * proj
        y = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)
        return torch.cat([x, y], dim=-1) if self.include_input else y


def build_feature_mapping(
    mapping: Literal["none", "basic", "positional", "gaussian"],
    in_features: int,
    *,
    mapping_size: int = 64,
    sigma: float = 1.0,
    input_scale: Union[float, list[float], torch.Tensor] = 1.0,
    include_input: bool = False,
    seed: Optional[int] = None,
) -> FeatureMapping:
    """
    Helper/factory to create an input feature mapping module.

    Parameters
    ----------
    mapping:
        - "none": Identity mapping
        - "basic": elementwise cos/sin at frequency 1
        - "positional": log-linearly spaced elementwise frequencies (mapping_size = #freqs)
        - "gaussian": Gaussian random Fourier features (mapping_size = #random features)
    sigma:
        - positional: exponential base σ
        - gaussian: stddev of random matrix B entries
    input_scale:
        Only used for positional mapping (corresponds to m_v in the paper).
    """

    m = str(mapping).lower()
    if m in {"none", "identity"}:
        return IdentityMapping(in_features)
    if m in {"basic"}:
        return BasicFourierFeatures(in_features, include_input=include_input)
    if m in {"positional", "posenc", "positional_encoding"}:
        return PositionalEncodingFourierFeatures(
            in_features,
            num_frequencies=mapping_size,
            sigma=sigma,
            input_scale=input_scale,
            include_input=include_input,
        )
    if m in {"gaussian", "rff", "gaussian_rff"}:
        return GaussianFourierFeatures(
            in_features,
            num_features=mapping_size,
            sigma=sigma,
            include_input=include_input,
            seed=seed,
        )
    raise ValueError(f"Unknown mapping '{mapping}'. Expected one of: none, basic, positional, gaussian.")


class ComplexReLU(nn.Module):
    """
    Complex ReLU Activation Module
    """

    def __init__(self):
        super(ComplexReLU, self).__init__()

    def forward(self, x):
        real = nn.functional.relu(x.real)
        imag = nn.functional.relu(x.imag)
        return torch.complex(real, imag)


class ComplexBatchNorm(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super(ComplexBatchNorm, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum

        # Initialize scale and shift parameters for real and imaginary parts
        self.real_weight = nn.Parameter(torch.ones(num_features))
        self.real_bias = nn.Parameter(torch.zeros(num_features))
        self.imag_weight = nn.Parameter(torch.ones(num_features))
        self.imag_bias = nn.Parameter(torch.zeros(num_features))

        # Initialize running mean and variance for real and imaginary parts
        self.register_buffer("running_mean_real", torch.zeros(num_features))
        self.register_buffer("running_mean_imag", torch.zeros(num_features))
        self.register_buffer("running_var_real", torch.ones(num_features))
        self.register_buffer("running_var_imag", torch.ones(num_features))

    def forward(self, x):
        # Separate real and imaginary parts
        real = x.real
        imag = x.imag

        if self.training:
            # Compute mean and variance for the current batch
            mean_real = real.mean([0, 2])
            mean_imag = imag.mean([0, 2])
            var_real = real.var([0, 2], unbiased=False)
            var_imag = imag.var([0, 2], unbiased=False)

            # Update running mean and variance
            self.running_mean_real = (
                1 - self.momentum
            ) * self.running_mean_real + self.momentum * mean_real
            self.running_mean_imag = (
                1 - self.momentum
            ) * self.running_mean_imag + self.momentum * mean_imag
            self.running_var_real = (
                1 - self.momentum
            ) * self.running_var_real + self.momentum * var_real
            self.running_var_imag = (
                1 - self.momentum
            ) * self.running_var_imag + self.momentum * var_imag
        else:
            # Use running mean and variance during evaluation
            mean_real = self.running_mean_real
            mean_imag = self.running_mean_imag
            var_real = self.running_var_real
            var_imag = self.running_var_imag

        # Normalize the real and imaginary parts
        real_norm = (real - mean_real[None, :, None]) / torch.sqrt(
            var_real[None, :, None] + self.eps
        )
        imag_norm = (imag - mean_imag[None, :, None]) / torch.sqrt(
            var_imag[None, :, None] + self.eps
        )

        # Scale and shift the normalized real and imaginary parts
        real_out = self.real_weight[None, :, None] * real_norm + self.real_bias[None, :, None]
        imag_out = self.imag_weight[None, :, None] * imag_norm + self.imag_bias[None, :, None]

        # Recombine the normalized real and imaginary parts
        return torch.complex(real_out, imag_out)


class CosineActivation(nn.Module):
    """
    Cosine activation function for time encoding.
    Last channel is a linear transformation, no cos activation.
    """

    def __init__(self, in_features: int, out_features: int):
        assert out_features > 1, "Time encoding width must be at least 2."
        super(CosineActivation, self).__init__()
        self.out_features = out_features
        self.l1 = nn.Linear(in_features, out_features - 1, dtype=torch.float32)
        self.l2 = nn.Linear(in_features, 1, dtype=torch.float32)

    def forward(self, tau: torch.Tensor):
        return torch.cat([torch.cos(self.l1(tau)), self.l2(tau)], -1)


class FourierLayer(nn.Module):
    """
    out = torch.sin(Wx + phi). For BACON MFN.
    """

    def __init__(
        self,
        in_features,
        out_features,
        weight_scale,
        quantization_interval=2 * torch.pi,
        bias=False,
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.weight_scale = weight_scale
        self.quantization_interval = quantization_interval

        self.linear = nn.Linear(in_features, out_features, bias=bias)

        if quantization_interval is not None:
            r = 2 * weight_scale[0] / quantization_interval
            assert (
                float(int(r)) - r
            ) < 1e-5, "weight_scale should be divisible by quantization interval"

            # initialize weights as frequencies which are uniformally sampled across the
            for i in range(self.linear.weight.data.shape[1]):
                init = torch.randint_like(
                    self.linear.weight.data[:, i],
                    0,
                    int(2 * weight_scale[i] / quantization_interval) + 1,
                )
                init = init * quantization_interval - weight_scale[i]
                self.linear.weight.data[:, i] = init

        else:
            for i in range(self.linear.weight.data.shape[1]):
                self.linear.weight.data[:, i].uniform_(-weight_scale[i], weight_scale[i])

        # only phase is trainable
        self.linear.weight.requires_grad = False

        if bias:
            self.linear.bias.data.uniform_(-torch.pi, torch.pi)

    def forward(self, x):
        # sinc instead of sin
        return torch.sinc(self.linear(x))


class ComplexMSELoss(nn.Module):
    """
    Complex Mean Squared Error Loss on real / imaginary parts
    """

    def __init__(self, **kwargs):
        super().__init__()
        self.loss = nn.MSELoss(**kwargs)

    def forward(self, x, y):

        return self.loss(x.real, y.real) + self.loss(x.imag, y.imag)


class ComplexSmoothL1Loss(nn.Module):
    """
    Smooth L1 Loss on real / imaginary parts
    """

    def __init__(self, **kwargs):
        super().__init__()
        self.loss = nn.SmoothL1Loss(**kwargs)

    def forward(self, x, y):

        return self.loss(x.real, y.real) + self.loss(x.imag, y.imag)


class SSIMLoss(torch.nn.Module):
    def __init__(self, window_size=11, sigma=1.5, size_average=True):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.size_average = size_average

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Expect input of shape (B, C, H, W)
        """
        return 1 - self._ssim(x, y)

    def _ssim(self, x, y):
        """y
        Compute the SSIM (Structural Similarity Index) between two images.
        """
        sigma = self.sigma
        window_size = self.window_size
        size_average = self.size_average
        C1 = 0.01**2
        C2 = 0.03**2

        channel = x.size(1)
        window = self._gaussian_window(window_size, sigma).to(x.device).type(x.dtype)

        window = window.expand(channel, 1, window_size, window_size)

        mu1 = F.conv2d(x, window, padding=window_size // 2, groups=channel)
        mu2 = F.conv2d(y, window, padding=window_size // 2, groups=channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(x * x, window, padding=window_size // 2, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(y * y, window, padding=window_size // 2, groups=channel) - mu2_sq
        sigma12 = F.conv2d(x * y, window, padding=window_size // 2, groups=channel) - mu1_mu2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
            (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        )

        if size_average:
            return ssim_map.mean()
        else:
            return ssim_map.mean(1).mean(1).mean(1)

    def _gaussian_window(self) -> torch.Tensor:
        size = self.window_size
        sigma = self.sigma
        coords = torch.arange(size, dtype=torch.float)
        coords -= size // 2
        g = torch.exp(-(coords**2) / (2 * sigma**2))
        g /= g.sum()
        return g.outer(g)


class NRMSELoss(torch.nn.Module):
    def __init__(self):
        super(NRMSELoss, self).__init__()
        self.mse = torch.nn.MSELoss()

    def forward(self, x, y):
        range = torch.max(x) - torch.min(x)
        return torch.sqrt(self.mse(x, y)) / range
