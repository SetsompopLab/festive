"""
Pipeline for festive evaluation against reference, with recon option.
"""

import gc
import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from time import perf_counter
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import torch
from einops import einsum, rearrange
from jaxtyping import Complex, Float, Int
from loguru import logger
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, filtfilt, savgol_filter
from tqdm import tqdm
import matplotlib.pyplot as plt

from mr_util.interp import interp1d_no_extrap, interp1d_complex
from mr_util.unwrap import torch_unwrap_1d

from ..est import (
    FestiveModelConfig,
    FestiveTransform,
    GradshiftFeatures,
    GrappaEstimator,
    festive_feature,
    get_festive_features,
)
from ..fit.sh import spatial_spherical_harmonic_fit_highfreq_lowrank
from ..yaml import save_config
from ..utils import batch_iterator, get_totorch, normalize_scale, tonp
from ..est.sampling import rescaling_time_indices
from ..est.weights import LossWeighting, make_loss_weights, training_radii


@dataclass
class FestivePipelineConfig:
    # General Parameters
    device_idx: int = 1
    save: bool = True
    data_folder: str = "./festive"
    return_st_matrix: bool = (
        True  # TODO: make this more useful for speeding up estimation part of pipeline
    )

    # PREPROCESSING
    ksp_normalization_method: str = "scale-mag"  # 'scale-{ofs}-{mag}', or None.
    Npe_train_max: Union[None, int] = None  # for playing with how much data to use in training

    # FEATURES
    feature_normalization: Optional[tuple] = (
        None  # Range of features as (min, max). Default scales t [0, 1], and all else [-1, 1]
    )
    est_base_feature_names: list = field(default_factory=lambda: ["time", "zpos", "g"])
    est_add_shift_grad: bool = False  # adds shifted features
    est_gradshift_S: Optional[int] = 100  # number of shifts to add
    est_gradshift_M: int = 16  # downsampling factor
    est_gradshift_rtheta: bool = (
        True  # change shifted gradient feature space to rtheta rather than x/y
    )

    # ESTIMATION
    est_max_target_coils: Optional[int] = None
    est_kernel_svd_thresh: Optional[float] = None
    est_time_batch_size: int = 50
    early_temporal_subsample: bool = True
    loss_weighting: LossWeighting = "none"

    # POSTPROCESSING
    fmax: Optional[float] = None  # Hz, bandlimit temporal functions as post-processing
    bgnd_phase_removal: Union[str, None] = None  # None, mean, or first
    remove_st_magnitude: bool = False  # remove magnitude from spatio-temporal functions

    # Rescaling estimated phase. 1 for readout, may need 1/2 for diffusion weighted
    estimation_scale: int = 1
    estimation_rescaling_temporal_undersampling: int = 10  # for rescaling phase estimates faster
    estimation_rescaling_unwrap: bool = False  # May have to do this... but its slow!
    estimation_temporal_unwrap: bool = False  # unwrap estimates in time rather than in sapce

    # Singularity removal
    remove_singularities: bool = True  # remove singularities in SH fitting. This is slow!
    singularity_lap_thresh: int = 5
    singularity_dilate_width: int = 7
    singularity_filter_size: int = 11
    singularity_gaussian_sigma: float = 1.5

    # SH Fitting
    sh_fit_order: int = 3
    weight_sh_fit_by_rec_mag: bool = False  # weight SH fitting by magnitude of reconstruction
    sh_smooth_poly_order: int = (
        None  # order of polynomial smoothing for SH fitting. Good for Diffusion, bad for readout
    )
    sh_smooth_window_size: int = 50  # window size for smoothing SH fitting

    # Low-ranked SH fit. NOTE: compressing higher order turned off by default but it really helps!
    L_sh: Optional[int] = 15
    L_sh_compress: Optional[int] = None # Compress higher order coeffs even more
    sh_lr_compress_inds: Optional[Sequence[int]] = None # Indices of coeffs to compress, if None compress all > L_sh_compress
    sh_lr_temporal_undersampling: int = 25  # temporal undersampling used to estimate the SH spatial basis
    sh_lr_med_filt_size: Optional[int] = None # median filter after low-ranking

@dataclass
class FestivePipelineOutput:
    coeffs_sh: Float[torch.Tensor, "Nt Npe Ncoeff"]
    coords: Float[torch.Tensor, "X Y Z 3"]
    # below are returned if cfg.return_st_matrix
    phase_ests_img: Optional[Complex[torch.Tensor, "Nt_rs Npe X Y Z"]]
    phase_ests_sh: Optional[Complex[torch.Tensor, "Nt_rs Npe X Y Z"]]
    # Full set of timepoints (for coeffs)
    t_full: Int[torch.Tensor, "Nt_full"]
    # Indicies of reduced timepoints (for phasemaps, if returning)
    t_rs: Int[torch.Tensor, "Nt_rs"]


class FestivePipeline:
    def __init__(
        self,
        ksp_src: Complex[torch.Tensor, "Nc Nslc Nrp Nt Npe Nsrc"],
        ksp_tar: Complex[torch.Tensor, "Nc Nslc Nrp Nt Npe"],
        trj_tar: Float[torch.Tensor, "Nrp Nt Npe d"],
        times_tar: Float[torch.Tensor, "Nt Npe"],
        grad_tar: Float[torch.Tensor, "Nt Npe d"],
        slew_tar: Float[torch.Tensor, "Nt Npe d"],
        mps: Complex[torch.Tensor, "Nc X Y Nslc"],
        coords: Float[torch.Tensor, "X Y Nslc d"],
        slcpos_train: Float[torch.Tensor, "Nslc"],
        festive_kernel: torch.Tensor,
        rp_nom_idx: Optional[int] = None,
        slcpos_recon: Optional[Float[torch.Tensor, "Nslc_recon"]] = None,
        times_recon: Optional[Float[torch.Tensor, "Nt_recon Npe_recon"]] = None,
        init_recon: Optional[Float[torch.Tensor, "X Y Nslc_recon"]] = None,
        train_weights: Optional[Float[torch.Tensor, "Nslc Nrp Nt Npe"]] = None,
        cfg: FestivePipelineConfig = FestivePipelineConfig(),
        cfg_mdl: FestiveModelConfig = FestiveModelConfig(),
        output_path: Optional[str] = None,
    ):
        """
        Evaluate a field estimation model on a dataset, with option to do recons and compare to skope if provided.
        Now with support for multi-slice training data.

        Parameters
        ----------
        ksp_src : torch.Tensor
            Source k-space data: (Nc Nslc Nrp Nt Npe Nsrc)
        ksp_tar : torch.Tensor
            Target k-space data: (Nc Nslc Nrp Nt Npe)
        trj_tar : torch.Tensor
            Target trajectory data: (Nrp Nt Npe d)
        times_tar : torch.Tensor
            Target time data: (Nt, Npe)
        grad_tar : torch.Tensor
            Target gradient data: (Nt, Npe, d)
        slew_tar : torch.Tensor
            Target slew data: (Nt, Npe, d)
        slcpos_train : Sequence[float]
            Z positions of slices in meters.
        festive_kernel : torch.Tensor
            Festive kernel data: (Nsrc d)
        rp_nom_idx : int
            Index of nominal reference point in target data
        mps : torch.Tensor
            Maps data: (Nc *im_size, Nslc)
        slcpos_train : torch.Tensor
            Slice positions [m] for training
        slcpos_recon : Optional[torch.Tensor]
            Slice positions [m] for inference.
            Defaults to slcpos_train if not supplied.
        times_recon : Optional[torch.Tensor]
            Time positions [s] for inference.
            Defaults to times_tar if not supplied.
        train_weights : torch.Tensor, optional
            If supplied, is weighting of shape (Nslc, Nrp, Nt, Npe) on training points in loss.
            Useful: supply as a weight=0 for if areas outside extent are collected, else 1, for masked training.
        cfg : Optional[FestivePipelineConfig], optional
            Evaluation configuration, by default FestivePipelineConfig()
        output_path : Optional[str], optional
            Output path for saving results, by default uses ExperimentCfg.output_path
        """
        # dt in [s], round to nearest 0.1 microsecond
        dt = float(round(times_tar.diff(dim=0).mean().item() * 1e7)) / 1e7
        im_size = coords.shape[:2]

        # field estimation training
        Nc, Nslc, Nrp, Nt, Npe, Nsrc = ksp_src.shape
        d = trj_tar.shape[-1]

        # assertions
        assert (
            len(slcpos_train) == Nslc
        ), f"slcpos_train length {len(slcpos_train)} not valid, expect {Nslc}."
        assert trj_tar.shape == (
            Nrp,
            Nt,
            Npe,
            d,
        ), f"trj_tar shape {trj_tar.shape} not valid, expect {Nrp, Nt, Npe, d}."
        assert times_tar.shape == (
            Nt,
            Npe,
        ), f"times_tar shape {times_tar.shape} not valid, expect {Nt, Npe}."
        assert (
            times_tar.max() < 1
        ), f"Are you sure times are in seconds? Times max = {times_tar.abs().max().item():0.2e}"
        assert grad_tar.shape[:-1] == (
            Nt,
            Npe,
        ), f"grad_tar shape {grad_tar.shape} not valid, expect {Nt, Npe, d}."
        assert slew_tar.shape[:-1] == (
            Nt,
            Npe,
        ), f"slew_tar shape {slew_tar.shape} not valid, expect {Nt, Npe, d}."
        assert festive_kernel.shape == (
            Nsrc,
            d,
        ), f"festive_kernel shape {festive_kernel.shape} not valid."
        assert coords.shape == (
            *im_size,
            Nslc,
            3,
        ), f"coords shape {coords.shape} not valid, expect {im_size[0], im_size[1], Nslc, 3}."
        assert mps.shape == (
            Nc,
            *im_size,
            Nslc,
        ), f"mps shape {mps.shape} not valid, expect {(Nc, *im_size, Nslc)}."

        if train_weights is not None:
            assert train_weights.shape == (
                Nslc,
                Nrp,
                Nt,
                Npe,
            ), f"train_weights shape {train_weights.shape} not valid, expect {Nrp, Nt, Npe}."
            train_weights = train_weights.to(torch.float32)
            if not (train_weights.sum(dim=(0, 1)).flatten() > 0).all():
                n_zero = (train_weights.sum(dim=(0, 1)).flatten() == 0).sum().item()
                logger.warning(
                    f"Some datapoints have no train weighting! {n_zero} / {Nt * Npe} timepoints have no weights."
                )
        else:
            train_weights = torch.ones((Nslc, Nrp, Nt, Npe), dtype=torch.float32)

        # recon times
        if slcpos_recon is not None:
            assert (
                slcpos_recon.min() >= slcpos_train.min()
            ), f"slcpos_recon min {slcpos_recon.min()} must be >= slcpos_train min {slcpos_train.min()}."
            assert (
                slcpos_recon.max() <= slcpos_train.max()
            ), f"slcpos_recon max {slcpos_recon.max()} must be <= slcpos_train max {slcpos_train.max()}."
            for z in range(Nslc_recon):
                assert (
                    slcpos_recon[z] in slcpos_train
                ), f"slcpos_recon {slcpos_recon[z]} not in slcpos_train {slcpos_train}."
        else:
            slcpos_recon = slcpos_train.clone()

        if times_recon is not None:
            assert (
                times_recon.min() >= times_tar.min()
            ), f"times_recon min {times_recon.min()} must be >= times_tar min {times_tar.min()}."
            assert (
                times_recon.max() <= times_tar.max()
            ), f"times_recon max {times_recon.max()} must be <= times_tar max {times_tar.max()}."
            assert times_recon.ndim == 2, "Expect times_recon to be 2D input (Nt, Npe)"
        else:
            times_recon = times_tar.clone()

        # Inds of training and recon slices.
        Nt_recon, Npe_recon = times_recon.shape
        Nslc_recon = slcpos_recon.shape[0]

        # TODO: use this for inds of maps for regularizers
        self.slc_train_inds = torch.arange(Nslc)[:, None, None].expand(-1, Nt, Npe).long()

        self.slc_recon_inds = [torch.argmin((z - slcpos_train).abs()).item() for z in slcpos_recon]
        self.slc_train = slcpos_train[:, None, None].expand(-1, Nt, Npe)  # Nz Nt Npe

        # config validataion
        assert cfg.bgnd_phase_removal in [
            None,
            "mean",
            "first",
        ], f"bgnd_phase_removal must be None, 'mean', or 'first'. Got {cfg.bgnd_phase_removal}."
        if cfg.Npe_train_max is not None:
            assert (
                cfg.Npe_train_max <= Npe
            ), f"Npe_train_max must be less than or equal to Npe. Got {cfg.Npe_train_max} > {Npe}."
        if cfg.weight_sh_fit_by_rec_mag:
            assert (
                init_recon is not None
            ), "Must supply init_recon if weight_sh_fit_by_rec_mag is True."
            assert init_recon.shape == (
                *im_size,
                Nslc_recon,
            ), f"init_recon shape {init_recon.shape} not valid, expect {(*im_size, Nslc_recon)}."
            self.init_recon = init_recon
        else:
            self.init_recon = None

        # for diffusion
        if Npe_recon != Npe:
            assert (
                Npe == 1
            ), f"Only support Npe_recon != Npe for Npe=1. Got Npe={Npe} and Npe_recon={Npe_recon}."

        # Device
        device = torch.device(cfg.device_idx)
        to_dev = get_totorch(device)
        to_cpu = get_totorch("cpu")

        # TODO: cleanup i/o stuff
        self.sink_id = None
        self.save = False
        if cfg.save:
            time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            if output_path is None:
                output_path = f"{cfg.data_folder}/{time_str}"
            os.makedirs(output_path, exist_ok=True)
            save_config(cfg, os.path.join(output_path, "evaluation_cfg.yaml"))
            log_pth = os.path.join(output_path, "log.txt")
            if os.path.exists(log_pth):
                os.remove(log_pth)
            self.sink_id = logger.add(log_pth, level="INFO", format="{time} {message}")
            self.save = True

        # Unpacking
        logger.info(f"Starting FESTIVE evaluation.")
        logger.info(f"Festive Model Config: {cfg_mdl}")

        # scale ksp by abs max
        ksp_src = ksp_src / ksp_src.abs().amax()
        ksp_tar = ksp_tar / ksp_tar.abs().amax()

        # rp nom idx
        if rp_nom_idx is None:
            rp_nom_idx = torch.argmin(trj_tar[:, 0, 0, :].norm(p=2, dim=-1)).item()

        # Save
        self.coords = coords
        self.Nslc = Nslc
        self.Nslc_recon = Nslc_recon
        self.output_path = output_path
        self.cfg = cfg
        self.cfg_mdl = cfg_mdl
        self.trj_tar = trj_tar
        self.ksp_tar = ksp_tar
        self.times_tar = times_tar
        self.grad_tar = grad_tar
        self.slew_tar = slew_tar
        self.ksp_src = ksp_src
        self.festive_kernel = festive_kernel
        self.rp_nom_idx = rp_nom_idx
        self.mps = mps
        self.times_recon = times_recon
        self.device = device
        self.to_dev = to_dev
        self.to_cpu = to_cpu
        self.dt = dt
        self.im_size = im_size
        self.Nrp = Nrp
        self.Nt = Nt
        self.Npe = Npe
        self.Nsrc = Nsrc
        self.d = d
        self.Nc = Nc
        self.Npe_recon = Npe_recon
        self.Nt_recon = Nt_recon
        self.train_weights = train_weights
        self.start_time = perf_counter()

        # to fill
        self.features_train = None
        self.features_test = None

    def run(self) -> FestivePipelineOutput:
        """
        Run the full pipeline
        """

        self.feature_extraction()

        self.preprocess()

        estimation_output, mets = self.estimation()

        self.summarize(mets)

        return estimation_output

    def feature_extraction(self):
        def scale_pm1(x: torch.Tensor) -> torch.Tensor:
            x_scale = x.view(-1, x.shape[-1]).abs().max(dim=0).values
            x_scale[torch.isclose(x_scale, torch.zeros_like(x_scale))] = 1  # avoid division by zero
            return x / x_scale

        def add_slice_dim(x: torch.Tensor, Nslc) -> torch.Tensor:
            ndim = x.ndim
            expand_dims = [-1] * ndim
            return x.unsqueeze(0).expand(Nslc, *expand_dims).cpu()

        # by default, normalize all waveforms to [-1, 1]
        traj = add_slice_dim(scale_pm1(self.trj_tar[self.rp_nom_idx]), self.Nslc)
        grad = add_slice_dim(scale_pm1(self.grad_tar), self.Nslc)
        slew = add_slice_dim(scale_pm1(self.slew_tar), self.Nslc)

        # by default, normalize time [0, 1]
        tmin, tmax = self.times_tar.min(), self.times_tar.max()
        assert (
            tmax - tmin
        ) > 1e-6, f"No time range to train, got trange={(tmax-tmin).item():1e3:0.3f}ms"
        t = add_slice_dim((self.times_tar - tmin) / (tmax - tmin), self.Nslc)
        t_test = (self.times_recon - tmin) / (tmax - tmin)

        # by default, normalize zpos [-1, 1]
        zpos = self.slc_train.cpu()
        zpos_scale = zpos.abs().max().item()
        if zpos_scale > 1e-5:
            zpos = zpos / zpos_scale

        """
        Some custom defined features which have proven useful in the past
        """
        # kpe - time accumulated along each phase encode
        kpe_hard = festive_feature(name="kpe_hard", val=((traj[..., 0]) * torch.sign(grad[..., 0])))
        kpe = festive_feature(
            name="kpe", val=self.to_cpu(gaussian_filter1d(kpe_hard.val.cpu().numpy(), 6, axis=1))
        )
        # kwind - time accumulated since the start of a u-shaped winding
        kwind_hard = festive_feature(
            name="kwind_hard",
            val=(traj[..., 0] + traj[..., 0].min()) * torch.sign(grad[..., 0]) / 2,
        )
        kwind = festive_feature(
            name="kwind",
            val=self.to_cpu(gaussian_filter1d(kwind_hard.val.cpu().numpy(), 6, axis=1)),
        )
        # trajectory twice as fast (for EPI)
        k2 = festive_feature(name="k2", val=torch.cat([traj[::2, :, 0], traj[::2, :, 0]], dim=0))
        # slice feature
        zpos = festive_feature(name="zpos", val=zpos)
        
        # pe index feature
        pe = festive_feature(name="pe", val=(torch.arange(self.Npe))[None, None, :].expand(self.Nslc, self.Nt, self.Npe).to(traj.device).float())
        if pe.val.max() > 1e-5:
            pe.val = pe.val / pe.val.max()

        features = get_festive_features(
            self.cfg.est_base_feature_names,
            t,
            traj,
            grad,
            slew,
            customFeatures=[kpe, kwind, kpe_hard, kwind_hard, k2, zpos, pe],
            normalization=self.cfg.feature_normalization,
            device=self.device,
            gradshift=GradshiftFeatures(
                enable=self.cfg.est_add_shift_grad,
                S=self.cfg.est_gradshift_S,
                M=self.cfg.est_gradshift_M,
                rtheta=self.cfg.est_gradshift_rtheta,
            ),
        )  # (Nslc, Nt, Npe, Nfeat)
        self.features_train = features.clone()
        Nfeat = self.features_train.shape[-1]

        # populate test features
        self.features_test = (
            torch.zeros((self.Nslc_recon, self.Nt_recon, self.Npe_recon, Nfeat))
            .to(features.device)
            .to(features.dtype)
        )
        for z_idx in range(self.Nslc_recon):
            ztr_idx = self.slc_recon_inds[z_idx]
            slc_features = features[ztr_idx].clone()
            # Get temporal features with interpolation
            if (self.Nt != self.Nt_recon) or (self.Npe != self.Npe_recon):
                for i in range(self.Npe_recon):
                    # Use nearest neighbor for extrapolation to unseen test feature region
                    feature_interpolator = interp1d_no_extrap(
                        t[ztr_idx, :, i], slc_features[:, i], axis=0, kind="linear"
                    )
                    self.features_test[z_idx, :, i] = feature_interpolator(t_test[:, i])
            else:
                self.features_test[z_idx] = slc_features

        return features

    def preprocess(self):
        """
        Kspace pre-processing
        """
        # normalization between src and target
        if self.cfg.ksp_normalization_method is not None:
            if "scale" in self.cfg.ksp_normalization_method:
                ofs = True if "ofs" in self.cfg.ksp_normalization_method else False
                mag = True if "mag" in self.cfg.ksp_normalization_method else False

                # normalize just to start of waveform
                src_nom_idx = torch.argmin(self.festive_kernel.norm(p=2, dim=-1)).item()
                _, a, b = normalize_scale(
                    self.ksp_tar[:, :, :, :100],
                    self.ksp_src[:, :, :, :100, :, src_nom_idx],
                    ofs=ofs,
                    mag=mag,
                    return_a_b=True,
                )
                self.ksp_tar = a * self.ksp_tar + b
                if mag:
                    logger.info(
                        f"Normalizing tar to src as tar <-- {a:0.2f} * tar + {b:0.2f} (mag={mag}, ofs={ofs})"
                    )
                else:
                    ar, ai = a.real, a.imag
                    br, bi = b.real, b.imag
                    logger.info(
                        f"Normalizing tar to src as tar <-- {ar:0.2f}+j{ai:0.2f} * tar + {br:0.2f}+j{bi:0.2f} (mag={mag}, ofs={ofs})"
                    )

            else:
                raise ValueError(
                    f"Invalid ksp normalization method: {self.cfg.ksp_normalization_method}"
                )

        """
        Training data dimensions
        """
        # limit training size
        if self.cfg.Npe_train_max is not None:
            logger.info(
                f"Training with {self.cfg.Npe_train_max} PEs (Ntrain = {self.features_train.shape[0]})."
            )
            Npe_train = self.cfg.Npe_train_max
        else:
            Npe_train = self.Npe

        self.ksp_src = rearrange(
            self.ksp_src[..., 0:Npe_train, :], "Nc Nz Nrp Nt Npe Nsrc -> Nrp (Nt Nz Npe) Nsrc Nc"
        )
        self.ksp_tar = rearrange(
            self.ksp_tar[..., 0:Npe_train], "Nc Nz Nrp Nt Npe -> Nrp (Nt Nz Npe) Nc"
        )
        self.train_weights = rearrange(
            self.train_weights[..., 0:Npe_train], "Nz Nrp Nt Npe -> Nrp (Nt Nz Npe)"
        )
        self.times_tar = rearrange(
            self.times_tar[..., 0:Npe_train][None,].expand(self.Nslc, -1, -1),
            "Nz Nt Npe -> (Nt Nz Npe)",
        )
        self.features_train = rearrange(
            self.features_train[:, :, 0:Npe_train, :], "Nz Nt Npe Nfeat -> (Nt Nz Npe) Nfeat"
        )
        self.slice_indices_train = torch.arange(self.Nslc)[None, :, None].expand(
            self.Nt, -1, min(Npe_train, self.Npe)
        ).reshape(-1)
        self.train_weights = make_loss_weights(
            self.train_weights, self.cfg.loss_weighting,
            times=self.times_tar[None].expand_as(self.train_weights),
            radii=training_radii(self.trj_tar[:, :, :Npe_train], self.Nslc)
            if self.cfg.loss_weighting == "high_k" else None,
        )

        return

    def estimation(self) -> Tuple[FestivePipelineOutput, dict]:
        """
        Estimation
        """

        self._cleanup_gpu()

        FEST = GrappaEstimator(
            im_size=self.im_size,
            src_data=self.ksp_src,
            tar_data=self.ksp_tar,
            src_vecs=self.festive_kernel[None, ...],
            times=self.times_tar,
            features=self.features_train,
            coords=self.coords,
            mps=self.mps,  # TODO: figure out how to incorporate for regularizers with multislice condition
            train_weights=self.train_weights,
            max_target_coils=self.cfg.est_max_target_coils,
            time_batch_size=self.cfg.est_time_batch_size,
            kernel_svd_thresh=self.cfg.est_kernel_svd_thresh,
            device = self.device,
            slice_indices=self.slice_indices_train,
        )

        t_train_start = perf_counter()
        loss = FEST.train(self.cfg_mdl)
        t_train = perf_counter() - t_train_start

        t_est_start = perf_counter()

        FEST_mps = FEST.mps.clone()

        # Estimate per slice.
        needs_rescaling = self.Nslc_recon > 1 or (
            self.cfg.estimation_scale != 1 or self.cfg.remove_st_magnitude
            or self.cfg.remove_singularities
        )
        early_indices = None
        if self.cfg.early_temporal_subsample and needs_rescaling and not self.cfg.estimation_temporal_unwrap:
            early_indices = torch.from_numpy(rescaling_time_indices(
                self.Nt_recon, self.cfg.estimation_rescaling_temporal_undersampling
            )).long()
        phase_count = self.Nt_recon if early_indices is None else len(early_indices)
        phase_ests_img = torch.zeros(
            (phase_count, self.Npe_recon, *self.im_size, self.Nslc_recon), dtype=torch.float32
        )
        pbar = tqdm(
            total=self.Nslc_recon, desc="Per-slice Estimation", disable=self.Nslc_recon == 1
        )

        # save raw spatials / temporals in output rather than the globals (because of phase singularity issue)
        spatials_perslc_raw, temporals_perslc_raw = [], []
        perslc_maxrank = 0

        for z in range(self.Nslc_recon):
            # temporarily set maps to this shot
            FEST.mps = FEST_mps[..., self.slc_recon_inds[z]]

            # compute and expand phase maps
            pbar.set_postfix_str(f"estimate_phase()")
            temporal_funcs, spatial_funcs = FEST.estimate_phase(
                features=self.features_test[z] if self.save or early_indices is None
                else self.features_test[z][early_indices],
                return_decomp=True,
                verbose=self.Nslc_recon == 1,  # Nz Nt Npe Nfeat
            )

            # remove inds with nans
            ti_nan_check = temporal_funcs[0, :, :].isnan().any(dim=0)
            si_nan_check = spatial_funcs[:, spatial_funcs.shape[1]//2, :].isnan().any(dim=-1)
            nan_inds = torch.bitwise_or(ti_nan_check, si_nan_check)
            if nan_inds.any():
                nan_inds_where = torch.where(nan_inds)[0].cpu().numpy().tolist()
                logger.warning(f"Slice {z}: Found nan at rank inds {nan_inds_where}. Removing them.")
                temporal_funcs = temporal_funcs[..., ~nan_inds]
                spatial_funcs = spatial_funcs[~nan_inds, ...]

            spatials_perslc_raw.append(spatial_funcs.clone().cpu())
            temporals_perslc_raw.append(temporal_funcs.clone().cpu())
            if spatial_funcs.shape[0] > perslc_maxrank:
                perslc_maxrank = spatial_funcs.shape[0]

            pbar.set_postfix_str(f"expand_spatio_temporal()")
            expansion_temporals = temporal_funcs
            if self.save and early_indices is not None:
                expansion_temporals = temporal_funcs[early_indices]
            phase_ests_img[..., z] = FEST.expand_spatio_temporal(
                expansion_temporals, spatial_funcs, return_angle=True, verbose=self.Nslc_recon == 1
            )
            pbar.update(1)
        pbar.close()

        if self.save:
            logger.info(f"Saving raw spatial/temporal funcs per slice...")
            spatial_funcs_raw = torch.zeros(
                (perslc_maxrank, *spatials_perslc_raw[0].shape[1:], self.Nslc_recon), 
                device=spatials_perslc_raw[0].device, 
                dtype=spatials_perslc_raw[0].dtype,
            )
            temporal_funcs_raw = torch.zeros(
                (*temporals_perslc_raw[0].shape[:-1], perslc_maxrank, self.Nslc_recon), 
                device=temporals_perslc_raw[0].device, 
                dtype=temporals_perslc_raw[0].dtype,
            )
            for i in range(self.Nslc_recon):
                bi = spatials_perslc_raw[i].shape[0]
                spatial_funcs_raw[:bi, ..., i] = spatials_perslc_raw[i]
                temporal_funcs_raw[..., :bi, i] = temporals_perslc_raw[i]   
            ests_pth = os.path.join(self.output_path, "estimates")
            os.makedirs(ests_pth, exist_ok=True)
            torch.save(
                dict(
                    temporal_funcs=temporal_funcs_raw,
                    spatial_funcs=spatial_funcs_raw,
                ), 
                os.path.join(ests_pth, "st_raw.pt"),
            )

            # save the model and requirements for estimation
            torch.save(
                dict(
                    mdl = FEST.mdl.cpu(),
                    kernel_coords = FEST.src_vecs.cpu(),
                    coords = self.coords.cpu(),
                    mps = FEST_mps.cpu(),
                    NcSrc = FEST.NcSrc,
                    NcTar = FEST.NcTar,
                    feats = self.features_test,
                    feat_names = self.cfg.est_base_feature_names,
                ),
                os.path.join(self.output_path, "mdl_and_reqs.pt")
            )

        # unwrap phase per timepoint
        if self.cfg.estimation_temporal_unwrap:
            logger.info(f"Unwrapping phase per timepoint rather than spatially.")

            # works better if we remove the first timepoint
            phase_ests_img = torch.angle(
                torch.exp(1j * phase_ests_img) * torch.exp(-1j * phase_ests_img[0:1])
            )

            T, P, X, Y, Z = phase_ests_img.shape
            phase_ests_img = rearrange(phase_ests_img, "T P X Y Z -> (P X Y Z) T")

            # for speed, also only need to unwrap where there is a wrap
            unwrp_ranges = phase_ests_img.max(dim=1).values - phase_ests_img.min(dim=1).values
            unwrp_vox_inds = torch.where(unwrp_ranges > 0.5 * np.pi)[0]  # list of indices to unwrap

            if len(unwrp_vox_inds) > 0:
                batch_iter, Nbatch = batch_iterator(
                    len(unwrp_vox_inds), batch_size=1024, return_len=True
                )
                for nl, nr in tqdm(
                    batch_iter,
                    total=Nbatch,
                    desc="Festive: Temporally Unwrapping Phase Batching",
                    leave=False,
                ):
                    inds = unwrp_vox_inds[nl:nr]
                    phase_ests_img[inds] = torch_unwrap_1d(phase_ests_img[inds])
            else:
                logger.info("No voxels to unwrap!")

            phase_ests_img = rearrange(
                phase_ests_img, "(P X Y Z) T -> T P X Y Z", X=X, Y=Y, Z=Z, P=P
            )

        # Phase rescaling / singularity removals
        if needs_rescaling:
            # Set maps as recon maps
            FEST.mps = FEST_mps[..., self.slc_recon_inds]

            # Re compute basis with different estimation scale, or to combine multislice info
            phase_ests_img, t_full, t_rs = FEST.rescale_phase_to_decomp(
                phase_ests_img,
                self.cfg.estimation_scale,
                unwrap=self.cfg.estimation_rescaling_unwrap,
                temporal_undersampling=self.cfg.estimation_rescaling_temporal_undersampling
                if early_indices is None else 1,
                svd_thresh=perslc_maxrank,  # same rank as before
                verbose=True,
                im_size=(*self.im_size, self.Nslc_recon),
                remove_singularities=self.cfg.remove_singularities,
                unwrap_2d_only=True,
                return_phasemaps=True,
                return_st=False,
                return_downsampled=True,
                LAP_THRESH=self.cfg.singularity_lap_thresh,
                dilate_size=(self.cfg.singularity_dilate_width, self.cfg.singularity_dilate_width),
                filter_size=(self.cfg.singularity_filter_size, self.cfg.singularity_filter_size),
                GAUSS_FILT_SIGMA=self.cfg.singularity_gaussian_sigma,
            )
        else:
            t_full = torch.arange(phase_ests_img.shape[0])
            t_rs = t_full
        if early_indices is not None:
            t_full = torch.arange(self.Nt_recon)
            t_rs = early_indices
        operating_on_downsampled = t_rs.numel() < t_full.numel()

        # flip sign, since we assume phase applied as exp(-1j * phase) but we estimate exp(1j * phase)
        phase_ests_img = -phase_ests_img

        # find mean phase estimate as the background phase
        if self.cfg.bgnd_phase_removal == "mean":
            phase_bgnd = phase_ests_img.mean(dim=0)
            phase_ests_img = phase_ests_img - phase_bgnd[None,]
            phase_bgnd = self.to_dev(phase_bgnd)
        elif self.cfg.bgnd_phase_removal == "first":
            phase_bgnd = phase_ests_img[0]
            phase_ests_img = phase_ests_img - phase_bgnd[None,]
            phase_bgnd = self.to_dev(phase_bgnd)
        else:
            phase_bgnd = torch.zeros(self.im_size, dtype=torch.float32, device=self.device)

        # for weighted coeff fit.
        if self.cfg.weight_sh_fit_by_rec_mag:
            sh_fit_weights = (self.init_recon.abs() / self.init_recon.abs().max()).float()
            # TODO: param threshold
            sh_fit_weights = (sh_fit_weights > 0.15).float()
            if self.Nslc_recon == 1:
                sh_fit_weights = sh_fit_weights[..., 0]
        else:
            sh_fit_weights = None

        # 3D Coefficient fit
        mps_mask = (
            self.mps[..., self.slc_recon_inds].conj() * self.mps[..., self.slc_recon_inds]
        ).abs().sum(dim=0) > 0

        # Avoid compounding the rescaling undersampling with the SH fit's own
        # temporal undersampling, and preserve temporal filter widths in samples.
        sh_lr_temporal_ds = self.cfg.sh_lr_temporal_undersampling
        sh_lr_med_filt_size = self.cfg.sh_lr_med_filt_size
        if operating_on_downsampled:
            rs_scale = t_rs.numel() / t_full.numel()
            sh_lr_temporal_ds = max(1, round(sh_lr_temporal_ds * rs_scale))
            if sh_lr_med_filt_size is not None:
                sh_lr_med_filt_size = max(1, round(sh_lr_med_filt_size * rs_scale))
                if sh_lr_med_filt_size % 2 == 0:
                    sh_lr_med_filt_size += 1

        if self.Nslc_recon > 1:
            coeffs_sh, phase_ests_sh = spatial_spherical_harmonic_fit_highfreq_lowrank(
                phase_ests_img,
                coords=self.coords,
                mask=mps_mask,
                batch_size=64,
                weights=sh_fit_weights,
                order=self.cfg.sh_fit_order,
                rank=self.cfg.L_sh,
                lr_temporal_undersampling=sh_lr_temporal_ds,
                rank_compress=self.cfg.L_sh_compress,
                rank_compress_inds=self.cfg.sh_lr_compress_inds,
                compressed_median_filt_size=sh_lr_med_filt_size,
            )
        else:
            # 2D fit
            crd = self.coords[:, :, 0].clone()
            crd[..., 2] = 0
            coeffs_sh, phase_ests_sh = spatial_spherical_harmonic_fit_highfreq_lowrank(
                phase_ests_img[..., 0],
                mask=mps_mask[..., 0],
                coords=crd,
                batch_size=64,
                weights=sh_fit_weights,
                order=self.cfg.sh_fit_order,
                rank=self.cfg.L_sh,
                lr_temporal_undersampling=sh_lr_temporal_ds,
                rank_compress=self.cfg.L_sh_compress,
                rank_compress_inds=self.cfg.sh_lr_compress_inds,
                compressed_median_filt_size=sh_lr_med_filt_size,
            )
            phase_ests_sh = phase_ests_sh[..., None]

        # pad coeffs to at least 16
        if self.cfg.sh_fit_order < 3:
            npad = 16 - coeffs_sh.shape[-1]
            coeffs_sh = torch.cat(
                [coeffs_sh, torch.zeros((*coeffs_sh.shape[:-1], npad), device=coeffs_sh.device)],
                dim=-1,
            )

        # Upsample Coeffs back to full times
        if operating_on_downsampled:
            cdev = coeffs_sh.device
            coeffs_sh = interp1d_complex(
                coeffs_sh.to(self.device),
                t_rs.to(self.device).float(),
                t_full.to(self.device).float(),
                dim=0, backend="torch",
            ).to(cdev)

        # mask phase_ests_sh
        if self.cfg.return_st_matrix:
            phase_ests_sh = phase_ests_sh * mps_mask[None, None].to(phase_ests_sh.device)
        else:
            phase_ests_img = None
            phase_ests_sh = None

        # bandlimit
        if self.cfg.fmax is not None and self.cfg.fmax > 0:
            logger.info(f"Applying low-pass filter with to sh coeffs with fmax={self.cfg.fmax} Hz.")
            b, a = butter(4, self.cfg.fmax / (1 / (2 * self.dt)), "low")
            coeffs_sh = self.to_dev(filtfilt(b, a, tonp(coeffs_sh), axis=0).copy())

        # Smooth Coefficients
        if self.cfg.sh_smooth_poly_order is not None and self.cfg.sh_smooth_poly_order > 0:
            logger.info(
                f"Smoothing SH coefficients with polynomial order {self.cfg.sh_smooth_poly_order}."
            )
            batch_dims = coeffs_sh.shape[1:]
            coeffs_sh = coeffs_sh.reshape(coeffs_sh.shape[0], -1)
            smoothed_coeffs = torch.zeros_like(coeffs_sh)
            for i in tqdm(
                range(coeffs_sh.shape[1]),
                desc="Smoothing SH Coeffs",
                total=coeffs_sh.shape[1],
                leave=False,
            ):
                smoothed_coeffs[:, i] = self.to_cpu(
                    savgol_filter(
                        tonp(coeffs_sh[:, i]),
                        self.cfg.sh_smooth_window_size,
                        self.cfg.sh_smooth_poly_order,
                    )
                )
            smoothed_coeffs = smoothed_coeffs.reshape((coeffs_sh.shape[0], *batch_dims))
            coeffs_sh = self.to_dev(smoothed_coeffs)

        # remove start of coeffs
        coeffs_sh = coeffs_sh - coeffs_sh[0]

        # replicate PE case for DWI
        if self.Npe_recon != self.Npe:
            if self.cfg.return_st_matrix:
                phase_ests_img = phase_ests_img.repeat(
                    1, self.Npe_recon, *([1] * len(phase_ests_img.shape[2:]))
                )
                phase_ests_sh = phase_ests_sh.repeat(
                    1, self.Npe_recon, *([1] * len(phase_ests_sh.shape[2:]))
                )
            coeffs_sh = coeffs_sh.repeat(1, self.Npe_recon, *([1] * len(coeffs_sh.shape[2:])))

        t_est = perf_counter() - t_est_start


        out = FestivePipelineOutput(
            coeffs_sh=coeffs_sh.cpu(),
            coords=self.coords.cpu(),
            phase_ests_img=phase_ests_img.cpu() if phase_ests_img is not None else None,
            phase_ests_sh=phase_ests_sh.cpu() if phase_ests_sh is not None else None,
            t_full=t_full.cpu(),
            t_rs=t_rs.cpu(),
        )

        mets = dict(loss=loss, t_train=t_train, t_est=t_est, L=perslc_maxrank,
                    training=FEST.training_info)

        # Save things
        if self.save:
            ests_pth = os.path.join(self.output_path, "estimates")
            os.makedirs(ests_pth, exist_ok=True)
            with open(os.path.join(self.output_path, "training.json"), "w") as stream:
                json.dump(FEST.training_info, stream, indent=2)
            torch.save(
                dict(
                    coeffs_sh=coeffs_sh,
                    coords=self.coords,
                ),
                os.path.join(ests_pth, "festive_output.pt"),
            )
            # save plot of loss curve
            logger.info(f"Saving loss curve to {os.path.join(self.output_path, 'loss.png')}")
            fig, ax = plt.subplots(1, 2, figsize=(10,5))
            loss_np = tonp(loss)
            ax[0].plot(np.arange(len(loss_np)), loss_np)
            ax[0].set_xlabel("Step")
            ax[0].set_ylabel("Loss")
            ax[0].set_title("Festive Loss Curve")
            ax[1].semilogy(np.arange(len(loss_np)), loss_np)
            ax[1].set_xlabel("Step")
            ax[1].set_ylabel("Loss")
            ax[1].set_title("Festive Loss Curve")
            fig.tight_layout()
            fig.suptitle(f"Final loss: {loss_np[-1]:0.2e}")
            fig.savefig(os.path.join(self.output_path, "loss.png"))
            plt.close(fig)

        return out, mets

    def summarize(self, mets: dict):

        # unpack
        loss = mets["loss"]
        t_train = mets["t_train"]
        t_est = mets["t_est"]
        L_eddy = mets["L"]

        """
        Report Summary to log
        """
        t_tot = perf_counter() - self.start_time
        logger.info(f"Final Model Loss: {tonp(loss[-1]):0.2e}")
        logger.info(f"Computation kernel_rank={L_eddy}.")
        logger.info(f"Total Execution Time: {(t_tot):0.3f}s.")
        logger.info(f"\tFestives Train Time: {(t_train):0.3f}s.")
        logger.info(f"\tFestives Estim Time: {(t_est):0.3f}s.")

        if self.output_path is not None:
            logger.info(f"Results saved to: {self.output_path}")
        
        if self.cfg.save:
            logger.remove(self.sink_id)

        logger.info("Done with Festive Evaluation!")

    def _cleanup_gpu(self):
        torch.cuda.empty_cache()
        gc.collect()
