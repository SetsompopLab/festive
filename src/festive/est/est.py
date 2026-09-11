"""
Various transforms that are useful for moving between types of information.
All implemented in torch.
"""

import gc
from time import perf_counter
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import torch
from einops import einsum, rearrange
from loguru import logger
from scipy.ndimage import binary_erosion
from tqdm import tqdm

from mr_util.unwrap import torch_unwrap_spatial
from mr_util.interp import interp1d_complex
from mr_util.utils import fft, gen_grd, ifft

from ..fit.sh import SH_2D_COEFFICIENT_INDICES, form_spherical_bases
from ..decomps import spatiotemporal_decomposition
from ..utils import batch_iterator, get_totorch, tonp
from .cfg import FestiveModelConfig
from .festive_transform import FestiveTransform
from .models import FestiveModel
from .initialization import initialize_clustered_kernels
from .sampling import rescaling_time_indices
from .regularizers import LaplacianRegularizer, SphericalHarmonicRegularizer, TikonovRegularizer


# TODO: merge all of this into festive pipeline?
class GrappaEstimator:
    """
    Field estimator using GRAPPA kernels.

    Training involves fitting GRAPPA kernels between the source and target data.
    Estimation involves computing the phase at a given timepoint by taking the FFT of the GRAPPA kernels.

    """

    def __init__(
        self,
        im_size: Tuple[int, int],
        src_data: torch.Tensor,
        tar_data: torch.Tensor,
        src_vecs: torch.Tensor,
        times: torch.Tensor,
        features: torch.Tensor,
        coords: torch.Tensor,
        mps: torch.Tensor,
        max_target_coils: Optional[int] = None,
        time_batch_size: Optional[int] = 1,
        kernel_svd_thresh: Optional[float] = None,
        train_weights: Optional[torch.Tensor] = None,
        device: torch.device = torch.device("cpu"),
        slice_indices: Optional[torch.Tensor] = None,
    ):
        """
        Initialization does the following:
        1) Calls super init to load data to device, compute coil reduction basis, and compute ESPIRIT maps
        2) Possibly reduces target data to first coil component

        Parameters
        ----------
        im_size : Tuple
            image size for estimation
        src_data : torch.Tensor <complex>
            source k-space data with shape (B, Ntrain, Nsrc, Nc).
                B - replicate dimension
                Ntrain - number of unique points to evaluate fields at
                Nsrc - Number of source points in the festive kernel
                Nc - Number of coils
        tar_data : torch.Tensor <complex>
            target k-space data with shape (B, Ntrain, Nc)
        src_vecs : torch.Tensor <float>
            the vectors describing the distance of source points to targets. Shape (Ntrain, Nsrc, d).
            if Ntrain=1, kernel is assumed to be the same for all training points.
            All training points in batched (B) dimension assumed to have same source vecs.
        times : torch.Tensor <float>
            Times in seconds at which the data was acquired along readout, in shape (Ntrain,)
        features : torch.Tensor <float>
            Features used in festive MLP to query for GRAPPA kernels, in shape (Ntrain, Nfeat). See get_festive_features() below.
            All training points in batched (B) dimension assumed to have same features.
        coords : torch.Tensor <float>
            Imaging coordinates in [m], (*im_size, Nslc, 3)
        mps : torch.Tensor <float>
            Sensitivity maps, (Nc, *im_size, Nslc)
            Assumes coils already compressed to SVD bases
        max_target_coils : Optional[int]
            Whether to reduce target data to first SVD component, by default False
        time_batch_size : Optional[bool]
            Number of time points to batch for estimation (inference) computations, by default 1
        kernel_svd_thresh : Optional[float, int]
            If provided, will use SVD compression on estimation kernels with kernel_svd_thresh as the threshold on the singlar value energy to
            compute the kspace kernels to image space fields transform.
            If type is float, assuming it is a percentage of energy to retain. If type is int, assuming it is the rank of the SVD.
        train_weights : Optional[torch.Tensor]
            If supplied, is weighting of shape (B, Ntrain,) on training points in loss.
            Useful: supply as a weight=0 for if areas outside extent are collected, else 1, for masked training.
        """
        # initialization
        # check input sizes and shapes
        self.im_size = im_size
        self.ndim = len(self.im_size)
        self.B, self.Ntrain, self.Nc = tar_data.shape
        assert (
            src_data.shape[-1] == self.Nc
        ), f"Source needs coil dimenion on first axis. Got shape {src_data.shape}"
        assert (
            src_data.shape[0:2] == tar_data.shape[0:2]
        ), f"Source data shape unexpected, got {src_data.shape} for {tar_data.shape} target data"

        # get data on device
        self.device = device
        self.to_dev = get_totorch(self.device)

        # keep data on cpu for now
        src_data = src_data.cpu()
        tar_data = tar_data.cpu()

        # gather coordinates of each pixel in XYZ space
        self.coords = coords

        self.mps = mps
        self.src_data = src_data
        self.tar_data = tar_data

        # grappa-specific shapings
        self.B, self.Ntrain, self.Nsrc, self.Nc = self.src_data.shape

        # kernel attribues
        assert src_vecs.shape[1] == self.Nsrc
        self.src_vecs = self.to_dev(src_vecs)
        self.times = self.to_dev(times)

        # features
        if len(features.shape) == 1:
            features = features[..., None]
        self.nfeatures = features.shape[-1]
        assert (
            features.shape[0] == self.Ntrain
        ), f"Features shape {features.shape} not matching number of training points in source data."
        self.features = self.to_dev(features)

        # for use with one body coil in target
        self.NcSrc = self.src_data.shape[-1]
        self.NcTar = (
            self.tar_data.shape[-1]
            if max_target_coils is None
            else min(max_target_coils, self.tar_data.shape[-1])
        )
        if self.NcTar < self.tar_data.shape[-1]:
            logger.info(f"Reducing target data to {self.NcTar} coils.")
            self.tar_data = self.tar_data[..., 0 : self.NcTar]

        # estimation parameters
        if kernel_svd_thresh is not None:
            if isinstance(kernel_svd_thresh, int):
                assert kernel_svd_thresh > 0
            elif isinstance(kernel_svd_thresh, float):
                assert kernel_svd_thresh <= 1.0
        self.kernel_svd_thresh = kernel_svd_thresh
        self.time_batch_size = time_batch_size

        # weight different training points in loss differently
        self.train_weights = train_weights
        self.slice_indices = slice_indices

        # to fill
        self.mdl = None

    def train(self, cfg: FestiveModelConfig = FestiveModelConfig()):
        """
        Function to train the field estimator kernels from the data.

        This function will:
            1. Train an MLP to estimate the field at each timepoint in the trajectory.
            2. Extract the kernels from the MLP.
            3. Save the kernels to the FieldEstimator object.

        Parameters
        ----------
        cfg: FestiveModelConfig
            Configuration for the model training with the following parameters:

            target: str
                The name of the model to use for training. Must be a model in the festive package.
            params: dict
                The parameters to pass to the model.
            lr: float
                The learning rate for training.
            epochs: int
                The number of epochs to train for.
            batch_size: int
                The number of timepoints to batch for training.
            max_step_per_epoch: int
                The maximum number of steps to train for in each epoch. Defaults to no limit.
            criterion: str
                The name of the loss function to use for training. Must be a torch loss function or a custom function defined in the sim package.
            criterion_params: dict
                The parameters to pass to the loss function.
            optimizer: str
                The name of the optimizer to use for training. Must be a torch optimizer.
            optimizer_params: dict
                The parameters to pass to the optimizer.
            regularizers: list
                A list of regularizers to apply to the model.
                Each regularizer should be a dictionary with the name of the regularizer as the key and the parameters as the value.
                Currently Implemented:
                    - "TikonovRegularizer"
                    - "LaplacianRegularizer"
                    - "SphericalHarmonicRegularizer"
        """

        # build model
        mdl = cfg.target(
            input_width=self.nfeatures,
            n_coil_in=self.NcSrc,
            n_coil_out=self.NcTar,
            n_src=self.Nsrc,
            device=self.device,
            **cfg.params,
        )
        assert isinstance(mdl, FestiveModel), f"Expected FestiveModel, got {type(mdl)}"

        mdl = mdl.to(self.device)
        optimizer_params = dict(cfg.optimizer_params, lr=cfg.lr)
        if cfg.kernel_initialization not in ("none", "clustered"):
            raise ValueError(f"Unknown kernel initialization: {cfg.kernel_initialization}")
        if cfg.kernel_initialization != "none" and cfg.init_kernel_weights is not None:
            raise ValueError("Choose clustered or explicit kernel initialization, not both")

        # src vecs
        if self.src_vecs.shape[0] == 1:
            src_vecs = self.src_vecs
        else:
            src_vecs = rearrange(
                self.src_vecs[None,].repeat(self.B, 1, 1, 1), "B Ntrain Nsrc d -> (B Ntrain) Nsrc d"
            )

        # TODO: support initialize kernels.
        if cfg.init_kernel_weights is not None:
            logger.error("Init Kernel weights needs to be tested again...")
            if cfg.init_kernel_weights["mode"] == "sh":
                logger.info(f"Initializing Festive model with spherical harmonic kernels.")
                init_kernels = self._form_spherical_harmonic_kernels(
                    **cfg.init_kernel_weights["params"]
                )
                # TODO: verify these kernels look like phase maps
                mdl.initialize_kernels(init_kernels, freeze=cfg.init_kernel_weights["freeze"])
            else:
                raise NotImplementedError(
                    f"Initialization method {cfg.init_kernel_weights} not recognized."
                )

        # initialize regularizers
        regularizers = []
        for reg_name, reg_params in cfg.regularizers.items():
            if reg_name == "TikonovRegularizer":
                logger.info("Initializing Festive training with Tikonov Regularization")
                obj = TikonovRegularizer(device=self.device, **reg_params)
            elif reg_name == "LaplacianRegularizer":
                # TODO: need to make work with slice inds. one idea is to pass `slice_inds` array in with
                # train so each training point can index the correct smap.
                # but may be slow...
                logger.info("Initializing Festive training with Laplacian Regularization")
                obj = LaplacianRegularizer(
                    self.mps[: self.NcSrc].to(self.device),
                    self.mps[: self.NcTar].to(self.device),
                    device=self.device,
                    **reg_params,
                )
            elif reg_name == "SphericalHarmonicRegularizer":
                logger.info("Initializing Festive training with SH Regularization")
                obj = SphericalHarmonicRegularizer(
                    self.mps[: self.NcSrc].to(self.device),
                    self.mps[: self.NcTar].to(self.device),
                    self.coords.to(self.device),
                    device=self.device,
                    **reg_params,
                )
            else:
                raise NotImplementedError(f"Regularizer {reg_name} not recognized.")
            regularizers.append(obj)

        if self.train_weights is not None:
            weights = rearrange(self.train_weights, "B Ntrain -> (B Ntrain)")
        else:
            weights = None

        source = rearrange(self.src_data, "B Ntrain Nsrc NcSrc -> (B Ntrain) NcSrc Nsrc")
        target = rearrange(self.tar_data, "B Ntrain NcTar -> (B Ntrain) NcTar")
        features = self.features.repeat(self.B, 1)
        initialization = None
        if cfg.kernel_initialization == "clustered":
            initialization = initialize_clustered_kernels(
                mdl, features, source, target,
                torch.ones(len(features), device=self.device) if weights is None else weights,
                self.src_vecs, self.mps,
                None if self.slice_indices is None else self.slice_indices.repeat(self.B),
            )

        # train
        loss = mdl.fit(
            # data
            src=source,
            targ=target,
            feats=features,
            # basic hyperparameters
            criterion=cfg.criterion(**cfg.criterion_params),
            optimizer=cfg.optimizer(mdl.parameters(), **optimizer_params),
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            max_step_per_epoch=cfg.max_step_per_epoch,
            num_steps=cfg.num_steps,
            log_interval=cfg.log_interval,
            # loss weighting
            weights=weights,
            # regularization stuff
            regularizers=regularizers,
            src_vecs=src_vecs,
            times=rearrange(self.times[None,].repeat(self.B, 1), "B Ntrain -> (B Ntrain)"),
            # TODO: add `slice_inds` for regularizers to work
        )

        # get kernel at timepoint
        self.mdl = mdl
        self.training_info = dict(mdl.training_info, cluster_initialization=initialization)

        self._cleanup_gpu()

        return loss

    def estimate_phase(
        self,
        features: Union[np.ndarray, torch.Tensor],
        return_decomp: Optional[bool] = False,
        verbose: Optional[bool] = False,
        kernels: Optional[torch.Tensor] = None, # for debugging with other kernel inputs
        decomp_from_last_layer: bool = True,
    ):
        """
        Estimate the phase in the image domain at a given evaulation point(s).
        NUFFTs the kernels directly to get the phase in image domain due to the field at each timepoint.

        Parameters
        ----------
        features : array
            (Nt, Npe, Nfeat) array to estimate fieldmaps for Nt points
        return_decomp : bool
            If true, returns decomp in the form U @ VH (Nt, L) x (L, *im_size)
            U are the temporal bases, and V are the spatial bases

        Returns
        -------
        if return_decomp = False:
            phase_ests : torch.Tensor
                Estimated phase at each timepoint in time array, in shape (Nt, Npe, *im_size)
            phasors : torch.Tensor
                The estimated phasors at each timepoint in time array, in shape (Nt, Npe, *im_size). For computing complex error.
        if return_decomp = True:
            (temporal_funcs, spatial_funcs) which are of shape (Nt, Npe, L), (L, *im_size)
            phasors = temporal_funcs @ spatial_funcs

        """
        t_start = perf_counter()

        self.mps = self.mps.to(self.device)
        src_mps = self.mps[: self.NcSrc].clone()
        tar_mps = self.mps[: self.NcTar].clone()

        # setups for converter
        kernel_coords = self.src_vecs[0] if self.src_vecs.shape[0] == 1 else None
        FT = FestiveTransform(src_mps, tar_mps, kernel_coords=kernel_coords, device=self.device)

        # explicit decomp into (Nt, Npe, L) x (L, *kernel_shape)
        if decomp_from_last_layer:
            # Use the last layer of the MLP model as the basis kernels
            temporal_funcs, kernel_fourier_bases = self.get_kernels_lowdim_from_last_layer(features, verbose=verbose)
        else:
            # Query GRAPPA kernels - (Nk NcIn *kernel_shape NcOut) fourier bases, (Nt Nk) temporal bases
            if kernels is None:
                kernels = self.get_kernels(
                    features, verbose=verbose
                )  # (Nt, Npe, NcIn, *kernel_shape, NcOut)

            # Decomposition on kernels
            if self.kernel_svd_thresh is not None:
                temporal_funcs, kernel_fourier_bases = spatiotemporal_decomposition(
                    kernels.to(self.device),
                    self.kernel_svd_thresh,
                    kernels.shape[2:],
                    verbose=verbose,
                    temporal_undersampling=10,
                    use_lobpcg=True,
                    matrix_name="Festive Kernels",
                )
            else:
                temporal_funcs = torch.eye(kernels.shape[0]).to(
                    self.device
                )  # TODO: not sure this is right
                kernel_fourier_bases = kernels

        Nk = kernel_fourier_bases.shape[0]

        spatial_funcs = torch.zeros((Nk, *self.im_size), dtype=torch.complex64, device=self.device)

        batch_iter, Niter = batch_iterator(Nk, self.time_batch_size, return_len=True)
        for tL, tR in tqdm(
            batch_iter, total=Niter, desc="FESTIVE Kernel Transform batch", disable=not verbose
        ):
            if self.src_vecs.shape[0] > 1:
                FT.update_kernel_coords(self.src_vecs[tL:tR])
            spatial_funcs[tL:tR] = FT(kernel_fourier_bases[tL:tR].to(self.device))

        self._cleanup_gpu()

        spatial_funcs[torch.isnan(spatial_funcs)] = 0
        spatial_funcs[torch.isinf(spatial_funcs)] = 0

        if return_decomp:
            if verbose:
                logger.info(
                    f"Evaluated L={spatial_funcs.shape[0]} imperfection decomposition in {perf_counter() - t_start} s."
                )
            return temporal_funcs, spatial_funcs

        phasors = self.expand_spatio_temporal(temporal_funcs, spatial_funcs, verbose=verbose)
        phase_ests = torch.angle(phasors)

        if verbose:
            logger.info(
                f"Evaluated Nt={phasors.shape[0]} temporal imperfections in {perf_counter() - t_start} s."
            )

        return phase_ests, phasors

    def rescale_phase_to_decomp(
        self,
        phase_ests: torch.Tensor,
        estimation_scale: float,
        unwrap: Optional[bool] = False,
        temporal_undersampling: Optional[int] = 1,
        svd_thresh: Optional[float] = None,
        verbose: Optional[bool] = False,
        im_size: Optional[Sequence[int]] = None,
        remove_singularities: Optional[bool] = True,
        return_phasemaps: Optional[bool] = True,
        return_st: Optional[bool] = False,
        unwrap_2d_only: Optional[bool] = False,
        return_downsampled: bool = False,
        # Parameters for singularity removal
        LAP_THRESH: int = 5,
        dilate_size: Optional[tuple[int]] = (7, 7),
        filter_size: Optional[tuple[int]] = (11, 11),
        GAUSS_FILT_SIGMA: Optional[float] = 1.5,
    ):
        """
        Parameters
        ----------
        phase_ests: torch.Tensor <float>
            (Nt, ..., *im_size) phase map estimates
        estimation_scale: float
            Scale to rescale phase estimates by
        unwrap: bool, optional
            If true, unwrap phase estimates
        temporal_undersampling: int, optional
            Temporal undersampling factor for phase estimation
        svd_thresh: float, optional
            Threshold for SVD compression of phase estimates. If None, will use self.kernel_svd_thresh
        verbose: bool, optional
            If true, print compute times

        Returns
        -------
        (temporal_bases, spatial_bases, phasemaps) : (torch.Tensor, torch.Tensor, torch.Tensor)
            Temporal and spatial bases for the phase estimates
            shapes (Nt, ..., L) x (L, *im_size)
            Which are included depends on return_st and return_phasemaps flags.

            If return_downsampled is True, the returned temporal values remain
            undersampled and t_full/t_rs are appended to the return tuple.
        """
        # if estimation_scale == 1 and not unwrap:
        #     raise ValueError("Estimation scale is 1, no rescaling necessary.")

        assert return_st or return_phasemaps, "Must return either spatial or phasemaps."

        if im_size is None:
            im_size = self.im_size

        if svd_thresh is None:
            svd_thresh = self.kernel_svd_thresh

        logger.info(f"Scaling phase estimates by {estimation_scale}.")

        # Preps
        A = phase_ests
        t_start = perf_counter()
        to_dev = get_totorch(A.device)
        Nt = A.shape[0]
        d = len(im_size)
        M = temporal_undersampling

        # don't undersample along batch dims
        batch_dims = A.shape[1:-d]
        batched = True
        if len(batch_dims) == 0:
            batched = False
            batch_dims = [1]
            A = A[:, None]
        B = np.prod(batch_dims)

        # move undersampling to before unwrap
        t_full = np.arange(Nt)
        t_rs = rescaling_time_indices(Nt, M)
        Nt_rs = len(t_rs)
        A_rs = A[t_rs].reshape(Nt_rs * B, *im_size).cpu()

        img_mask = ((self.mps.conj() * self.mps).abs().sum(dim=0) > 0).float()
        img_mask = img_mask[None,].expand(Nt_rs * B, *img_mask.shape)

        # optional (Spatial) unwrap
        if unwrap:
            logger.info(f"Unwrapping phase estimates.")
            t_unwrap = perf_counter()

            if unwrap_2d_only and len(im_size) == 3:
                # For multi-slice where we don't want to unwrap in z dimension
                if verbose:
                    logger.info(f"Image is 3D, but unwrapping phase estimates in 2D only.")
                    
                nt = A_rs.shape[0]
                Nslc = A_rs.shape[-1]
                for z in tqdm(range(Nslc), desc="Unwrapping in 2D over slices", disable=not verbose, leave=True):
                    A_rs_flt = A_rs[..., z].reshape(nt, -1)
                    wrap_ranges = A_rs_flt.max(dim=-1).values - A_rs_flt.min(dim=-1).values
                    unwrap_inds = torch.where(wrap_ranges > 2 * np.pi * 0.8)[0]
                    nunwrap = len(unwrap_inds)
                    if verbose: # TODO: comment out?
                        if nunwrap == 0:
                            logger.info(f"Slc {z}: No phase estimates need unwrapping!")
                        else:
                            logger.info(f"Slc {z}: Unwrapping {nunwrap}/{nt} volumes ({100  * nunwrap  / nt:.1f}%)")
                    if nunwrap > 0:
                        A_rs[unwrap_inds, ..., z] = torch_unwrap_spatial(
                            A_rs[unwrap_inds, ..., z].clone(), ndim=2, valid_mask=img_mask[unwrap_inds, :, :, z],
                            num_threads=4,
                        )

            else:
                A_rs = torch_unwrap_spatial(A_rs, ndim=len(im_size), valid_mask=img_mask)

            if verbose:
                logger.info(f"Unwrapping phase estimates took {perf_counter() - t_unwrap:.2f} s.")

        """
        Clean up Singularities
        """
        if remove_singularities:
            # logger.warning(f"Need to test singularities removal given refactor...")
            t_singular = perf_counter()
            # For 2D Multislice
            im_size_orig = im_size
            if len(im_size) == 3 and unwrap_2d_only:
                A_rs = A_rs.moveaxis(-1, -3)  # bach_dims, z, x, y
                im_size_orig = im_size
                im_size = im_size[:-1]

            logger.info(
                f"Cleaning up singularities in phase estimates with gaussian blurring at detected edges."
            )
            logger.info(f"\tLaplacian threshold: {LAP_THRESH}")
            logger.info(f"\tDilate size: {dilate_size}")
            logger.info(f"\tFilter size: {filter_size}")
            logger.info(f"\tGaussian filter sigma: {GAUSS_FILT_SIGMA}")

            # Compute Laplacian
            wt = -1 * (
                torch.linalg.norm(gen_grd(im_size, fovs=(2 * torch.pi,) * len(im_size)), dim=-1)
                ** 2
            )
            lap_kern = self.to_dev(wt)
            A_lap = A_rs.clone()
            Bds = A_rs.shape[0]
            fft_bs = 500
            for iL, iR in batch_iterator(Bds, fft_bs):
                A_lap[iL:iR] = ifft(fft(self.to_dev(A_rs[iL:iR]), im_size) * lap_kern, im_size).real.cpu()

            # remove singularities detected outside valid part of image itself
            msk = tonp(img_mask[0]).copy()
            for z in range(msk.shape[-1]):
                msk[..., z] = binary_erosion(
                    msk[..., z].astype(np.bool), structure=np.ones((3, 3)), iterations=1
                )
            msk = torch.from_numpy(msk).to(torch.float32).permute(2, 0, 1)  # Z X Y
            A_lap = A_lap * msk[None,]

            # Find where laplacian threshold exceeded
            pl = torch.abs(A_lap) > LAP_THRESH
            inds = list(torch.nonzero(pl, as_tuple=True))

            if len(inds[0]) > 0:
                logger.info(
                    f"Detected {len(inds[0])} ({len(inds[0])/ np.prod(pl.shape).item() * 100:0.4f}% vox) singularities in phase estimates."
                )
                # Dilate
                inds_shifts = []
                for i in range(dilate_size[0]):
                    for j in range(dilate_size[1]):
                        inds_shifts.append(
                            torch.stack(
                                [
                                    *inds[:-2],
                                    inds[-2] + i - dilate_size[0] // 2,
                                    inds[-1] + j - dilate_size[1] // 2,
                                ]
                            )
                        )
                inds = self.to_dev(torch.concatenate(inds_shifts, dim=1))  # Ndim x Npt
                inds = inds.unique(dim=1)
                inbound_mask = (
                    (inds[-1] >= 0)
                    & (inds[-1] < A_rs.shape[-1])
                    & (inds[-2] >= 0)
                    & (inds[-2] < A_rs.shape[-2])
                )
                inds = to_dev(inds[:, inbound_mask]).long()
                Nind = inds.shape[1]
                inds = [inds[i] for i in range(inds.shape[0])]

                # Padded A_rs
                pad = [0] * (len(A_rs.shape) * 2)
                pad[0] = filter_size[0] // 2
                pad[1] = filter_size[0] // 2
                pad[2] = filter_size[1] // 2
                pad[3] = filter_size[1] // 2
                A_rs_padded = torch.nn.functional.pad(A_rs, pad)

                # Gaussian filter
                win_coords = torch.arange(filter_size[0], dtype=torch.float) - filter_size[0] // 2
                g = torch.exp(-(win_coords**2) / (2 * GAUSS_FILT_SIGMA**2))
                g /= g.sum()
                gauss_win = g.outer(g)
                gauss_win = gauss_win.to(A_rs.device)

                # Filter
                filtered_vals = torch.zeros(Nind).to(A_rs.device)
                pbar = tqdm(
                    total=filter_size[0] * filter_size[1],
                    desc="Filtering singularities per filter patch",
                    disable=not verbose,
                    leave=False,
                )
                for i in range(filter_size[0]):
                    for j in range(filter_size[1]):
                        slc = tuple([*inds[:-2], inds[-2] + i, inds[-1] + j])
                        filtered_vals += A_rs_padded[slc] * gauss_win[i, j]
                        pbar.update(1)
                pbar.close()

                A_rs[tuple(inds)] = filtered_vals

            else:
                logger.info(f"No singularities detected in phase estimates.")

            # Re-permute
            if len(im_size_orig) == 3 and unwrap_2d_only:
                A_rs = A_rs.moveaxis(-3, -1)
                im_size = im_size_orig

            logger.info(
                f"Phase singluarity removal in phase estimates took {perf_counter() - t_singular:.2f} s."
            )

        # re-mask out extrapolated regions
        A_rs = A_rs * to_dev(img_mask).to(torch.float32).cpu()

        # rescaled exponentials
        A_rs = A_rs * estimation_scale
        phasors_rs = torch.exp(1j * A_rs)

        # ST call. NOTE: depreciated
        temporal_bases = None
        spatial_bases = None
        if return_st:
            temporal_bases, spatial_bases = spatiotemporal_decomposition(
                phasors_rs,
                svd_thresh,
                im_size,
                temporal_undersampling=1,  # since we move undersampling out of this call
                verbose=verbose,
                matrix_name="Rescaling Phase Estimates",
            )

        # restore temporal dim
        if batched:
            if return_st:
                temporal_bases = temporal_bases.reshape(Nt_rs, B, temporal_bases.shape[-1])
            if return_phasemaps:
                A_rs = A_rs.reshape(Nt_rs, B, *A_rs.shape[1:])

        # undersampling.
        phasemaps = None
        t_rs = torch.from_numpy(t_rs).cpu()
        t_full = torch.from_numpy(t_full).cpu()

        if M > 1 and not return_downsampled:
            if verbose:
                logger.info(f"Interpolating temporal bases back to full time resolution (t={Nt}, M={M})")
            undersampled_str = f"undersampled by {M} "
            if return_st:
                temporal_bases = interp1d_complex(
                    to_dev(temporal_bases), to_dev(t_rs), to_dev(t_full), dim=0, backend="torch",
                )
            if return_phasemaps:
                phasemaps = torch.zeros(A.shape, dtype=A.dtype, device=A.device)
                Npe = A_rs.shape[1]
                Nslc = A_rs.shape[-1] if d == 3 else 1
                for p in range(Npe):
                    if d == 2:
                        phasemaps = to_dev(interp1d_complex(
                            self.to_dev(A_rs[:, p]), self.to_dev(t_rs), self.to_dev(t_full), dim=0, backend="torch",
                        ))
                    else:
                        for zi, ze in batch_iterator(Nslc, 3):
                            phasemaps[:, p, ..., zi:ze] = to_dev(interp1d_complex(
                                self.to_dev(A_rs[:, p, ..., zi:ze]), self.to_dev(t_rs), self.to_dev(t_full), dim=0, backend="torch",
                            ))
                phasemaps = to_dev(phasemaps)
        else:
            undersampled_str = f"kept undersampled by {M} " if M > 1 else ""
            if return_phasemaps:
                phasemaps = to_dev(A_rs)

        logger.info(
            f"Full rescale phase call {undersampled_str}took {(perf_counter() - t_start):0.3f}s)."
        )

        if return_phasemaps and return_st:
            if return_downsampled:
                return temporal_bases, spatial_bases, phasemaps, t_full, t_rs
            else:
                return temporal_bases, spatial_bases, phasemaps
        elif return_st:
            if return_downsampled:
                return temporal_bases, spatial_bases, t_full, t_rs
            else:
                return temporal_bases, spatial_bases
        elif return_downsampled:
            return phasemaps, t_full, t_rs

        return phasemaps


    def expand_spatio_temporal(
        self,
        temporal_funcs: torch.Tensor,
        spatial_funcs: torch.Tensor,
        return_angle: Optional[bool] = False,
        verbose: Optional[bool] = True,
        max_einsum_batch: Optional[int] = 1000,
    ):
        """
        Evaluate A(r,t) e^{j phi(r,t)} = U @ VH for U temporal, VH spatial

        Parameters
        ----------
        temporal_funcs: torch.Tensor <complex>
            U matrix, shape (Nt, L)
        spatial_funcs: torch.Tensor <complex>
            VH matrix, shape (L, ...)
        return_angle: bool, optional
            If true: return phi(r,t).  Otherwise, return A(r,t) e^{j phi(r,t)}.

        max_einsum_batch: int, optional
            Max batch size to compute part of einsum in

        Returns
        ---------
        phasors: torch.Tensor <complex>
            Evaluated product, always on cpu because matrix is too large for GPU memory
            If
        """
        # evaluate all phasors
        Nt, Npe = temporal_funcs.shape[:2]

        if return_angle:
            dtype = torch.float32
            angle_op = torch.angle
        else:
            dtype = torch.complex64
            angle_op = lambda x: x

        im_size = spatial_funcs.shape[1:]
        expanded = torch.zeros((Nt, Npe, *im_size), dtype=dtype)
        spatial_funcs = self.to_dev(spatial_funcs)

        batch_iter, Niter = batch_iterator(Nt, max_einsum_batch, return_len=True)
        for tL, tR in tqdm(
            batch_iter,
            total=Niter,
            desc="Phasor spatio-temporal matrix computation",
            disable=not verbose,
        ):
            expanded[tL:tR] = angle_op(
                einsum(self.to_dev(temporal_funcs[tL:tR]), spatial_funcs, "T P L, L ... -> T P ...")
            ).cpu()

        return expanded

    def get_kernels(self, query_features: torch.Tensor, verbose=True):
        """
        Get the kernels from the model at queried features (..., Nfeat)

        Returns (..., *kernel_shape) kernels
        """
        batch_dims = query_features.shape[:-1]
        query_features = query_features.reshape(-1, query_features.shape[-1])  # B, Nfeat
        query_features = query_features.to(self.device).to(torch.float32)

        if verbose:
            logger.info(f"Querying for {query_features.shape[0]} timepoint FESTIVE Kernels.")

        self.mdl.to(self.device).eval()
        with torch.no_grad():
            kernels = self.mdl(query_features)

        kshape = kernels.shape[1:]
        kernels = kernels.reshape(*batch_dims, *kshape)
        return kernels

    def get_kernels_lowdim_from_last_layer(self, query_features: torch.Tensor, verbose=True):
        """
        Get the kernels from the last layer of the model at queried features (..., Nfeat)

        Returns (..., *kernel_shape) kernels
        """
        batch_dims = query_features.shape[:-1]
        query_features = query_features.reshape(-1, query_features.shape[-1])  # B, Nfeat
        query_features = query_features.to(self.device).to(torch.float32)

        if verbose:
            logger.info(f"Querying for {query_features.shape[0]} low-dimensional FESTIVE kernels.")
        
        self.mdl.to(self.device).eval()
        with torch.no_grad():
            temporal_features, basis_kernels = self.mdl.forward_return_lowdim_decomp(query_features)

        # only preserve inds with non-zero temporal features for efficiency
        used_feat_inds = temporal_features.abs().sum(dim=0) > 0
        if len(used_feat_inds) == 0:
            logger.warning(f"No temporal features with non-zero magnitude found. Returning all zeros.")
            return torch.zeros((*batch_dims, *basis_kernels.shape[1:])), basis_kernels

        temporal_features = temporal_features[:, used_feat_inds]
        basis_kernels = basis_kernels[used_feat_inds]

        K = basis_kernels.shape[0]
        temporal_features = temporal_features.reshape(*batch_dims, K)

        return temporal_features, basis_kernels


    def _form_spherical_harmonic_kernels(self, max_phasewraps=1, L=4, order=3, svd_to=None):
        # TODO: make work for multi-slice case.

        assert (
            self.src_vecs.shape[0] == 1
        ), "Spherical harmonic kernels initializiation only supported for single source kernel shape."

        A = max_phasewraps
        min_phase = -A * np.pi
        max_phase = A * np.pi
        d = len(self.im_size)

        # get non-zero bases
        grid = gen_grd(self.im_size)

        X, Y = grid[..., 0], grid[..., 1]
        if d == 2:
            Z = np.zeros_like(X)
            N = (order + 1) * (order + 2) // 2
            coeff_inds = np.array(SH_2D_COEFFICIENT_INDICES)[:N]
        else:
            Z = grid[..., 2]
            N = (order + 1) ** 2
            coeff_inds = np.arange(N)

        # form bases
        bases = form_spherical_bases(X, Y, Z, order=order, coeff_inds=coeff_inds)
        bases = rearrange(self.to_dev(bases), "... B -> B ...")

        # mask bases
        SHS = einsum(self.mps[: self.NcTar], self.mps[: self.NcTar].conj(), "C ..., C ... -> ...")
        bases = bases * SHS.abs()[None,]

        # normalize bases to one phase-wrap as : [-1, 1]
        bases_max = bases.reshape(bases.shape[0], -1).abs().max(dim=1).values
        bases_max[np.isclose(tonp(bases_max), 0)] = 1  # avoid division by zero
        slc = [Ellipsis] + [None] * (len(bases.shape) - 1)
        bases = bases / bases_max[slc]

        segment_scales = self.to_dev(
            torch.linspace(min_phase, max_phase, L)[None,].repeat(bases.shape[0], 1)
        )
        bases_segments = einsum(bases, segment_scales, "B ..., B L -> L B ...")
        bases_segments = rearrange(bases_segments, "L B ... -> (B L) ...")

        # form kernels from phases
        basis_phasors = torch.exp(1j * bases_segments)

        FT = FestiveTransform(
            self.mps[: self.NcSrc], self.mps[: self.NcTar], 
            kernel_coords=self.src_vecs, device=self.device,
        )

        kernels = FT.adjoint(basis_phasors)  # N, NcSrc, Nsrc, NcTar

        if svd_to is not None:
            kernels = spatiotemporal_decomposition(
                kernels,
                svd_to,
                kernels.shape[1:],
                verbose=True,
                matrix_name="Spherical Harmonic Kernels",
            )[1]

        return kernels

    def _cleanup_gpu(self):
        torch.cuda.empty_cache()
        gc.collect()
