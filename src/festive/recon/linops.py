import torch
import torch.nn as nn
from dataclasses import dataclass
from einops import einsum
from typing import Optional, Tuple
from tqdm import tqdm
from math import prod

from ..utils import batch_iterator
from .nufft import default_nufft, NUFFT

@dataclass
class batching_params:
    coil_batch_size: Optional[int] = 1
    sub_batch_size: Optional[int] = 1
    field_batch_size: Optional[int] = 1
    img_batch_size: Optional[int] = 1

class linop(nn.Module):
    """
    Generic linop
    """

    def __init__(self, ishape, oshape):
        super().__init__()
        self.ishape = ishape
        self.oshape = oshape
    
    def forward(self, *args):
        raise NotImplementedError
    
    def adjoint(self, *args):
        raise NotImplementedError
    
    def normal(self, *args):
        raise NotImplementedError

    def N(self, *args):
        return self.normal(*args)

    def H(self, *args):
        return self.adjoint(*args)

class naive_matvec(linop):
    """
    Impliments the following exponential linop using naive summning:
    y(t) = sum_r x(r) e^{-j 2\pi phi(r) \cdot alpha(t)}
    """
    
    def __init__(self,
                 phis: torch.Tensor,
                 alphas: torch.Tensor,
                 mask: Optional[torch.Tensor] = None):
        """
        Args:
        -----
        phis : torch.Tensor
            The spatial phase maps, shape (B, *im_size)
        alphas : torch.Tensor
            The temporal phase coefficients, shape (B, *trj_size)
        """
        super().__init__(phis.shape[1:], alphas.shape[1:])
        B = phis.shape[0]
        assert phis.shape[0] == alphas.shape[0], "phis and alphas must have same number of bases (B)"
        self.phis = phis.reshape((B, -1))
        self.alphas = alphas.reshape((B, -1))
        self.Ntemp = self.alphas.shape[1]
        self.Nspac = self.phis.shape[1]
        self.Nspac_full = self.phis.shape[1]
        self.B = B
        self.mask = None
        if mask is not None:
            assert mask.shape == self.ishape, "support_mask must have same shape as spatial dimensions of phis"
            self.mask = mask.reshape(-1).bool() # valid voxels
            self.phis = self.phis[:, self.mask]
            self.Nspac = self.mask.sum().item()
        self.device = phis.device
        
    def forward(self, 
                x: torch.Tensor) -> torch.Tensor:
        """
        Args:
        -----
        x : torch.Tensor
            The image to be transformed, shape (N, *im_size)
        
        Returns:
        --------
        y : torch.Tensor
            The output with shape (N, *trj_size)
        """
        N = x.shape[0]
        x_flt = x.reshape((N, -1))
        if self.mask is not None:
            x_flt = x_flt[:, self.mask]
        bs = self._compute_batch_size(x.shape[0], op='forward')

        if bs is None:
            enc_mat = torch.exp(-2j * torch.pi * (self.phis.T @ self.alphas))
            return (x_flt @ enc_mat).reshape((N, *self.oshape))
        else:
            out = torch.zeros((N, self.Ntemp), dtype=x.dtype, device=x.device)
            for b1, b2 in batch_iterator(self.Nspac, bs):
                enc_mat = torch.exp(-2j * torch.pi * (self.phis[:, b1:b2].T @ self.alphas))
                out += x_flt[:, b1:b2] @ enc_mat
            return out.reshape((N, *self.oshape))
        
    def adjoint(self, 
                y: torch.Tensor) -> torch.Tensor:
        """
        Args:
        -----
        y : torch.Tensor
            The output with shape (N, *trj_size)
        
        Returns:
        --------
        x : torch.Tensor
            The image with shape (N, *im_size)
        """
        N = y.shape[0]
        y_flt = y.reshape((N, -1))
        bs = self._compute_batch_size(y.shape[0], op='adjoint')
        if bs is None:
            enc_mat = torch.exp(2j * torch.pi * (self.alphas.T @ self.phis))
            if self.mask is not None:
                 out = torch.zeros((N, self.Nspac_full), dtype=y.dtype, device=y.device)
                 out[:, self.mask] = (y_flt @ enc_mat) # (N, Nspac)
                 return out.reshape((N, *self.ishape))
            else:
                return (y_flt @ enc_mat).reshape((N, *self.ishape))
        else:
            out = torch.zeros((N, self.Nspac_full), dtype=y.dtype, device=y.device)
            for b1, b2 in batch_iterator(self.Ntemp, bs):
                enc_mat = torch.exp(2j * torch.pi * (self.alphas[:, b1:b2].T @ self.phis))
                if self.mask is not None:
                    out[:, self.mask] += y_flt[:, b1:b2] @ enc_mat
                else:
                    out += y_flt[:, b1:b2] @ enc_mat
            return out.reshape((N, *self.ishape))
    
    def normal(self, 
                x: torch.Tensor) -> torch.Tensor:
        """
        Args:
        -----
        x : torch.Tensor
            The image to be transformed, shape (N, *im_size)
        
        Returns:
        --------
        y : torch.Tensor
            The output with shape (N, *trj_size)
        """
        return self.adjoint(self.forward(x))

    def _compute_batch_size(self, B: int, op: str = 'forward'):
        # determine batching scheme based on memory constraints
        if self.device.type != 'cuda':
            return None
        
        N = self.Nspac
        T = self.Ntemp
        K = self.B
        bytes_per_real = self.phis.element_size()
        bytes_per_cplx = bytes_per_real * 2

        # Total memory usage
        def get_total_bytes(N=N, T=T, ff=1.5):
            bytes_phi   = K * N * bytes_per_real
            bytes_alpha = K * T * bytes_per_real
            bytes_x     = B * N * bytes_per_cplx
            bytes_tmp   = N * T * bytes_per_real
            bytes_E     = N * T * bytes_per_cplx
            bytes_y     = B * T * bytes_per_cplx
            total_bytes = bytes_phi + bytes_alpha + bytes_x + bytes_tmp + bytes_E + bytes_y
            total_bytes *= ff # fudge factor
            return int(total_bytes)

        # memory available
        size_computation = get_total_bytes()
        size_avail = torch.cuda.mem_get_info(self.device)[0]

        if size_computation <= size_avail:
            return None # fits in memory
        else:
            if op == 'forward':
                # batch over spatial dim
                bytes_per_batch = get_total_bytes(N=1, T=T, ff=3)
                overhead = get_total_bytes(N=0, T=T, ff=3)
                bs = int((size_avail - overhead) // (bytes_per_batch - overhead))
                return max(bs, 1)
            else:
                # batch over temporal dim
                bytes_per_batch = get_total_bytes(N=N, T=1, ff=3)
                overhead = get_total_bytes(N=N, T=0, ff=3)
                bs = int((size_avail - overhead) // (bytes_per_batch - overhead))
                return max(bs, 1)

class encoding_matrix(linop):
    """
    Linop for naive encoding matrix construction.

    When ``spatial_mask`` is provided, the encoding matrix is only built and
    applied over the non-zero mask voxels (exact match to the full operator
    when the image/mps are zero outside the mask).
    """

    def __init__(self,
                 mps: torch.Tensor,
                 phis: torch.Tensor,
                 alphas: torch.Tensor,
                 dcf: Optional[torch.Tensor] = None,
                 spatial_funcs: Optional[torch.Tensor] = None,
                 temporal_funcs: Optional[torch.Tensor] = None,
                 spatial_mask: Optional[torch.Tensor] = None,
                 temporal_batch_size: Optional[int] = None,
                 bparams: Optional[batching_params] = batching_params(),
                 verbose: Optional[bool] = False):
        """
        Initialize the expanded encoding linear operator.

        Args
        ----
        mps : torch.Tensor
            Sensitivity maps with shape (C, *im_size)
        phis : torch.Tensor
            Spatial basis functions with shape (B, *im_size)
        alphas : torch.Tensor
            Temporal basis functions with shape (B, *trj_size)
        dcf : Optional[torch.Tensor]
            Density compensation function with shape (*trj_size)
        spatial_funcs : Optional[torch.Tensor]
            Spatial basis functions with shape (L, *im_size)
        temporal_funcs : Optional[torch.Tensor]
            Temporal basis functions with shape (L, *trj_size)
        spatial_mask : Optional[torch.Tensor]
            Spatial support mask with shape (*im_size). Encoding is restricted
            to non-zero voxels (mask values are used only for support, not as
            soft weights).
        temporal_batch_size : Optional[int]
            Batch size for the temporal dimension
        bparams : Optional[batching_params]
            Batching parameters for the linear operator
        verbose : Optional[bool]
            If True prints verbose output
        """
        im_size = mps.shape[1:]
        trj_size = alphas.shape[1:]
        B = phis.shape[0]
        C = mps.shape[0]
        super().__init__(im_size, (C, *trj_size))

        # Consts
        torch_dev = alphas.device
        assert mps.device == torch_dev
        self.R_full = int(prod(im_size))

        # Default params
        if dcf is None:
            dcf = torch.ones(trj_size, dtype=torch.float32, device=torch_dev)

        # Restrict to non-zero spatial support (keeps full-FOV normalization)
        phis_flt = phis.reshape((B, -1))
        mps_flt = mps.reshape((C, -1))
        if spatial_mask is not None:
            assert spatial_mask.shape == im_size, (
                f"spatial_mask must have shape {im_size}, got {tuple(spatial_mask.shape)}"
            )
            mask_flt = spatial_mask.reshape(-1)
            mask_idx = mask_flt.nonzero(as_tuple=False).squeeze(-1)
            phis_flt = phis_flt[:, mask_idx]
            mps_flt = mps_flt[:, mask_idx]
            self.mask_idx = mask_idx
        else:
            self.mask_idx = None

        # additional spatial-temporal functions
        self.b = None
        self.h = None
        if spatial_funcs is not None:
            assert temporal_funcs is not None, "spatial_funcs and temporal_funcs must be provided together"
            assert spatial_funcs.shape[0] == temporal_funcs.shape[0], (
                f"spatial_funcs and temporal_funcs must have the same number of bases, "
                f"but got {spatial_funcs.shape[0]} and {temporal_funcs.shape[0]}"
            )
            b = spatial_funcs.reshape((spatial_funcs.shape[0], -1))
            if self.mask_idx is not None:
                b = b[:, self.mask_idx]
            self.b = b
            self.h = temporal_funcs.reshape((temporal_funcs.shape[0], -1))

        self.bparams = bparams
        self.alphas_flt = alphas.reshape((B, -1))
        self.phis_flt = phis_flt
        self.dcf_flt = dcf.flatten()
        self.mps_flt = mps_flt
        self.tbs = temporal_batch_size
        self.verbose = verbose

    def forward(self,
                img: torch.Tensor) -> torch.Tensor:
        # Consts
        T = self.alphas_flt.shape[1]
        C = self.mps_flt.shape[0]
        cbs = self.bparams.coil_batch_size
        tbs = self.tbs

        ksp = torch.zeros((C, T), dtype=torch.complex64, device=img.device)
        img_flt = img.flatten()
        if self.mask_idx is not None:
            img_flt = img_flt[self.mask_idx]
        for c1, c2 in batch_iterator(C, cbs):

            # Apply coil maps
            Sx = (self.mps_flt[c1:c2] * img_flt) # cbs R

            for t1, t2 in batch_iterator(T, tbs):

                # Grab a temporal batch
                alphas_batch = self.alphas_flt[:, t1:t2] # B tbs
                phis_batch = self.phis_flt # B R

                # Apply encoding matrix
                enc_mx = torch.exp(-2j * torch.pi * (phis_batch.T @ alphas_batch)) # R tbs

                # additional weighting
                if self.b is not None:
                    weighting = (self.b.T @ self.h[:, t1:t2]) # R tbs
                    enc_mx *= weighting

                ksp[c1:c2, t1:t2] += (Sx @ enc_mx)

        return ksp.reshape(self.oshape) / (self.R_full ** 0.5) # mimick orthogonal FFT

    def adjoint(self,
                ksp: torch.Tensor) -> torch.Tensor:
        # Consts
        R = self.phis_flt.shape[1]
        T = self.alphas_flt.shape[1]
        C = self.mps_flt.shape[0]
        cbs = self.bparams.coil_batch_size
        tbs = self.tbs

        img = torch.zeros(R, dtype=torch.complex64, device=ksp.device)
        ksp_flt = ksp.reshape((C, T))
        t_batches = list(batch_iterator(T, tbs))
        for c1, c2 in batch_iterator(C, cbs):

            for t1, t2 in tqdm(t_batches, disable=not self.verbose):

                # Grab a temporal batch
                alphas_batch = self.alphas_flt[:, t1:t2] # B tbs
                phis_batch = self.phis_flt # B R

                # Apply adjoint encoding matrix
                enc_mx = torch.exp(2j * torch.pi * (alphas_batch.T @ phis_batch)) # tbs R

                # additional weighting
                if self.b is not None:
                    weighting = (self.h[:, t1:t2].T @ self.b) # tbs R
                    enc_mx *= weighting.conj()

                coil_imgs = (ksp_flt[c1:c2, t1:t2] * self.dcf_flt[t1:t2]) @ enc_mx # cbs R

                # Apply adjoint coils
                img += (self.mps_flt[c1:c2].conj() * coil_imgs).sum(dim=0)

        if self.mask_idx is not None:
            img_full = torch.zeros(self.R_full, dtype=img.dtype, device=img.device)
            img_full[self.mask_idx] = img
            img = img_full

        return img.reshape(self.ishape) / (self.R_full ** 0.5) # mimick orthogonal FFT

    def normal(self,
               img: torch.Tensor) -> torch.Tensor:
        return self.adjoint(self.forward(img))

class sense_linop(linop):
    """
    NUFFT-based sense linop for sense models with optional imperfection modeling
    """
    
    def __init__(self,
                 trj: torch.Tensor,
                 mps: torch.Tensor,
                 dcf: Optional[torch.Tensor] = None,
                 nufft: Optional[NUFFT] = None,
                 spatial_funcs: Optional[torch.Tensor] = None,
                 temporal_funcs: Optional[torch.Tensor] = None,
                 bparams: Optional[batching_params] = batching_params()):
        """
        Parameters
        ----------
        trj : torch.tensor <float> | GPU
            The k-space trajectory with shape (*trj_size, d). 
                we assume that trj values are in [-n/2, n/2] (for nxn grid)
        mps : torch.tensor <complex> | GPU
            sensititvity maps with shape (ncoil, *im_size)
        dcf : torch.tensor <float> | GPU
            the density comp. functon with shape (*trj_size)
        nufft : NUFFT
            the nufft object, defaults to torchkbnufft
        bparams : batching_params
            contains various batch sizes
        spatial_funcs : torch.tensor <complex> | GPU
            the spatial functions for imperfection models with shape (L, *im_size)
        temporal_funcs : torch.tensor <complex> | GPU
            the temporal functions for imperfection models with shape (L, *trj_size)
        """
        im_size = mps.shape[1:]
        trj_size = trj.shape[:-1]
        ncoils = mps.shape[0]
        super().__init__(im_size, (ncoils, *trj_size))

        # Consts
        torch_dev = trj.device
        assert mps.device == torch_dev

        # Default params
        if nufft is None:
            nufft = default_nufft(im_size)
        assert isinstance(nufft, NUFFT)
        if dcf is None:
            dcf = torch.ones(trj_size, dtype=torch.float32, device=torch_dev)
        else:
            assert dcf.device == torch_dev
        if spatial_funcs is None:
            spatial_funcs = torch.ones((1,)*(len(im_size)+1), dtype=torch.complex64, device=torch_dev)
        if temporal_funcs is None:
            temporal_funcs = torch.ones((1,)*(len(trj_size)+1), dtype=torch.complex64, device=torch_dev)
        
        # Rescale and change types
        trj = nufft.rescale_trajectory(trj).type(torch.float32)
        dcf = dcf.type(torch.float32)
        mps = mps.type(torch.complex64)

        # Save
        self.im_size = im_size
        self.trj_size = trj_size
        self.trj = trj
        self.mps = mps
        self.dcf = dcf
        self.nufft = nufft
        self.bparams = bparams
        self.spatial_funcs = spatial_funcs
        self.temporal_funcs = temporal_funcs
        self.torch_dev = torch_dev

    def forward(self,
                img: torch.Tensor) -> torch.Tensor:
        """
        Forward call of this linear model.

        Parameters
        ----------
        img : torch.tensor <complex> | GPU
            the image with shape (*im_size)
        
        Returns
        ---------
        ksp : torch.tensor <complex> | GPU
            the k-space data with shape (C, *trj_size)
        """

        # Useful constants
        imperf_rank = self.spatial_funcs.shape[0]
        nc = self.mps.shape[0]
        coil_batch_size = self.bparams.coil_batch_size
        seg_batch_size = self.bparams.field_batch_size

        # Result array
        ksp = torch.zeros((nc, *self.trj_size), dtype=torch.complex64, device=self.torch_dev)

        # Batch over coils
        for c, d in batch_iterator(nc, coil_batch_size):
            mps_times_img = self.mps[c:d] * img

            # Batch over segments 
            for l1, l2 in batch_iterator(imperf_rank, seg_batch_size):

                # Apply Spatial functions
                SBx = mps_times_img[:, None, ...] * self.spatial_funcs[l1:l2]

                # NUFFT and temporal terms
                FSBx = self.nufft.forward(SBx[None,], self.trj[None, ...])[0]
                
                # Apply temporal functions
                HFSBx = (FSBx * self.temporal_funcs[l1:l2]).sum(dim=-len(self.trj_size)-1)
                
                # Append to k-space
                ksp[c:d, ...] += HFSBx

        return ksp
    
    def adjoint(self,
                ksp: torch.Tensor) -> torch.Tensor:
        """
        Adjoint call of this linear model.

        Parameters
        ----------
        ksp : torch.tensor <complex> | GPU
            the k-space data with shape (nc, *trj_size)
        
        Returns
        ---------
        img : torch.tensor <complex> | GPU
            the image with shape (*im_size)
        """

        # Useful constants
        imperf_rank = self.temporal_funcs.shape[0]
        nc = self.mps.shape[0]
        coil_batch_size = self.bparams.coil_batch_size
        seg_batch_size = self.bparams.field_batch_size

        # Result image
        img = torch.zeros(self.im_size, dtype=torch.complex64, device=self.torch_dev)
            
        # Batch over coils
        for c, d in batch_iterator(nc, coil_batch_size):
            mps = self.mps[c:d]
            ksp_weighted = ksp[c:d, ...] * self.dcf[None, ...]

            # Batch over segments
            for l1, l2 in batch_iterator(imperf_rank, seg_batch_size):
                
                # Adjoint temporal functions
                HWy = ksp_weighted[:, None, ...] * self.temporal_funcs[l1:l2].conj()
                
                # Adjoint NUFFT
                FHWy = self.nufft.adjoint(HWy[None, ...], self.trj[None, ...])[0] # C L *im_size

                # Adjoint coil maps
                SFHWy = einsum(FHWy, mps.conj(), 'nc nseg ..., nc ... -> nseg ...')

                # Adjoint spatial functions
                BSFHWy = (SFHWy * self.spatial_funcs[l1:l2].conj()).sum(dim=-len(self.im_size)-1)

                # Append to image
                img += BSFHWy

        return img
    
    def normal(self,
               img: torch.Tensor) -> torch.Tensor:
        """
        Gram/normal call of this linear model (A.H (A (x))).

        Parameters
        ----------
        img : torch.tensor <complex> | GPU
            the image with shape (*im_size)
        
        Returns
        ---------
        img_hat : torch.tensor <complex> | GPU
            the ouput image with shape (*im_size)
        """
        return self.adjoint(self.forward(img))


class sense_linop_noise_cov(linop):
    
    def __init__(self, A: linop, noise_cov: Optional[torch.Tensor]):
        """
        Args:
        -----
        noise_cov : torch.tensor
            the k-space noise covariance matrix with shape (..., nc, nc)
        **sense_args : dict
            the arguments for the sense_linop constructor
        """
        super().__init__(A.ishape, A.oshape)
        
        self.set_noise_cov(noise_cov)
        self.A = A
    
    def apply_kspace_coil_mat(self,
                              ksp: torch.Tensor,
                              ksp_coil_mat: torch.Tensor) -> torch.Tensor:
        """
        Applies a coil matrix to each point in kspace
        
        Parameters
        ----------
        ksp : torch.tensor <complex> | GPU
            the k-space data with shape (nc, *trj_size)
        ksp_coil_mat : torch.tensor <complex> | GPU
            the coil matrix with shape (*trj_size, nc, nc)
        
        Returns
        ---------
        ksp_new : torch.tensor <complex> | GPU
            the k-space data with shape (nc, *trj_size) after applying the coil matrix
        """
        ksp_new = torch.zeros_like(ksp)
        first_coil_batch = self.A.bparams.coil_batch_size
        for c1, c2 in batch_iterator(ksp.shape[0], first_coil_batch):
            second_coil_batch = ksp.shape[0]
            for d1, d2 in batch_iterator(ksp.shape[0], second_coil_batch):
                ksp_new[c1:c2] = einsum(ksp[d1:d2], ksp_coil_mat[..., c1:c2, d1:d2], 'ci ..., ... co ci -> co ...')
        # ksp_new = einsum(ksp, ksp_coil_mat, 'ci ..., ... co ci -> co ...')
        return ksp_new  
    
    def set_noise_cov(self, noise_cov: torch.Tensor):
        if noise_cov is None:
            self.inv_noise_cov = None
        else:
            self.inv_noise_cov = torch.zeros_like(noise_cov)
            for i in range(noise_cov.shape[0]):
                self.inv_noise_cov[i] = torch.linalg.inv(noise_cov[i])
            
    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return self.A.forward(img)
    
    def adjoint(self, ksp: torch.Tensor) -> torch.Tensor:
        if self.inv_noise_cov is not None:
            ksp_new = self.apply_kspace_coil_mat(ksp, self.inv_noise_cov)
        else:
            ksp_new = ksp
        return self.A.adjoint(ksp_new)
    
    def normal(self, img: torch.Tensor) -> torch.Tensor:
        return self.adjoint(self.forward(img))
