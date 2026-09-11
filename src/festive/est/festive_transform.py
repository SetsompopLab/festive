"""
Various transforms that are useful for moving between types of information.
All implemented in torch.
"""

from typing import Optional
import numpy as np
import torch
from einops import einsum, rearrange

from mr_util.utils import ifft

from ..recon.nufft import NUFFT, sigpy_nufft
from ..utils import grid_kernel, is_on_grid

class FestiveTransform(torch.nn.Module):
    """
    The main element of Festive, which transforms Grappa Kernels to Phasors and back.
    """

    def __init__(
        self,
        src_mps: torch.Tensor,
        tar_mps: Optional[torch.Tensor] = None,
        kernel_coords: Optional[torch.Tensor] = None,
        use_nufft: Optional[bool] = False,
        use_fft: Optional[bool] = True,
        nufft: Optional[NUFFT] = None,
        safe_divide: Optional[bool] = True,
        device: Optional[torch.device] = None,
    ):
        """
        Convert Festive fourier (GRAPPA) kernels to image-domain exponentiated phase imperfection
        maps (phasors) using coil sensitivity maps.

        Optimized for batching with different kernel coordinates.

        Parameters
        ----------
        src_mps : torch.Tensor
            Coil sensitivity maps for coils in shape (NcSrc, *im_size)
        tar_mps : torch.Tensor, optional
            Coil sensitivity maps for output coils in shape (NcTar, *im_size).
            If not provided, will use input maps as output maps.
        kernel_coords : Optional[torch.Tensor]
            Coordinates of the kernel points in the image space.
            If constant for all kernels, so provide as (B or 1, Nk, 2)
        use_nufft : bool, optional
            If true, will use NUFFT for forward/adjoint. By default false.
            Note that NUFFT is slower for small kernels (Nk < 10) compared 
            to explicit einsum operation with the phase bases.
        nufft : festive.util.fourier.NUFFT object (callable)
            Pre-instantiated NUFFT object to use if use_nufft is true.
        safe_divide : bool, optional
            If true, will ensure no tensor intermediate has Nan values, so that backprop works. By default true.
        """

        super().__init__()

        self.im_size = src_mps.shape[1:]

        if device is None:
            device = src_mps.device
        self.device = device

        if tar_mps is None:
            tar_mps = src_mps

        self.src_mps = src_mps.to(self.device)
        self.tar_mps = tar_mps.to(self.device)
        self.NcSrc = src_mps.shape[0]
        self.NcTar = tar_mps.shape[0]

        assert (
            src_mps.shape[1:] == tar_mps.shape[1:]
        ), f"Target maps shape: {tar_mps.shape} but src maps shape: {src_mps.shape}"

        # pre-computes
        self.SHS = einsum(tar_mps.conj(), tar_mps, "NcTar ..., NcTar ... -> ...")
        self.safe_divide = safe_divide
        if self.safe_divide:
            eps = 1e-5
            SHS_inv = 1 / (self.SHS + eps)
            SHS_inv[torch.isnan(SHS_inv)] = 0
            SHS_inv[torch.isinf(SHS_inv)] = 0
            SHS_inv[torch.abs(SHS_inv) >= (1 / eps)] = 0
        else:
            SHS_inv = 1 / self.SHS
        self.SHS_inv = SHS_inv

        self.nufft = nufft
        self.use_nufft = use_nufft
        if self.use_nufft and self.nufft is None:
            self.nufft = sigpy_nufft(self.im_size, width=4)
            self.nufft.beta = self.nufft.optimal_beta(torch_dev=self.device)

        self.use_fft = use_fft # allow use of FFT

        # pre-compute grid
        lins = [
            (torch.arange(self.im_size[i]) - self.im_size[i] // 2) / self.im_size[i]
            for i in range(len(self.im_size))
        ]
        self.grid = torch.stack(torch.meshgrid(*lins, indexing="ij"), -1).to(self.device)

        self.same_kernel = None
        self.use_fft = None
        self.linear_phases = None
        self.kernel_coords = None
        self.L = None

        if kernel_coords is not None:
            self.update_kernel_coords(kernel_coords)


    def update_kernel_coords(self, kernel_coords: torch.Tensor) -> None:
        """
        Update linear phases from kernel coordinates.

        kernel_coords: ([B], Nk, d)
        """
        kndim = kernel_coords.ndim
        if kndim == 2:
            kernel_coords = kernel_coords[None,]
        
        if kernel_coords.shape[0] == 1:
            self.same_kernel = True
        else:
            self.same_kernel = torch.all(torch.eq(kernel_coords, kernel_coords[0]))

        # Check if kernel coords are on grid and all the same, then we can use FFT speedup
        self._use_fft = (is_on_grid(kernel_coords) and self.same_kernel) and self.use_fft

        if not self.use_nufft:
            # build linear phases
            if self.kernel_coords is not None:
                if kernel_coords.shape == self.kernel_coords.shape and torch.all(torch.isclose(kernel_coords, self.kernel_coords)):
                    # don't need to update
                    return

            if self.same_kernel:
                kc_slc_b = 0
                grd = self.grid[None]
            else:
                kc_slc_b = slice(None)
                grd = self.grid[None,None]
            kc_slc = (kc_slc_b, slice(None)) + (None,) * len(self.im_size) + (slice(None),)
            linears = torch.sum(
                grd * kernel_coords[kc_slc].to(self.device), dim=-1
            )  # (B or 1, Nk, *im_size)

            self.linear_phases = torch.exp(1j * 2 * np.pi * linears) / np.sqrt(np.prod(self.im_size))

            # reset pre-computed cholesky decomp
            self.L = None

        self.kernel_coords = kernel_coords

    
    def forward(self, kernels: torch.Tensor) -> torch.Tensor:
        """
        Form phasors from GRAPPA kernels using coil sensitivity maps.

        Parameters
        ----------
        kernels : torch.Tensor
            GRAPPA kernels in shape (Batch, NcSrc, Nk, NcTar).

        Returns
        ---------
        phasors : torch.Tensor
            Phasors in image domain, of shape (Batch, *im_size)

        OLD WAY
        - g = FFT(G)
        - compute V vectors S_in^T g
        - Then the phasors are the Raileigh Quotient (S_in^T g S_out^H) / (S_out^H S_out)
        Code:
            ```
            G = rearrange(kernels, 'Nt NcSrc ... NcTar -> Nt NcSrc NcTar ...')
            g = fft(kerns, self.im_size).to(self.device)
            g = rearrange(g, 'Nt NcSrc NcTar Nx Ny  -> Nt NcSrc Nx Ny NcTar')
            V = einsum(src_mps, g, 'NcSrc Nx Ny, Nt NcSrc Nx Ny NcTar -> Nt Nx Ny NcTar')
            SHV = einsum(V, tar_mps.conj(), 'Nt Nx Ny NcTar, NcTar Nx Ny -> Nt Nx Ny')
            phasors = SHV / SHS
            ```

        NEW WAY (makes more mathematical sense)
        Comes from phasor as the projection scalar (Sout^H V) / (Sout^H Sout), as proj_A(B) = A * ((A^H B) / (A^H A)
        - g = iFFT(G*)
        - V = S_in^H g
        - SHGS = V^H S_out
        """

        kernels = kernels.to(self.device)
        B = kernels.shape[0]

        if self._use_fft:
            # gridded case
            G = rearrange(kernels, "B NcSrc Nk NcTar -> B NcSrc NcTar Nk")
            G = G.reshape((*G.shape[:3], -1))
            kc = self.kernel_coords[0].reshape((-1, self.kernel_coords.shape[-1])) # (Nk, d)
            G = grid_kernel(G, -1 * kc)
            g = ifft(G, self.im_size)
        elif self.use_nufft:
            # NUFFT case
            G = rearrange(kernels, "B NcSrc Nk NcTar -> B (NcSrc NcTar) Nk")
            if self.same_kernel and B > 1:
                kc = self.kernel_coords.clone().repeat_interleave(B, dim=0)
            else:
                kc = self.kernel_coords
            g = self.nufft.adjoint(G, -1 * kc)
            g = rearrange(g, "B (NcSrc NcTar) ... -> B NcSrc NcTar ...", NcSrc=self.NcSrc, NcTar=self.NcTar)
        else:
            # Default to linear phases
            if self.same_kernel:
                # reduce memory
                einsum_str = "B NcSrc Nk NcTar, Nk ... -> B NcSrc NcTar ..."
            else:
                einsum_str = "B NcSrc Nk NcTar, B Nk ... -> B NcSrc NcTar ..."

            g = einsum(kernels, self.linear_phases.conj(), einsum_str)

        # coil combine
        V = einsum(self.src_mps, g, "NcSrc ..., B NcSrc NcTar ... -> B NcTar ...")
        SHGS = einsum(V, self.tar_mps.conj(), "B NcTar ..., NcTar ... -> B ...")
        phasors = SHGS * self.SHS_inv[None, ...]

        return phasors


    def adjoint(self, phasors: torch.Tensor) -> torch.Tensor:
        """
        Form GRAPPA kernels from phasors using coil sensitivity maps.

        Parameters
        ----------
        phasors : torch.Tensor
            Phasors in image domain, of shape (Batch, *im_size)

        Returns
        ---------
        kernels : torch.Tensor
            GRAPPA kernels in shape (Batch, NcSrc, Nk, NcTar).
        """

        assert (
            phasors.shape[1:] == self.im_size
        ), f"Input phasors have shape: {phasors.shape} but transform has image shape: {self.im_size}"
        B = phasors.shape[0]
        
        phasors = phasors.to(self.device)

        # coil un-combine
        SHGS = einsum(phasors, self.SHS, "B ..., ... -> B ...")
        V = einsum(self.tar_mps, SHGS, "NcTar ..., B ... -> B NcTar ...")
        g = einsum(self.src_mps.conj(), V, "NcSrc ..., B NcTar ... -> B NcSrc NcTar ...")

        # NUFFT
        if self.use_nufft:
            g = rearrange(g, "B NcSrc NcTar ... -> B (NcSrc NcTar) ...")
            if self.same_kernel and B > 1:
                kc = self.kernel_coords.clone().repeat_interleave(B, dim=0)
            else:
                kc = self.kernel_coords
            G = self.nufft.forward(g, -1 * kc)
            G = rearrange(G, "B (NcSrc NcTar) ... -> B NcSrc NcTar ...", NcSrc=self.NcSrc, NcTar=self.NcTar)
        else:
            assert self.linear_phases is not None, "Need to provide kernel_coords as input or call `update_kernel_coords()`"
            if self.same_kernel:
                einsum_str = "B NcSrc NcTar ..., Nk ... -> B NcSrc NcTar Nk"
            else:
                einsum_str = "B NcSrc NcTar ..., B Nk ... -> B NcSrc NcTar Nk"
            G = einsum(g, self.linear_phases, einsum_str)

        # proper ordering
        kernels = rearrange(G, "B NcSrc NcTar Nk -> B NcSrc Nk NcTar")

        return kernels


    def lin_solve(self, phasors: torch.Tensor, tik: float = 1e-4) -> torch.Tensor:
        """
        Given phasors, solve for the optimal GRAPPA kernels consistent
        with that phase.

        Parameters
        ----------
        phasors : torch.Tensor
            Phasors in image domain, of shape (Batch, *im_size)

        Returns
        ---------
        kernels : torch.Tensor
            GRAPPA kernels in shape (Batch, NcSrc, Nk, NcTar).
        """

        # Build A
        if self.same_kernel:
            A = self.src_mps[:, None] * self.linear_phases.conj()[None, :] # (C, K, *im_size)
            A = A[None,] # (1, C, K, *im_size)
        else:
            A = self.src_mps[None, :, None] * self.linear_phases.conj()[:, None, :] # (B, C, K, *im_size)
        Bs, C, K = A.shape[:3]
        A = A.reshape(Bs, C * K, -1).mT # (B, (CxK), R)

        # Compute AHA
        if self.L is not None:
            L = self.L
        else:
            AHA = A.mH @ A # (B, (CxK), (CxK))

            # Regularize AHA
            if tik > 0:
                max_eigs = self._max_eig(AHA)
                AHA += tik * torch.eye(AHA.shape[-1], device=AHA.device)[None,] * max_eigs
            
            # cholesky decomp
            L = torch.linalg.cholesky(AHA)

            if self.same_kernel:
                assert Bs == 1, "Batch size must be 1 for same kernel"
                L = L.repeat_interleave(Bs, dim=0)

            self.L = L

        """
        Compute AHb
        """
        B = phasors.shape[0]
        b = (self.tar_mps[None, :] * phasors[:, None]) # (B, Ctar, *im_size)
        Ctar = b.shape[1]
        b = b.reshape(B, Ctar, -1).mT # (B, R, Ctar)
        AHb = A.mH @ b # (B, (CxK), Ctar)
        
        """
        Solve Cholesky system
        """
        G = torch.cholesky_solve(AHb, L)
        return G.reshape(B, C, K, Ctar)


    def _max_eig(self, AHA: torch.Tensor, num_iter: int = 15) -> torch.Tensor:
        """
        Compute the maximum eigenvalue of a matrix.
        """
        eigen_vec = torch.ones((*AHA.shape[:-1], 1), device=AHA.device, dtype=AHA.dtype)
        assert num_iter > 0

        for _ in range(num_iter):
            eigen_vec = AHA @ eigen_vec
            eigen_val = torch.linalg.norm(eigen_vec, axis=-2, keepdims=True)
            eigen_vec = eigen_vec / eigen_val

        return eigen_val
