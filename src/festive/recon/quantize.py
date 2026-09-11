import torch
from typing import Optional
from fast_pytorch_kmeans import KMeans

def quantize_data(data: torch.Tensor,  
                  K: int,
                  method: Optional['str'] = 'uniform') -> torch.Tensor:
    """
    Given data of shape (..., d), finds K 'clusters' with shape (K, d)

    Args:
    -----
    data : torch.Tensor
        data to quantize with shape (..., d)
    K : int
        number of clusters/quantization centers
    method : str
        'cluster' - uses k-means to optimally find centers\n
        'uniform' - uniformly spaced bins
        'unique' - just takes unique values
    
    Returns:
    --------
    centers : torch.Tensor
        cluster/quantization centers with shape (K, d)
    idxs : torch.Tensor <int>
        indices of the closest center for each point with shape (...)
    """

    # Consts
    torch_dev = data.device
    d = data.shape[-1]
    data_flt = data.reshape((-1, d))

    # Cluster
    if method == 'cluster':
        max_iter = 1000
        mode = 'euclidean'
        verbose = 0
        # mode = 'cosine'
        if (torch_dev.index == -1) or (torch_dev.index is None):
            kmeans = KMeans(n_clusters=K,
                            max_iter=max_iter,
                            verbose=verbose,
                            mode=mode)
            idxs = kmeans.fit_predict(data_flt)
        else:
            with torch.cuda.device(torch_dev):
                kmeans = KMeans(n_clusters=K,
                                max_iter=max_iter,
                                verbose=verbose,
                                mode=mode)
                idxs = kmeans.fit_predict(data_flt)
        centers = kmeans.centroids

    # Uniformly spaced time segments
    elif method == 'uniform':
        assert d == 1, 'uniform quantization only works for 1D data'

        # Pick clusters
        centers = torch.zeros((K, d), dtype=data.dtype, device=data.device)
        lin = torch.linspace(start=data_flt[:, 0].min(), 
                             end=data_flt[:, 0].max(), 
                             steps=K + 1, 
                             device=torch_dev)
        centers[:, 0] = (lin[:-1] + lin[1:]) / 2

        # indices
        idxs = torch.zeros_like(data_flt[:, 0], dtype=torch.int)
        b = centers[0, 0]
        if K > 1:
            m = centers[1, 0] - b
        else:
            m = 1
        idxs = torch.round((data_flt[:, 0] - b) / m).type(torch.int)
        idxs = torch.clamp(idxs, 0, K - 1)

    elif method == 'unique':
        centers, idxs = torch.unique(data_flt, dim=0, return_inverse=True)
        
    idxs = idxs.reshape(data.shape[:-1])

    return centers, idxs

