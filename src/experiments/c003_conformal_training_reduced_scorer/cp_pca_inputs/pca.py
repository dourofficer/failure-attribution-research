"""Whitened PCA fitted from streamed blocks of rows.

Inputs
    blocks   an iterable of [n_i, d] arrays (any float dtype); only the fitting rows are passed to fit()
    k        the number of components kept

Outputs
    fit()         a Pca: mean [d], components [k, d] (rows, by falling variance), eigvals [k], total_var (trace
                  of the covariance) and n (rows seen)
    transform()   [n, k] float32: (x - mean) @ components.T / sqrt(eigvals); on the fitting rows every column has
                  unit variance and columns are uncorrelated
    The first j columns of a k-component transform are the j-component transform, so one file at the largest k
    serves every smaller k.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch


@dataclass
class Pca:
    mean: torch.Tensor         # [d] float64
    components: torch.Tensor   # [k, d] float64
    eigvals: torch.Tensor      # [k] float64, falling
    total_var: float
    n: int

    def explained(self, k: int) -> float:
        """Share of the fitting variance held by the first k components."""
        return float(self.eigvals[:k].sum() / self.total_var)


def fit(blocks: Iterable, k: int, device: str = "cpu", rel_floor: float = 1e-10) -> Pca:
    """Covariance in float64 from one pass over `blocks`, then its top-k eigenvectors.

    Components whose eigenvalue is below `rel_floor` times the largest are dropped (they cannot be whitened),
    so fewer than k may come back when there are few rows.
    """
    gram = total = None
    n = 0
    for block in blocks:
        x = torch.as_tensor(np.asarray(block)).to(device=device, dtype=torch.float64)
        if gram is None:
            gram = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64, device=device)
            total = torch.zeros(x.shape[1], dtype=torch.float64, device=device)
        gram += x.T @ x
        total += x.sum(0)
        n += x.shape[0]
    if n < 2:
        raise ValueError("PCA needs at least two rows")
    mean = total / n
    cov = (gram - n * torch.outer(mean, mean)) / (n - 1)
    vals, vecs = torch.linalg.eigh(cov)                 # rising
    vals, vecs = vals.flip(0), vecs.flip(1)
    keep = min(k, int((vals > rel_floor * vals[0]).sum()))
    comps = vecs[:, :keep].T.contiguous()
    # fix the sign so the result does not depend on the eigensolver: largest-magnitude entry positive
    lead = comps.gather(1, comps.abs().argmax(1, keepdim=True)).sign()
    return Pca(mean, comps * lead, vals[:keep].contiguous(), float(cov.diagonal().sum()), n)


def transform(pca: Pca, block) -> torch.Tensor:
    x = torch.as_tensor(np.asarray(block)).to(device=pca.mean.device, dtype=torch.float64)
    return (((x - pca.mean) @ pca.components.T) / pca.eigvals.sqrt()).float()
