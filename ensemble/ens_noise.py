"""Noise injector for turning the deterministic o48 GNN into a CRPS ensemble.

Anemoi's NoiseConditioning modulates conditional layer norms, which the GNN processor does not
use, so we use NoiseInjector (noise concatenated to the latent state, then a linear projection
back to num_channels). Two changes:
  * accepts (and ignores) extra kwargs the ensemble model passes (sparse_projector_num_chunks)
  * the projection starts as [I | 0]: with transfer learning from the deterministic checkpoint
    the ensemble model is initially identical to it, and the spread is grown by the CRPS loss.
"""

import torch

from anemoi.models.layers.ensemble import NoiseInjector


class IdentityNoiseInjector(NoiseInjector):
    def __init__(self, *, noise_std, noise_channels_dim, noise_mlp_hidden_dim, num_channels, layer_kernels,
                 noise_matrix=None, graph_data=None, init_noise_gain=0.0, **kwargs):
        super().__init__(noise_std=noise_std, noise_channels_dim=noise_channels_dim,
                         noise_mlp_hidden_dim=noise_mlp_hidden_dim, num_channels=num_channels,
                         layer_kernels=layer_kernels, noise_matrix=noise_matrix, graph_data=graph_data)
        with torch.no_grad():
            w = torch.zeros(num_channels, num_channels + noise_channels_dim)
            w[:, :num_channels] = torch.eye(num_channels)
            # small non-zero noise columns so the noise path receives gradient from the start
            w[:, num_channels:] = init_noise_gain * torch.randn(num_channels, noise_channels_dim) / noise_channels_dim ** 0.5
            self.projection.weight.copy_(w)
            self.projection.bias.zero_()
