import math

import torch
import torch.nn as nn


class SphericalPhysicsDecoder(nn.Module):
    def __init__(self, dataset_config, r_min=None, r_max=None):
        super().__init__()
        self.n_sub = int(dataset_config["n_sub"])
        self.n_ant = int(dataset_config["n_ant"])
        self.wavelength = float(dataset_config["wavelength"])
        self.antenna_spacing = float(dataset_config["antenna_spacing"])
        bandwidth = float(dataset_config["bandwidth"])
        freqs = (torch.arange(self.n_sub, dtype=torch.float64) - (self.n_sub - 1) / 2.0) * bandwidth / self.n_sub
        antennas = torch.arange(self.n_ant, dtype=torch.float64) * self.antenna_spacing
        self.register_buffer("freqs", freqs)
        self.register_buffer("antennas", antennas)
        self.r_min = r_min
        self.r_max = r_max

    def forward(self, params, clamp=True):
        dtype = params.dtype
        device = params.device
        freqs = self.freqs.to(device=device, dtype=dtype)
        antennas = self.antennas.to(device=device, dtype=dtype)

        theta = params[:, :, 0]
        r_raw = params[:, :, 1]
        tau = params[:, :, 2]
        beta_raw = params[:, :, 3]
        phi = params[:, :, 4]

        if clamp:
            r = r_raw
            if self.r_min is not None and self.r_max is not None:
                r = r.clamp(float(self.r_min), float(self.r_max))
            beta = beta_raw.clamp_min(0.0)
        else:
            r = r_raw
            beta = beta_raw

        direction = torch.sin(theta).unsqueeze(-1)
        radius = r.unsqueeze(-1)
        ant = antennas.view(1, 1, -1)
        distance = torch.sqrt(
            torch.clamp(radius * radius + ant * ant - 2.0 * radius * ant * direction, min=1e-18)
        )
        phase_distance = distance - radius
        steering_phase = -2.0 * math.pi / self.wavelength * phase_distance
        steering = torch.exp(1j * steering_phase) / math.sqrt(self.n_ant)

        delay_phase = -2.0 * math.pi * tau.unsqueeze(-1) * freqs.view(1, 1, -1)
        delay = torch.exp(1j * delay_phase)
        gain = beta * torch.exp(1j * phi)
        h_complex = torch.einsum("bl,bls,bla->bsa", gain, delay, steering)
        h = torch.stack((h_complex.real, h_complex.imag), dim=1)

        with torch.no_grad():
            r_clamped = (r != r_raw).float().mean().item()
            beta_clamped = (beta != beta_raw).float().mean().item()
        return h, {"r_clamp_ratio": r_clamped, "beta_clamp_ratio": beta_clamped}
