"""Wireless channels used by AMJSCC."""
import math

import numpy as np
import torch


def Power_norm(z, P=1):
    """Normalise the transmit power to P."""
    batch_size, z_dim = z.shape
    z_power = torch.sqrt(torch.sum(z ** 2, 1))
    z_M = z_power.repeat(z_dim, 1)
    return np.sqrt(P * z_dim) * z / z_M.t()


def AWGN_channel(x, snr, P=1):
    """Real AWGN channel (Eq. (3) of the paper with h = 1)."""
    batch_size, length = x.shape
    gamma = 10 ** (snr / 10.0)
    noise = torch.sqrt(P / gamma) * torch.randn(batch_size, length, device=x.device)
    return x + noise


def Fading_channel(x, snr, P=1):
    """Rayleigh fading with MMSE equalisation."""
    gamma = 10 ** (snr / 10.0)
    batch_size, feature_length = x.shape
    K = feature_length // 2

    h_I = torch.normal(0, math.sqrt(1 / 2), size=(batch_size, K)).to(x.device)
    h_R = torch.normal(0, math.sqrt(1 / 2), size=(batch_size, K)).to(x.device)
    h_com = torch.complex(h_I, h_R)
    x_com = torch.complex(x[:, 0:feature_length:2], x[:, 1:feature_length:2])
    y_com = h_com * x_com

    noise_power = P / gamma
    n_I = torch.sqrt(P / gamma) * torch.randn(batch_size, K, device=x.device)
    n_R = torch.sqrt(P / gamma) * torch.randn(batch_size, K, device=x.device)
    noise = torch.complex(n_I, n_R)

    y_add = y_com + noise
    mmse_weight = torch.conj(h_com) / (torch.abs(h_com) ** 2 + noise_power)
    y = mmse_weight * y_add

    y_out = torch.zeros(batch_size, feature_length, device=x.device)
    y_out[:, 0:feature_length:2] = y.real
    y_out[:, 1:feature_length:2] = y.imag
    return y_out


def Channel(z, snr, channel_type):
    z = Power_norm(z)
    if channel_type == 'AWGN':
        z = AWGN_channel(z, snr)
    elif channel_type == 'Fading':
        z = Fading_channel(z, snr)
    else:
        raise ValueError(f"Unknown channel type: {channel_type}")
    return z
