"""Multi-scale SSIM (MS-SSIM), used for evaluation."""
import torch
import torch.nn.functional as F


def gaussian_window(window_size, sigma, channels, device):
    """Gaussian window of shape (channels, 1, window_size, window_size)."""
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_1d = g.unsqueeze(1)
    window_2d = window_1d @ window_1d.t()
    window = window_2d.unsqueeze(0).unsqueeze(0)
    window = window.expand(channels, 1, window_size, window_size).contiguous()
    return window


def ssim_single_scale(img1, img2, window, window_size, channels, data_range=1.0):
    """Single-scale SSIM; returns (ssim_map, cs_map, luminance_map)."""
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channels)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channels)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channels) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channels) - mu1_mu2

    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    cs_map = (2 * sigma12 + C2) / (sigma1_sq + sigma2_sq + C2)
    l_map = (2 * mu1_mu2 + C1) / (mu1_sq + mu2_sq + C1)

    ssim_map = l_map * cs_map
    return ssim_map, cs_map, l_map


def ms_ssim(img1, img2, data_range=1.0, window_size=11, sigma=1.5,
            weights=None, levels=5):
    """Multi-scale SSIM for images in [0, 1]."""
    if weights is None:
        weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
    assert len(weights) == levels

    B, C, H, W = img1.shape
    device = img1.device
    window = gaussian_window(window_size, sigma, C, device)

    min_size = window_size * (2 ** (levels - 1))
    if min(H, W) < min_size:
        levels_actual = 1
        while min(H, W) // (2 ** levels_actual) > window_size:
            levels_actual += 1
        levels = max(1, levels_actual)
        weights = weights[:levels]
        weights = [w / sum(weights) for w in weights]

    mssim = []
    mcs = []
    for i in range(levels):
        ssim_map, cs_map, _ = ssim_single_scale(
            img1, img2, window, window_size, C, data_range)
        mssim.append(ssim_map.mean())
        mcs.append(cs_map.mean())
        if i < levels - 1:
            img1 = F.avg_pool2d(img1, kernel_size=2, stride=2)
            img2 = F.avg_pool2d(img2, kernel_size=2, stride=2)

    mssim = torch.stack(mssim)
    mcs = torch.stack(mcs)

    log_mssim = (torch.log(mcs + 1e-8) * torch.tensor(weights, device=device)).sum() \
                + torch.log(mssim[-1] + 1e-8) * weights[-1]
    return torch.exp(log_mssim).item()
