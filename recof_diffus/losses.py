"""
Ultrasound-aware restoration objectives (Section 3.4, Eq. 6; Appendix C).

All terms use the raw clean-image prediction, the reference image, and the
observation mask; no segmentation labels are used. The total objective is
L = L_diff + sum_k lambda_k L_k, where L_diff is the improved-DDPM objective
(MSE on the x0 prediction plus the learned-variance term).
"""

import torch as th
import torch.nn.functional as F

# (lambda_hole, lambda_bdry, lambda_tex, lambda_log, lambda_sp, lambda_wav)
LOSS_WEIGHTS = {
    "hole": 1.0,
    "bdry": 0.05,
    "tex": 0.05,
    "log": 0.10,
    "sp": 0.05,
    "wav": 0.05,
}


def boundary_band(mask, radius=2):
    """Hole-side boundary band b = (1 - M) * Dilate_r(M) with a (2r+1)x(2r+1) square."""
    hole = 1.0 - mask
    if radius <= 0:
        return th.zeros_like(mask)
    k = radius * 2 + 1
    dilated_hole = F.max_pool2d(hole, kernel_size=k, stride=1, padding=radius)
    dilated_known = F.max_pool2d(mask, kernel_size=k, stride=1, padding=radius)
    band = (dilated_hole * dilated_known).clamp(0.0, 1.0)
    return band * hole


def directional_responses(x):
    """
    Channel-wise responses to kappa_1..kappa_5: the five-point Laplacian and the
    second difference (-1, 2, -1) along rows, columns, and the two diagonals
    (zero padding on full images).
    """
    c = x.shape[1]
    kernels = [
        [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],  # kappa_1: Laplacian
        [[0, 0, 0], [-1, 2, -1], [0, 0, 0]],  # kappa_2: rows
        [[0, -1, 0], [0, 2, 0], [0, -1, 0]],  # kappa_3: columns
        [[-1, 0, 0], [0, 2, 0], [0, 0, -1]],  # kappa_4: diagonal
        [[0, 0, -1], [0, 2, 0], [-1, 0, 0]],  # kappa_5: anti-diagonal
    ]
    responses = []
    for k in kernels:
        kernel = th.tensor(k, device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
        kernel = kernel.repeat(c, 1, 1, 1)
        responses.append(F.conv2d(x, kernel, padding=1, groups=c))
    return responses


def to_intensity(x, eps=1e-4):
    """I(x) = clip((x + 1) / 2, 1e-4, 1)."""
    return ((x + 1.0) * 0.5).clamp(eps, 1.0)


def local_speckle_statistics(x, window=9, eps=1e-6):
    """Local mean mu_w and coefficient of variation CV_w (w x w average pooling, stride 1)."""
    pad = window // 2
    mean = F.avg_pool2d(x, kernel_size=window, stride=1, padding=pad)
    mean_sq = F.avg_pool2d(x * x, kernel_size=window, stride=1, padding=pad)
    var = (mean_sq - mean * mean).clamp_min(0.0)
    std = th.sqrt(var + eps)
    cv = std / (mean + eps)
    return mean, cv


def haar_decompose(x):
    """One-level Haar decomposition; returns the approximation and three detail bands."""
    h_even = x.shape[-2] - (x.shape[-2] % 2)
    w_even = x.shape[-1] - (x.shape[-1] % 2)
    x = x[..., :h_even, :w_even]
    x00 = x[:, :, 0::2, 0::2]
    x01 = x[:, :, 0::2, 1::2]
    x10 = x[:, :, 1::2, 0::2]
    x11 = x[:, :, 1::2, 1::2]
    ll = (x00 + x01 + x10 + x11) * 0.5
    lh = (x00 - x01 + x10 - x11) * 0.5
    hl = (x00 + x01 - x10 - x11) * 0.5
    hh = (x00 - x01 - x10 + x11) * 0.5
    return ll, (lh, hl, hh)


def haar_detail_loss(pred, target, region, levels=2):
    """
    L_wav: region-normalized L1 on the detail bands of a two-level Haar
    decomposition, with level weights 2^(1-s). The region Q^(s) is Q after s
    rounds of 2x2 average pooling.
    """
    eps = 1e-8
    loss = pred.new_tensor(0.0)
    level_weight = 1.0
    channels = pred.shape[1]
    for _ in range(levels):
        if pred.shape[-2] < 2 or pred.shape[-1] < 2:
            break
        pred_ll, pred_high = haar_decompose(pred)
        target_ll, target_high = haar_decompose(target)
        h_even = region.shape[-2] - (region.shape[-2] % 2)
        w_even = region.shape[-1] - (region.shape[-1] % 2)
        region = F.avg_pool2d(
            region[..., :h_even, :w_even], kernel_size=2, stride=2
        ).clamp(0.0, 1.0)
        denom = region.sum() * channels * len(pred_high) + eps
        level_loss = pred.new_tensor(0.0)
        for ph, tg in zip(pred_high, target_high):
            level_loss = level_loss + (th.abs(ph - tg) * region).sum()
        loss = loss + level_weight * (level_loss / denom)
        pred, target = pred_ll, target_ll
        level_weight *= 0.5
    return loss


def ultrasound_losses(pred_x0, x0, mask, boundary_radius=2, window=9, haar_levels=2):
    """
    Six ultrasound-aware losses of Eq. (6).

    :param pred_x0: raw clean-image prediction [B, 3, H, W] in [-1, 1].
    :param x0: reference image [B, 3, H, W] in [-1, 1].
    :param mask: binary observation mask [B, 1, H, W] (1: observed).
    :return: dict with keys hole, bdry, tex, log, sp, wav.
    """
    eps = 1e-8
    hole = 1.0 - mask  # Q
    channels = pred_x0.shape[1]

    # L_hole: region-normalized L1 in the withheld region.
    hole_denom = hole.sum() * channels + eps
    loss_hole = (th.abs(pred_x0 - x0) * hole).sum() / hole_denom

    # L_bdry: kappa_1..kappa_3 responses in the hole-side boundary band.
    band = boundary_band(mask, radius=boundary_radius)
    band_denom = band.sum() * channels + eps
    pred_resp = directional_responses(pred_x0)
    target_resp = directional_responses(x0)
    loss_bdry = 0.0
    for pr, tr in zip(pred_resp[:3], target_resp[:3]):
        loss_bdry = loss_bdry + (th.abs(pr - tr) * band).sum() / band_denom
    loss_bdry = loss_bdry / 3.0

    # L_tex: kappa_1..kappa_5 responses in the withheld region.
    loss_tex = 0.0
    for pr, tr in zip(pred_resp, target_resp):
        loss_tex = loss_tex + (th.abs(pr - tr) * hole).sum() / hole_denom
    loss_tex = loss_tex / len(pred_resp)

    # L_log: log-intensity L1 in the withheld region.
    pred_i = to_intensity(pred_x0)
    target_i = to_intensity(x0)
    loss_log = (th.abs(th.log(pred_i) - th.log(target_i)) * hole).sum() / hole_denom

    # L_sp: local mean and coefficient of variation (first-order speckle statistics).
    pred_mean, pred_cv = local_speckle_statistics(pred_i, window=window)
    target_mean, target_cv = local_speckle_statistics(target_i, window=window)
    loss_sp = (
        (th.abs(pred_mean - target_mean) + 0.5 * th.abs(pred_cv - target_cv)) * hole
    ).sum() / hole_denom

    # L_wav: two-level Haar detail consistency.
    loss_wav = haar_detail_loss(pred_x0, x0, hole, levels=haar_levels)

    return {
        "hole": loss_hole,
        "bdry": loss_bdry,
        "tex": loss_tex,
        "log": loss_log,
        "sp": loss_sp,
        "wav": loss_wav,
    }


def weighted_ultrasound_loss(losses, weights=LOSS_WEIGHTS):
    """sum_k lambda_k L_k with the constant weights of Appendix C."""
    return (
        weights["hole"] * losses["hole"]
        + weights["bdry"] * losses["bdry"]
        + weights["tex"] * losses["tex"]
        + weights["log"] * losses["log"]
        + weights["sp"] * losses["sp"]
        + weights["wav"] * losses["wav"]
    )
