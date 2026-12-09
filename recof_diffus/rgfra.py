"""
Reliability-Guided Frequency Refinement Adapter (RG-FRA), Section 3.3.
"""

import torch as th
import torch.nn as nn
import torch.nn.functional as F

try:
    from pytorch_wavelets import DWTForward
except ImportError:
    DWTForward = None

from guided_diffusion.nn import conv_nd, normalization, zero_module


class HaarBandFeatureMapper(nn.Module):
    """
    Haar-band feature mapping module for diffusion U-Net features.

    It uses a compact wavelet-band decomposition:
        - Haar DWT decomposition
        - low-frequency feature mapping
        - high-frequency HL/LH/HH fusion and mapping

    Input:
        x: [B,C,H,W]

    Output:
        low_up:  [B,C,H,W]
        high_up: [B,C,H,W]
    """

    def __init__(self, channels):
        super().__init__()
        self.channels = channels

        if DWTForward is not None:
            self.wt = DWTForward(J=1, mode="zero", wave="haar")
        else:
            self.wt = None

        self.low_map = nn.Sequential(
            conv_nd(2, channels, channels, 1),
            normalization(channels),
            nn.SiLU(),
            conv_nd(2, channels, channels, 1),
            normalization(channels),
            nn.SiLU(),
        )

        self.high_map = nn.Sequential(
            conv_nd(2, channels * 3, channels, 1),
            normalization(channels),
            nn.SiLU(),
            conv_nd(2, channels, channels, 1),
            normalization(channels),
            nn.SiLU(),
        )

    def manual_haar(self, x):
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]

        ll = (x00 + x01 + x10 + x11) * 0.5
        hl = (x00 - x01 + x10 - x11) * 0.5
        lh = (x00 + x01 - x10 - x11) * 0.5
        hh = (x00 - x01 - x10 + x11) * 0.5

        high = th.cat([hl, lh, hh], dim=1)
        return ll, high

    def forward(self, x):
        B, C, H, W = x.shape

        if H % 2 != 0 or W % 2 != 0:
            return x, th.zeros_like(x)

        if self.wt is not None:
            # DWTForward expects float32 more safely.
            x_float = x.float()
            yL, yH = self.wt(x_float)

            # yH[0]: [B,C,3,H/2,W/2]
            y_HL = yH[0][:, :, 0, :, :]
            y_LH = yH[0][:, :, 1, :, :]
            y_HH = yH[0][:, :, 2, :, :]

            low = yL.type(x.dtype)
            high = th.cat([y_HL, y_LH, y_HH], dim=1).type(x.dtype)
        else:
            low, high = self.manual_haar(x)

        low = self.low_map(low)
        high = self.high_map(high)

        low_up = F.interpolate(low, size=(H, W), mode="nearest")
        high_up = F.interpolate(high, size=(H, W), mode="nearest")

        return low_up, high_up


class ReliabilityGuidedFrequencyRefinement(nn.Module):
    """
    Reliability-Guided Frequency Refinement Adapter (RG-FRA), Section 3.3.

    - Haar band mapping: L(h) and H(h) from HaarBandFeatureMapper.
    - Mask-conditioned dual gates: C = E_R(R), g_H = sigmoid(K_H(C)),
      g_L = sigmoid(K_L(C)), where R is the nearest-neighbor resized mask.
    - Band modulation (Eq. 4): B = (1 + g_H) * H(h) + (1/2 + 1/4 g_L) * L(h).
    - Residual fusion (Eq. 5): h + F_0([B, C, J]) with J = Local(h) and a
      zero-initialized output projection, so the adapter is the identity at
      initialization.

    The gates depend only on the mask, not on image intensity.
    """

    def __init__(self, channels, max_spatial_size=64):
        super().__init__()
        self.max_spatial_size = max_spatial_size
        self.band_mapper = HaarBandFeatureMapper(channels)

        # E_R: 3x3 convolution, normalization, and SiLU on the 1-channel mask.
        self.reliability_encoder = nn.Sequential(
            conv_nd(2, 1, channels, 3, padding=1),
            normalization(channels),
            nn.SiLU(),
        )

        self.high_gate = nn.Sequential(
            conv_nd(2, channels, channels, 1),
            nn.Sigmoid(),
        )

        self.low_gate = nn.Sequential(
            conv_nd(2, channels, channels, 1),
            nn.Sigmoid(),
        )

        self.local_refine = nn.Sequential(
            conv_nd(2, channels, channels, 3, padding=1, groups=channels),
            normalization(channels),
            nn.SiLU(),
            conv_nd(2, channels, channels, 1),
            normalization(channels),
            nn.SiLU(),
        )

        self.final = nn.Sequential(
            conv_nd(2, channels * 3, channels, 1),
            normalization(channels),
            nn.SiLU(),
            zero_module(conv_nd(2, channels, channels, 1)),
        )

    def forward(self, h, reliability_maps=None):
        _, _, H, W = h.shape
        if max(H, W) > self.max_spatial_size:
            return h
        if H % 2 != 0 or W % 2 != 0:
            return h

        low_feat, high_feat = self.band_mapper(h)

        if reliability_maps is not None:
            reliability_maps = reliability_maps.type(h.dtype)
            reliability_maps = F.interpolate(reliability_maps, size=(H, W), mode="nearest")
            reliability_feat = self.reliability_encoder(reliability_maps)
            high_feat = high_feat * (1.0 + self.high_gate(reliability_feat))
            low_feat = low_feat * (1.0 + 0.5 * self.low_gate(reliability_feat))
        else:
            reliability_feat = th.zeros_like(h)

        # high_feat + 0.5 * low_feat = (1 + g_H) H(h) + (1/2 + 1/4 g_L) L(h).
        refine = self.final(
            th.cat(
                [
                    high_feat + 0.5 * low_feat,
                    reliability_feat,
                    self.local_refine(h),
                ],
                dim=1,
            )
        )
        return h + refine
