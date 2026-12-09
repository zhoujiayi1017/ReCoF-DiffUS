"""
Hierarchical observation-conditioned U-Net of ReCoF-DiffUS (Section 3.2).

Building blocks (ResBlock, AttentionBlock, ...) follow openai/guided-diffusion;
UNetModel adds the observation branch with zero-initialized injection after
every encoder, bottleneck, and decoder block (Eq. 3), decoder-side condition
blocks, and nine RG-FRA modules.
"""

from abc import abstractmethod

import math

import torch as th
import torch.nn as nn
import torch.nn.functional as F

from guided_diffusion.nn import (
    checkpoint,
    conv_nd,
    linear,
    avg_pool_nd,
    zero_module,
    normalization,
    timestep_embedding,
)

from .rgfra import ReliabilityGuidedFrequencyRefinement


class TimestepBlock(nn.Module):
    """
    Any module where forward() takes timestep embeddings as a second argument.
    """

    @abstractmethod
    def forward(self, x, emb):
        """
        Apply the module to `x` given `emb` timestep embeddings.
        """


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    """
    A sequential module that passes timestep embeddings to the children that
    support it as an extra input.
    """

    def forward(self, x, emb):
        for layer in self:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            else:
                x = layer(x)
        return x


class Upsample(nn.Module):
    """
    An upsampling layer with an optional convolution.

    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 upsampling occurs in the inner-two dimensions.
    """

    def __init__(self, channels, use_conv, dims=2, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        if use_conv:
            self.conv = conv_nd(dims, self.channels, self.out_channels, 3, padding=1)

    def forward(self, x):
        assert x.shape[1] == self.channels
        if self.dims == 3:
            x = F.interpolate(
                x, (x.shape[2], x.shape[3] * 2, x.shape[4] * 2), mode="nearest"
            )
        else:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    """
    A downsampling layer with an optional convolution.

    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 downsampling occurs in the inner-two dimensions.
    """

    def __init__(self, channels, use_conv, dims=2, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        stride = 2 if dims != 3 else (1, 2, 2)
        if use_conv:
            self.op = conv_nd(
                dims, self.channels, self.out_channels, 3, stride=stride, padding=1
            )
        else:
            assert self.channels == self.out_channels
            self.op = avg_pool_nd(dims, kernel_size=stride, stride=stride)

    def forward(self, x):
        assert x.shape[1] == self.channels
        return self.op(x)


class ResBlock(TimestepBlock):
    """
    A residual block that can optionally change the number of channels.

    :param channels: the number of input channels.
    :param emb_channels: the number of timestep embedding channels.
    :param dropout: the rate of dropout.
    :param out_channels: if specified, the number of out channels.
    :param use_conv: if True and out_channels is specified, use a spatial
        convolution instead of a smaller 1x1 convolution to change the
        channels in the skip connection.
    :param dims: determines if the signal is 1D, 2D, or 3D.
    :param use_checkpoint: if True, use gradient checkpointing on this module.
    :param up: if True, use this block for upsampling.
    :param down: if True, use this block for downsampling.
    """

    def __init__(
        self,
        channels,
        emb_channels,
        dropout,
        out_channels=None,
        use_conv=False,
        use_scale_shift_norm=False,
        dims=2,
        use_checkpoint=False,
        up=False,
        down=False,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1),
        )

        self.updown = up or down

        if up:
            self.h_upd = Upsample(channels, False, dims)
            self.x_upd = Upsample(channels, False, dims)
        elif down:
            self.h_upd = Downsample(channels, False, dims)
            self.x_upd = Downsample(channels, False, dims)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            linear(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            ),
        )
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(
                conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1)
            ),
        )

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = conv_nd(
                dims, channels, self.out_channels, 3, padding=1
            )
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1)

    def forward(self, x, emb):
        """
        Apply the block to a Tensor, conditioned on a timestep embedding.

        :param x: an [N x C x ...] Tensor of features.
        :param emb: an [N x emb_channels] Tensor of timestep embeddings.
        :return: an [N x C x ...] Tensor of outputs.
        """
        return checkpoint(
            self._forward, (x, emb), self.parameters(), self.use_checkpoint
        )

    def _forward(self, x, emb):
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = th.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self.out_layers(h)
        return self.skip_connection(x) + h


class AttentionBlock(nn.Module):
    """
    An attention block that allows spatial positions to attend to each other.

    Originally ported from here, but adapted to the N-d case.
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/models/unet.py#L66.
    """

    def __init__(
        self,
        channels,
        num_heads=1,
        num_head_channels=-1,
        use_checkpoint=False,
        use_new_attention_order=False,
    ):
        super().__init__()
        self.channels = channels
        if num_head_channels == -1:
            self.num_heads = num_heads
        else:
            assert (
                channels % num_head_channels == 0
            ), f"q,k,v channels {channels} is not divisible by num_head_channels {num_head_channels}"
            self.num_heads = channels // num_head_channels
        self.use_checkpoint = use_checkpoint
        self.norm = normalization(channels)
        self.qkv = conv_nd(1, channels, channels * 3, 1)
        if use_new_attention_order:
            # split qkv before split heads
            self.attention = QKVAttention(self.num_heads)
        else:
            # split heads before split qkv
            self.attention = QKVAttentionLegacy(self.num_heads)

        self.proj_out = zero_module(conv_nd(1, channels, channels, 1))

    def forward(self, x):
        return checkpoint(self._forward, (x,), self.parameters(), True)

    def _forward(self, x):
        b, c, *spatial = x.shape
        x = x.reshape(b, c, -1)
        qkv = self.qkv(self.norm(x))
        h = self.attention(qkv)
        h = self.proj_out(h)
        return (x + h).reshape(b, c, *spatial)


class QKVAttentionLegacy(nn.Module):
    """
    A module which performs QKV attention. Matches legacy QKVAttention + input/ouput heads shaping
    """

    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv):
        """
        Apply QKV attention.

        :param qkv: an [N x (H * 3 * C) x T] tensor of Qs, Ks, and Vs.
        :return: an [N x (H * C) x T] tensor after attention.
        """
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.reshape(bs * self.n_heads, ch * 3, length).split(ch, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = th.einsum(
            "bct,bcs->bts", q * scale, k * scale
        )  # More stable with f16 than dividing afterwards
        weight = th.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = th.einsum("bts,bcs->bct", weight, v)
        return a.reshape(bs, -1, length)


class QKVAttention(nn.Module):
    """
    A module which performs QKV attention and splits in a different order.
    """

    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv):
        """
        Apply QKV attention.

        :param qkv: an [N x (3 * H * C) x T] tensor of Qs, Ks, and Vs.
        :return: an [N x (H * C) x T] tensor after attention.
        """
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.chunk(3, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = th.einsum(
            "bct,bcs->bts",
            (q * scale).view(bs * self.n_heads, ch, length),
            (k * scale).view(bs * self.n_heads, ch, length),
        )  # More stable with f16 than dividing afterwards
        weight = th.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = th.einsum("bts,bcs->bct", weight, v.reshape(bs * self.n_heads, ch, length))
        return a.reshape(bs, -1, length)


class ReliabilityConditionBlock(nn.Module):
    """
    Lightweight reliability-condition branch block.

    It carries masked-image/mask features in a separate stream, and the main
    U-Net receives them through zero-initialized projections. This preserves
    the original diffusion path at initialization while allowing dense,
    hierarchical inpainting control during training.
    """

    def __init__(self, in_channels, out_channels, dims=2, down=False, up=False):
        super().__init__()
        assert not (down and up), "condition block cannot downsample and upsample at once"

        if down:
            self.in_proj = Downsample(
                in_channels,
                use_conv=True,
                dims=dims,
                out_channels=out_channels,
            )
        elif up:
            self.in_proj = Upsample(
                in_channels,
                use_conv=True,
                dims=dims,
                out_channels=out_channels,
            )
        else:
            self.in_proj = conv_nd(
                dims,
                in_channels,
                out_channels,
                3,
                padding=1,
            )

        self.refine = nn.Sequential(
            normalization(out_channels),
            nn.SiLU(),
            conv_nd(dims, out_channels, out_channels, 3, padding=1),
            normalization(out_channels),
            nn.SiLU(),
            conv_nd(dims, out_channels, out_channels, 3, padding=1),
        )

    def forward(self, x):
        x = self.in_proj(x)
        return x + self.refine(x)


class UNetModel(nn.Module):
    """
    The full UNet model with attention and timestep embedding.

    :param in_channels: channels in the input Tensor.
    :param model_channels: base channel count for the model.
    :param out_channels: channels in the output Tensor.
    :param num_res_blocks: number of residual blocks per downsample.
    :param attention_resolutions: a collection of downsample rates at which
        attention will take place. May be a set, list, or tuple.
        For example, if this contains 4, then at 4x downsampling, attention
        will be used.
    :param dropout: the dropout probability.
    :param channel_mult: channel multiplier for each level of the UNet.
    :param conv_resample: if True, use learned convolutions for upsampling and
        downsampling.
    :param dims: determines if the signal is 1D, 2D, or 3D.
    :param num_classes: if specified (as an int), then this model will be
        class-conditional with `num_classes` classes.
    :param use_checkpoint: use gradient checkpointing to reduce memory usage.
    :param num_heads: the number of attention heads in each attention layer.
    :param num_heads_channels: if specified, ignore num_heads and instead use
                               a fixed channel width per attention head.
    :param num_heads_upsample: works with num_heads to set a different number
                               of heads for upsampling. Deprecated.
    :param use_scale_shift_norm: use a FiLM-like conditioning mechanism.
    :param resblock_updown: use residual blocks for up/downsampling.
    :param use_new_attention_order: use a different attention pattern for potentially
                                    increased efficiency.
    :param condition_injection_mode: "full" injects observation-branch features
        after every encoder, bottleneck, and decoder block (Eq. 3); "none"
        uses input concatenation only (ablation A0).
    :param middle_rgfra_type: "efficient" adds RG-FRA at the bottleneck;
        "none" disables it.
    :param decoder_rgfra_scales: downsampling factors of the decoder blocks
        that are followed by RG-FRA ("8,16,32" in the paper; "none" disables).
    """

    @staticmethod
    def _parse_decoder_rgfra_scales(scales):
        if scales is None:
            return set()
        if isinstance(scales, str):
            text = scales.strip()
            if text.lower() in {"", "none", "false", "off"}:
                return set()
            parts = [part.strip() for part in text.split(",") if part.strip()]
        else:
            parts = scales

        parsed = {int(part) for part in parts}
        if any(scale <= 0 for scale in parsed):
            raise ValueError("decoder_rgfra_scales must contain positive integers")
        return parsed

    def __init__(
        self,
        image_size,
        in_channels,
        model_channels,
        out_channels,
        num_res_blocks,
        attention_resolutions,
        dropout=0,
        channel_mult=(1, 2, 4, 8),
        conv_resample=True,
        dims=2,
        num_classes=None,
        use_checkpoint=False,
        num_heads=1,
        num_head_channels=-1,
        num_heads_upsample=-1,
        use_scale_shift_norm=False,
        resblock_updown=False,
        use_new_attention_order=False,
        condition_injection_mode="full",
        middle_rgfra_type="efficient",
        decoder_rgfra_scales="8,16,32",
    ):
        super().__init__()

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        self.image_size = image_size
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.num_classes = num_classes
        self.use_checkpoint = use_checkpoint
        self.dtype = th.float32
        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.num_heads_upsample = num_heads_upsample
        self.condition_injection_mode = str(condition_injection_mode).strip().lower()
        valid_condition_injection_modes = {"none", "full"}
        if self.condition_injection_mode not in valid_condition_injection_modes:
            valid_modes = ", ".join(sorted(valid_condition_injection_modes))
            raise ValueError(
                f"condition_injection_mode must be one of: {valid_modes}"
            )
        self.use_encoder_reliability = self.condition_injection_mode == "full"
        self.use_middle_reliability = self.condition_injection_mode == "full"
        self.use_decoder_reliability = self.condition_injection_mode == "full"
        self.middle_rgfra_type = middle_rgfra_type
        self.decoder_rgfra_scales = self._parse_decoder_rgfra_scales(
            decoder_rgfra_scales
        )
        # gamma_l in Eq. (3) is initialized to one.
        self.condition_gate_init = 1.0
        if self.middle_rgfra_type not in {"efficient", "none"}:
            raise ValueError("middle_rgfra_type must be one of: efficient, none")

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )

        if self.num_classes is not None:
            self.label_emb = nn.Embedding(num_classes, time_embed_dim)

        ch = input_ch = int(channel_mult[0] * model_channels)
        # Observation branch width: min(D_l, 64).
        control_channel_cap = 64

        # Observation (condition) branch input c_0 = [y, M]:
        # masked_image(3) + mask(1).
        reliability_ch = 4
        self.reliability_blocks = nn.ModuleList([])
        self.reliability_projs = nn.ModuleList([])
        self.reliability_gates = nn.ParameterList([])
        self.decoder_reliability_blocks = nn.ModuleList([])
        self.decoder_reliability_projs = nn.ModuleList([])
        self.decoder_reliability_gates = nn.ParameterList([])

        def add_reliability_control(out_ch, down=False):
            nonlocal reliability_ch
            control_out_ch = min(out_ch, control_channel_cap)
            self.reliability_blocks.append(
                ReliabilityConditionBlock(
                    reliability_ch,
                    control_out_ch,
                    dims=dims,
                    down=down,
                )
            )
            self.reliability_projs.append(
                zero_module(conv_nd(dims, control_out_ch, out_ch, 1))
            )
            self.reliability_gates.append(
                nn.Parameter(th.tensor(self.condition_gate_init))
            )
            reliability_ch = control_out_ch

        decoder_reliability_ch = None

        def add_decoder_reliability_control(out_ch, up=False):
            nonlocal decoder_reliability_ch
            control_out_ch = min(out_ch, control_channel_cap)
            self.decoder_reliability_blocks.append(
                ReliabilityConditionBlock(
                    decoder_reliability_ch,
                    control_out_ch,
                    dims=dims,
                    up=up,
                )
            )
            self.decoder_reliability_projs.append(
                zero_module(conv_nd(dims, control_out_ch, out_ch, 1))
            )
            self.decoder_reliability_gates.append(
                nn.Parameter(th.tensor(self.condition_gate_init))
            )
            decoder_reliability_ch = control_out_ch

        self.input_blocks = nn.ModuleList(
            [TimestepEmbedSequential(conv_nd(dims, in_channels, ch, 3, padding=1))]
        )
        if self.use_encoder_reliability:
            add_reliability_control(ch, down=False)
        self._feature_size = ch
        input_block_chans = [ch]
        ds = 1
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout,
                        out_channels=int(mult * model_channels),
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = int(mult * model_channels)
                if ds in attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads,
                            num_head_channels=num_head_channels,
                            use_new_attention_order=use_new_attention_order,
                        )
                    )
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                if self.use_encoder_reliability:
                    add_reliability_control(ch, down=False)
                self._feature_size += ch
                input_block_chans.append(ch)
            if level != len(channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            down=True,
                        )
                        if resblock_updown
                        else Downsample(
                            ch, conv_resample, dims=dims, out_channels=out_ch
                        )
                    )
                )
                ch = out_ch
                if self.use_encoder_reliability:
                    add_reliability_control(ch, down=True)
                input_block_chans.append(ch)
                ds *= 2
                self._feature_size += ch

        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
            AttentionBlock(
                ch,
                use_checkpoint=use_checkpoint,
                num_heads=num_heads,
                num_head_channels=num_head_channels,
                use_new_attention_order=use_new_attention_order,
            ),
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )
        self._feature_size += ch

        if self.use_middle_reliability:
            middle_control_ch = min(ch, control_channel_cap)
            self.middle_reliability_block = ReliabilityConditionBlock(
                reliability_ch,
                middle_control_ch,
                dims=dims,
            )
            self.middle_reliability_proj = zero_module(
                conv_nd(dims, middle_control_ch, ch, 1)
            )
            self.middle_reliability_gate = nn.Parameter(
                th.tensor(self.condition_gate_init)
            )
            reliability_ch = middle_control_ch
        else:
            self.middle_reliability_block = None
            self.middle_reliability_proj = None
            self.middle_reliability_gate = None
        if self.middle_rgfra_type == "efficient":
            self.middle_frequency_refiner = ReliabilityGuidedFrequencyRefinement(
                ch,
                max_spatial_size=32,
            )
        else:
            self.middle_frequency_refiner = None

        self.output_blocks = nn.ModuleList([])
        self.output_frequency_refiners = nn.ModuleDict()
        if self.use_decoder_reliability:
            decoder_reliability_ch = reliability_ch
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                ich = input_block_chans.pop()
                reliability_up = False
                layers = [
                    ResBlock(
                        ch + ich,
                        time_embed_dim,
                        dropout,
                        out_channels=int(model_channels * mult),
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = int(model_channels * mult)
                if ds in attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads_upsample,
                            num_head_channels=num_head_channels,
                            use_new_attention_order=use_new_attention_order,
                        )
                    )
                if level and i == num_res_blocks:
                    out_ch = ch
                    reliability_up = True
                    layers.append(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            up=True,
                        )
                        if resblock_updown
                        else Upsample(ch, conv_resample, dims=dims, out_channels=out_ch)
                    )
                    ds //= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))
                if self.use_decoder_reliability:
                    add_decoder_reliability_control(ch, up=reliability_up)
                if ds in self.decoder_rgfra_scales:
                    block_index = str(len(self.output_blocks) - 1)
                    self.output_frequency_refiners[block_index] = (
                        ReliabilityGuidedFrequencyRefinement(
                            ch,
                            max_spatial_size=64,
                        )
                    )
                self._feature_size += ch

        expected_encoder_controls = (
            len(self.input_blocks) if self.use_encoder_reliability else 0
        )
        expected_decoder_controls = (
            len(self.output_blocks) if self.use_decoder_reliability else 0
        )
        assert len(self.reliability_blocks) == expected_encoder_controls
        assert len(self.reliability_projs) == expected_encoder_controls
        assert len(self.reliability_gates) == expected_encoder_controls
        assert len(self.decoder_reliability_blocks) == expected_decoder_controls
        assert len(self.decoder_reliability_projs) == expected_decoder_controls
        assert len(self.decoder_reliability_gates) == expected_decoder_controls

        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            zero_module(conv_nd(dims, input_ch, out_channels, 3, padding=1)),
        )

    def _run_plain_module(self, module, x):
        return checkpoint(module, (x,), module.parameters(), self.use_checkpoint)

    def _run_frequency_refiner(self, module, h, reliability_maps):
        if reliability_maps is None:
            return checkpoint(
                lambda h_: module(h_, None),
                (h,),
                module.parameters(),
                self.use_checkpoint,
            )
        return checkpoint(
            lambda h_, cond_: module(h_, cond_),
            (h, reliability_maps),
            module.parameters(),
            self.use_checkpoint,
        )

    def forward(self, x, timesteps, y=None):
        """
        Apply the model to an input batch.

        :param x: an [N x 7 x H x W] Tensor [x_t(3), y(3), M(1)], where y is the
                  masked observation (withheld pixels set to -1) and M is the
                  binary observation mask (1: observed).
        :param timesteps: a 1-D batch of timesteps.
        :param y: an [N] Tensor of labels, if class-conditional.
        :return: an [N x C x ...] Tensor of outputs.
        """
        assert (y is not None) == (
            self.num_classes is not None
        ), "must specify y if and only if the model is class-conditional"

        if x.shape[1] >= 7:
            mask = x[:, 6:7]
            # Observation branch input c_0 = [y, M].
            reliability_input = (
                x[:, 3:7] if self.use_encoder_reliability else None
            )
            rgfra_is_enabled = (
                self.middle_rgfra_type != "none"
                or bool(self.decoder_rgfra_scales)
            )
            # RG-FRA gates are computed from the mask alone.
            reliability_maps = mask if rgfra_is_enabled else None
        else:
            reliability_input = None
            reliability_maps = None

        hs = []
        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))

        if self.num_classes is not None:
            assert y.shape == (x.shape[0],)
            emb = emb + self.label_emb(y)

        h = x.type(self.dtype)
        reliability_h = None if reliability_input is None else reliability_input.type(self.dtype)
        for block_index, module in enumerate(self.input_blocks):
            h = module(h, emb)
            if reliability_h is not None:
                # Eq. (3): h <- u + gamma * Z(c).
                reliability_block = self.reliability_blocks[block_index]
                reliability_proj = self.reliability_projs[block_index]
                reliability_gate = self.reliability_gates[block_index]
                reliability_h = self._run_plain_module(reliability_block, reliability_h)
                h = h + (
                    reliability_gate.to(dtype=h.dtype)
                    * reliability_proj(reliability_h).type(h.dtype)
                )
            hs.append(h)
        h = self.middle_block(h, emb)
        if self.use_middle_reliability:
            assert reliability_h is not None
            reliability_h = self._run_plain_module(self.middle_reliability_block, reliability_h)
            h = h + (
                self.middle_reliability_gate.to(dtype=h.dtype)
                * self.middle_reliability_proj(reliability_h).type(h.dtype)
            )
        if self.middle_rgfra_type != "none":
            h = self._run_frequency_refiner(
                self.middle_frequency_refiner,
                h,
                reliability_maps,
            )
        # Decoder-side condition blocks propagate observation features upward.
        decoder_reliability_h = (
            reliability_h if self.use_decoder_reliability else None
        )
        for block_index, module in enumerate(self.output_blocks):
            h = th.cat([h, hs.pop()], dim=1)
            h = module(h, emb)
            if decoder_reliability_h is not None:
                reliability_block = self.decoder_reliability_blocks[block_index]
                reliability_proj = self.decoder_reliability_projs[block_index]
                reliability_gate = self.decoder_reliability_gates[block_index]
                decoder_reliability_h = self._run_plain_module(
                    reliability_block,
                    decoder_reliability_h,
                )
                h = h + (
                    reliability_gate.to(dtype=h.dtype)
                    * reliability_proj(decoder_reliability_h).type(h.dtype)
                )
            frequency_refiner_key = str(block_index)
            if frequency_refiner_key in self.output_frequency_refiners:
                h = self._run_frequency_refiner(
                    self.output_frequency_refiners[frequency_refiner_key],
                    h,
                    reliability_maps,
                )
        h = h.type(x.dtype)
        return self.out(h)


def create_model(
    image_size=256,
    num_channels=256,
    num_res_blocks=2,
    channel_mult=(1, 1, 2, 2, 4, 4),
    attention_resolutions=(32, 16, 8),
    num_heads=4,
    num_head_channels=64,
    dropout=0.0,
    learn_sigma=True,
    use_checkpoint=False,
    condition_injection_mode="full",
    middle_rgfra_type="efficient",
    decoder_rgfra_scales="8,16,32",
):
    """
    Build the ReCoF-DiffUS denoiser with the configuration in Table 4.

    Input: [x_t(3), y(3), M(1)] (7 channels).
    Output: [x0_hat(3), nu(3)] (6 channels) when learn_sigma=True.
    """
    attention_ds = tuple(image_size // int(res) for res in attention_resolutions)
    return UNetModel(
        image_size=image_size,
        in_channels=7,
        model_channels=num_channels,
        out_channels=(6 if learn_sigma else 3),
        num_res_blocks=num_res_blocks,
        attention_resolutions=attention_ds,
        dropout=dropout,
        channel_mult=channel_mult,
        num_classes=None,
        use_checkpoint=use_checkpoint,
        num_heads=num_heads,
        num_head_channels=num_head_channels,
        num_heads_upsample=-1,
        use_scale_shift_norm=True,
        resblock_updown=True,
        use_new_attention_order=False,
        condition_injection_mode=condition_injection_mode,
        middle_rgfra_type=middle_rgfra_type,
        decoder_rgfra_scales=decoder_rgfra_scales,
    )
