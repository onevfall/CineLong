"""TIGER-DnR model architecture (MIT License, Copyright (c) 2026 Kai Li)."""

import inspect

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import activations, normalizations


class BaseModel(nn.Module):
    """Minimal BaseModel without huggingface_hub mixin (loads local safetensors)."""

    def __init__(self, sample_rate, in_chan=1):
        super().__init__()
        self._sample_rate = sample_rate
        self._in_chan = in_chan


def GlobLN(nOut):
    return nn.GroupNorm(1, nOut, eps=1e-8)


class ConvNormAct(nn.Module):
    def __init__(self, nIn, nOut, kSize, stride=1, groups=1):
        super().__init__()
        padding = int((kSize - 1) / 2)
        self.conv = nn.Conv1d(nIn, nOut, kSize, stride=stride, padding=padding, bias=True, groups=groups)
        self.norm = GlobLN(nOut)
        self.act = nn.PReLU()

    def forward(self, input):
        return self.act(self.norm(self.conv(input)))


class ConvNorm(nn.Module):
    def __init__(self, nIn, nOut, kSize, stride=1, groups=1, bias=True):
        super().__init__()
        padding = int((kSize - 1) / 2)
        self.conv = nn.Conv1d(nIn, nOut, kSize, stride=stride, padding=padding, bias=bias, groups=groups)
        self.norm = GlobLN(nOut)

    def forward(self, input):
        return self.norm(self.conv(input))


class ATTConvActNorm(nn.Module):
    def __init__(
        self,
        in_chan: int = 1,
        out_chan: int = 1,
        kernel_size: int = -1,
        stride: int = 1,
        groups: int = 1,
        dilation: int = 1,
        padding: int = None,
        norm_type: str = None,
        act_type: str = None,
        n_freqs: int = -1,
        xavier_init: bool = False,
        bias: bool = True,
        is2d: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__()
        self.in_chan = in_chan
        self.out_chan = out_chan
        self.kernel_size = kernel_size
        self.stride = stride
        self.groups = groups
        self.dilation = dilation
        self.padding = (0 if stride > 1 else "same") if padding is None else padding
        self.norm_type = norm_type
        self.act_type = act_type
        self.n_freqs = n_freqs
        self.xavier_init = xavier_init
        self.bias = bias

        if kernel_size > 0:
            conv = nn.Conv2d if is2d else nn.Conv1d
            self.conv = conv(
                in_channels=self.in_chan,
                out_channels=self.out_chan,
                kernel_size=self.kernel_size,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                groups=self.groups,
                bias=self.bias,
            )
            if self.xavier_init:
                nn.init.xavier_uniform_(self.conv.weight)
        else:
            self.conv = nn.Identity()

        self.act = activations.get(self.act_type)()
        self.norm = normalizations.get(self.norm_type)(
            (self.out_chan, self.n_freqs) if self.norm_type == "LayerNormalization4D" else self.out_chan
        )

    def forward(self, x: torch.Tensor):
        return self.norm(self.act(self.conv(x)))

    def get_config(self):
        return {
            k: v
            for k, v in self.__dict__.items()
            if not k.startswith("_") and k != "training" and not inspect.ismethod(v)
        }


class DilatedConvNorm(nn.Module):
    def __init__(self, nIn, nOut, kSize, stride=1, d=1, groups=1):
        super().__init__()
        self.conv = nn.Conv1d(
            nIn,
            nOut,
            kSize,
            stride=stride,
            dilation=d,
            padding=((kSize - 1) // 2) * d,
            groups=groups,
        )
        self.norm = GlobLN(nOut)

    def forward(self, input):
        return self.norm(self.conv(input))


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_size, drop=0.1):
        super().__init__()
        self.fc1 = ConvNorm(in_features, hidden_size, 1, bias=False)
        self.dwconv = nn.Conv1d(hidden_size, hidden_size, 5, 1, 2, bias=True, groups=hidden_size)
        self.act = nn.ReLU()
        self.fc2 = ConvNorm(hidden_size, in_features, 1, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.dwconv(self.fc1(x))))
        return self.drop(self.fc2(x))


class InjectionMultiSum(nn.Module):
    def __init__(self, inp: int, oup: int, kernel: int = 1) -> None:
        super().__init__()
        groups = inp if inp == oup else 1
        self.local_embedding = ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.global_embedding = ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.global_act = ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x_l, x_g):
        _, _, T = x_l.shape
        local_feat = self.local_embedding(x_l)
        sig_act = F.interpolate(self.act(self.global_act(x_g)), size=T, mode="nearest")
        global_feat = F.interpolate(self.global_embedding(x_g), size=T, mode="nearest")
        return local_feat * sig_act + global_feat


class UConvBlock(nn.Module):
    def __init__(self, out_channels=128, in_channels=512, upsampling_depth=4, model_T=True):
        super().__init__()
        self.proj_1x1 = ConvNormAct(out_channels, in_channels, 1, stride=1, groups=1)
        self.depth = upsampling_depth
        self.spp_dw = nn.ModuleList()
        self.spp_dw.append(DilatedConvNorm(in_channels, in_channels, kSize=5, stride=1, groups=in_channels, d=1))
        for _ in range(1, upsampling_depth):
            self.spp_dw.append(DilatedConvNorm(in_channels, in_channels, kSize=5, stride=2, groups=in_channels, d=1))
        self.loc_glo_fus = nn.ModuleList([InjectionMultiSum(in_channels, in_channels) for _ in range(upsampling_depth)])
        self.res_conv = nn.Conv1d(in_channels, out_channels, 1)
        self.globalatt = Mlp(in_channels, in_channels, drop=0.1)
        self.last_layer = nn.ModuleList([InjectionMultiSum(in_channels, in_channels, 5) for _ in range(self.depth - 1)])

    def forward(self, x):
        residual = x.clone()
        output1 = self.proj_1x1(x)
        output = [self.spp_dw[0](output1)]
        for k in range(1, self.depth):
            output.append(self.spp_dw[k](output[-1]))
        global_f = torch.zeros(output[-1].shape, device=output1.device, dtype=output1.dtype)
        for fea in output:
            global_f = global_f + F.adaptive_avg_pool1d(fea, output_size=output[-1].shape[-1])
        global_f = self.globalatt(global_f)
        x_fused = [self.loc_glo_fus[idx](output[idx], global_f) for idx in range(self.depth)]
        expanded = None
        for i in range(self.depth - 2, -1, -1):
            if i == self.depth - 2:
                expanded = self.last_layer[i](x_fused[i], x_fused[i - 1])
            else:
                expanded = self.last_layer[i](x_fused[i], expanded)
        return self.res_conv(expanded) + residual


class MultiHeadSelfAttention2D(nn.Module):
    def __init__(
        self,
        in_chan: int,
        n_freqs: int,
        n_head: int = 4,
        hid_chan: int = 4,
        act_type: str = "prelu",
        norm_type: str = "LayerNormalization4D",
        dim: int = 3,
        *args,
        **kwargs,
    ):
        super().__init__()
        self.in_chan = in_chan
        self.n_freqs = n_freqs
        self.n_head = n_head
        self.hid_chan = hid_chan
        self.act_type = act_type
        self.norm_type = norm_type
        self.dim = dim
        assert self.in_chan % self.n_head == 0

        self.Queries = nn.ModuleList()
        self.Keys = nn.ModuleList()
        self.Values = nn.ModuleList()
        for _ in range(self.n_head):
            self.Queries.append(
                ATTConvActNorm(in_chan, hid_chan, kernel_size=1, act_type=act_type, norm_type=norm_type, n_freqs=n_freqs, is2d=True)
            )
            self.Keys.append(
                ATTConvActNorm(in_chan, hid_chan, kernel_size=1, act_type=act_type, norm_type=norm_type, n_freqs=n_freqs, is2d=True)
            )
            self.Values.append(
                ATTConvActNorm(
                    in_chan, in_chan // n_head, kernel_size=1, act_type=act_type, norm_type=norm_type, n_freqs=n_freqs, is2d=True
                )
            )
        self.attn_concat_proj = ATTConvActNorm(
            in_chan, in_chan, kernel_size=1, act_type=act_type, norm_type=norm_type, n_freqs=n_freqs, is2d=True
        )

    def forward(self, x: torch.Tensor):
        if self.dim == 4:
            x = x.transpose(-2, -1).contiguous()
        batch_size, _, time, freq = x.size()
        residual = x
        Q = torch.cat([q(x) for q in self.Queries], dim=0).transpose(1, 2).flatten(start_dim=2)
        K = torch.cat([k(x) for k in self.Keys], dim=0).transpose(1, 2).flatten(start_dim=2)
        V = torch.cat([v(x) for v in self.Values], dim=0).transpose(1, 2)
        old_shape = V.shape
        V = V.flatten(start_dim=2)
        emb_dim = Q.shape[-1]
        attn_mat = F.softmax(torch.matmul(Q, K.transpose(1, 2)) / (emb_dim**0.5), dim=2)
        V = torch.matmul(attn_mat, V).reshape(old_shape).transpose(1, 2)
        c_head = V.shape[1]
        x = V.view([self.n_head, batch_size, c_head, time, freq]).transpose(0, 1).contiguous()
        x = self.attn_concat_proj(x.view([batch_size, self.n_head * c_head, time, freq])) + residual
        if self.dim == 4:
            x = x.transpose(-2, -1).contiguous()
        return x


class Recurrent(nn.Module):
    def __init__(
        self,
        out_channels=128,
        in_channels=512,
        nband=8,
        upsampling_depth=3,
        n_head=4,
        att_hid_chan=4,
        kernel_size: int = 8,
        stride: int = 1,
        _iter=4,
    ):
        super().__init__()
        self.nband = nband
        self.freq_path = nn.ModuleList(
            [
                UConvBlock(out_channels, in_channels, upsampling_depth),
                MultiHeadSelfAttention2D(
                    out_channels, 1, n_head=n_head, hid_chan=att_hid_chan, act_type="prelu", norm_type="LayerNormalization4D", dim=4
                ),
                normalizations.get("LayerNormalization4D")((out_channels, 1)),
            ]
        )
        self.frame_path = nn.ModuleList(
            [
                UConvBlock(out_channels, in_channels, upsampling_depth),
                MultiHeadSelfAttention2D(
                    out_channels, 1, n_head=n_head, hid_chan=att_hid_chan, act_type="prelu", norm_type="LayerNormalization4D", dim=4
                ),
                normalizations.get("LayerNormalization4D")((out_channels, 1)),
            ]
        )
        self.iter = _iter
        self.concat_block = nn.Sequential(nn.Conv2d(out_channels, out_channels, 1, 1, groups=out_channels), nn.PReLU())

    def forward(self, x):
        B, nband, N, T = x.shape
        x = x.permute(0, 2, 1, 3).contiguous()
        mixture = x.clone()
        for i in range(self.iter):
            inp = x if i == 0 else self.concat_block(mixture + x)
            x = self.freq_time_process(inp, B, nband, N, T)
        return x.permute(0, 2, 1, 3).contiguous()

    def freq_time_process(self, x, B, nband, N, T):
        residual_1 = x.clone()
        x = x.permute(0, 3, 1, 2).contiguous()
        freq_fea = self.freq_path[0](x.view(B * T, N, nband)).view(B, T, N, nband).permute(0, 2, 1, 3).contiguous()
        freq_fea = self.freq_path[2](self.freq_path[1](freq_fea)).permute(0, 1, 3, 2).contiguous()
        x = freq_fea + residual_1
        residual_2 = x.clone()
        x2 = x.permute(0, 2, 1, 3).contiguous()
        frame_fea = self.frame_path[0](x2.view(B * nband, N, T)).view(B, nband, N, T).permute(0, 2, 1, 3).contiguous()
        frame_fea = self.frame_path[2](self.frame_path[1](frame_fea))
        return frame_fea + residual_2


class TIGER(nn.Module):
    def __init__(
        self,
        out_channels=128,
        in_channels=512,
        num_blocks=16,
        upsampling_depth=4,
        att_n_head=4,
        att_hid_chan=4,
        att_kernel_size=8,
        att_stride=1,
        win=2048,
        stride=512,
        num_sources=2,
        sample_rate=44100,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.win = win
        self.stride = stride
        self.group = self.win // 2
        self.enc_dim = self.win // 2 + 1
        self.feature_dim = out_channels
        self.num_output = num_sources
        self.eps = torch.finfo(torch.float32).eps

        bandwidth_50 = int(np.floor(50 / (sample_rate / 2.0) * self.enc_dim))
        bandwidth_100 = int(np.floor(100 / (sample_rate / 2.0) * self.enc_dim))
        bandwidth_250 = int(np.floor(250 / (sample_rate / 2.0) * self.enc_dim))
        bandwidth_500 = int(np.floor(500 / (sample_rate / 2.0) * self.enc_dim))
        bandwidth_1k = int(np.floor(1000 / (sample_rate / 2.0) * self.enc_dim))
        bandwidth_2k = int(np.floor(2000 / (sample_rate / 2.0) * self.enc_dim))
        self.band_width = (
            [bandwidth_50] * 20
            + [bandwidth_100] * 10
            + [bandwidth_250] * 8
            + [bandwidth_500] * 8
            + [bandwidth_1k] * 8
            + [bandwidth_2k] * 2
        )
        self.band_width.append(self.enc_dim - int(np.sum(self.band_width)))
        self.nband = len(self.band_width)

        self.BN = nn.ModuleList(
            [
                nn.Sequential(
                    nn.GroupNorm(1, self.band_width[i] * 2, self.eps),
                    nn.Conv1d(self.band_width[i] * 2, self.feature_dim, 1),
                )
                for i in range(self.nband)
            ]
        )
        self.separator = Recurrent(
            self.feature_dim,
            in_channels,
            self.nband,
            upsampling_depth,
            att_n_head,
            att_hid_chan,
            att_kernel_size,
            att_stride,
            num_blocks,
        )
        self.mask = nn.ModuleList(
            [
                nn.Sequential(
                    nn.PReLU(),
                    nn.Conv1d(self.feature_dim, self.band_width[i] * 4 * num_sources, 1, groups=num_sources),
                )
                for i in range(self.nband)
            ]
        )

    def forward(self, input):
        if input.ndim == 1:
            input = input.unsqueeze(0).unsqueeze(1)
        elif input.ndim == 2:
            input = input.unsqueeze(1)
        batch_size, nch, nsample = input.shape
        input = input.view(batch_size * nch, -1)

        spec = torch.stft(
            input,
            n_fft=self.win,
            hop_length=self.stride,
            window=torch.hann_window(self.win).type(input.dtype).to(input.device),
            return_complex=True,
        )
        spec_RI = torch.stack([spec.real, spec.imag], 1)
        subband_spec_RI, subband_spec = [], []
        band_idx = 0
        for bw in self.band_width:
            subband_spec_RI.append(spec_RI[:, :, band_idx : band_idx + bw].contiguous())
            subband_spec.append(spec[:, band_idx : band_idx + bw])
            band_idx += bw

        subband_feature = torch.stack(
            [self.BN[i](subband_spec_RI[i].view(batch_size * nch, self.band_width[i] * 2, -1)) for i in range(self.nband)],
            1,
        )
        sep_output = self.separator(subband_feature.view(batch_size * nch, self.nband, self.feature_dim, -1)).view(
            batch_size * nch, self.nband, self.feature_dim, -1
        )

        sep_subband_spec = []
        for i in range(self.nband):
            this_output = self.mask[i](sep_output[:, i]).view(
                batch_size * nch, 2, 2, self.num_output, self.band_width[i], -1
            )
            this_mask = this_output[:, 0] * torch.sigmoid(this_output[:, 1])
            mr, mi = this_mask[:, 0], this_mask[:, 1]
            mr = mr - (mr.sum(1).unsqueeze(1) - 1) / self.num_output
            mi = mi - mi.sum(1).unsqueeze(1) / self.num_output
            est_r = subband_spec[i].real.unsqueeze(1) * mr - subband_spec[i].imag.unsqueeze(1) * mi
            est_i = subband_spec[i].real.unsqueeze(1) * mi + subband_spec[i].imag.unsqueeze(1) * mr
            sep_subband_spec.append(torch.complex(est_r, est_i))
        sep_subband_spec = torch.cat(sep_subband_spec, 2)

        output = torch.istft(
            sep_subband_spec.view(batch_size * nch * self.num_output, self.enc_dim, -1),
            n_fft=self.win,
            hop_length=self.stride,
            window=torch.hann_window(self.win).type(input.dtype).to(input.device),
            length=nsample,
        )
        return output.view(batch_size * nch, self.num_output, -1)


class TIGERDNR(BaseModel):
    def __init__(
        self,
        out_channels=132,
        in_channels=256,
        num_blocks=8,
        upsampling_depth=5,
        att_n_head=4,
        att_hid_chan=4,
        att_kernel_size=8,
        att_stride=1,
        win=2048,
        stride=512,
        num_sources=3,
        sample_rate=44100,
    ):
        super().__init__(sample_rate=sample_rate)
        self.sr = sample_rate
        kwargs = dict(
            out_channels=out_channels,
            in_channels=in_channels,
            num_blocks=num_blocks,
            upsampling_depth=upsampling_depth,
            att_n_head=att_n_head,
            att_hid_chan=att_hid_chan,
            att_kernel_size=att_kernel_size,
            att_stride=att_stride,
            win=win,
            stride=stride,
            num_sources=num_sources,
            sample_rate=sample_rate,
        )
        self.dialog = TIGER(**kwargs)
        self.effect = TIGER(**kwargs)
        self.music = TIGER(**kwargs)

    def wav_chunk_inference(self, model, mixture_tensor, target_length=12.0, hop_length=4.0, batch_size=1, n_tracks=3):
        batch_mixture = mixture_tensor
        batch_length = batch_mixture.shape[-1]
        session = int(self.sr * target_length)
        target = int(self.sr * target_length)
        ignore = (session - target) // 2
        hop = int(self.sr * hop_length)
        tr_ratio = target_length / hop_length

        batch_mixture_pad = batch_mixture
        if ignore > 0:
            zp = torch.zeros(batch_mixture.shape[0], batch_mixture.shape[1], ignore, dtype=batch_mixture.dtype, device=batch_mixture.device)
            batch_mixture_pad = torch.cat([zp, batch_mixture_pad, zp], -1)
        if target - hop > 0:
            hp = torch.zeros(batch_mixture.shape[0], batch_mixture.shape[1], target - hop, dtype=batch_mixture.dtype, device=batch_mixture.device)
            batch_mixture_pad = torch.cat([hp, batch_mixture_pad, hp], -1)

        skip_idx = ignore + target - hop
        zero_pad = torch.zeros(batch_mixture.shape[0], batch_mixture.shape[1], session, dtype=batch_mixture.dtype, device=batch_mixture.device)
        num_session = (batch_mixture_pad.shape[-1] - session) // hop + 2
        all_target = torch.zeros(
            batch_mixture_pad.shape[0], n_tracks, batch_mixture_pad.shape[1], batch_mixture_pad.shape[2], device=batch_mixture_pad.device
        )
        all_input, all_segment_length = [], []
        for i in range(num_session):
            seg = batch_mixture_pad[:, :, i * hop : i * hop + session]
            seg_len = seg.shape[-1]
            if seg_len < session:
                seg = torch.cat([seg, zero_pad[:, :, : session - seg_len]], -1)
            all_input.append(seg)
            all_segment_length.append(seg_len)

        all_input = torch.cat(all_input, 0)
        num_batch = (num_session + batch_size - 1) // batch_size
        for i in range(num_batch):
            inp = all_input[i * batch_size : (i + 1) * batch_size]
            with torch.no_grad():
                est = model(inp).unsqueeze(2)
            for j in range(inp.shape[0]):
                idx = i * batch_size + j
                seg_len = all_segment_length[idx]
                piece = est[j, :, :, :seg_len][:, :, ignore : ignore + target].unsqueeze(0)
                all_target[:, :, :, ignore + idx * hop : ignore + idx * hop + target] += piece

        return (all_target[:, :, :, skip_idx : skip_idx + batch_length].contiguous() / tr_ratio).squeeze(0)

    def forward(self, mixture_tensor):
        dialog = self.wav_chunk_inference(self.dialog, mixture_tensor)[2]
        effect = self.wav_chunk_inference(self.effect, mixture_tensor)[1]
        music = self.wav_chunk_inference(self.music, mixture_tensor)[0]
        return dialog, effect, music
