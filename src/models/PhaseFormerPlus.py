import math

import torch
from torch import nn


def legendre_basis(horizon, count=3):
    tau = torch.linspace(-1.0, 1.0, horizon, dtype=torch.float64)
    columns = []
    for power in range(count):
        v = tau ** power
        for u in columns:
            v = v - (v @ u) / (u @ u) * u
        columns.append(v / v.square().mean().sqrt())
    return torch.stack(columns, -1).float()


def advance_init_stream(*linear_shapes):
    for shape in linear_shapes:
        nn.Linear(*shape)


class RevIN(nn.Module):
    def __init__(self, channels, affine, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(1, 1, channels))
            self.bias = nn.Parameter(torch.zeros(1, 1, channels))

    def normalize(self, x):
        mu = x.mean(dim=1, keepdim=True)
        sigma = (x.var(dim=1, keepdim=True, unbiased=False) + self.eps).sqrt()
        x = (x - mu) / sigma
        if self.affine:
            x = x * self.weight + self.bias
        return x, mu, sigma


class Attention(nn.Module):
    def __init__(self, d_model, heads, dropout):
        super().__init__()
        self.heads = heads
        self.dropout = nn.Dropout(dropout)
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, q, k, v):
        b, lq, _ = q.shape
        lk = k.shape[1]
        q = self.query(q).view(b, lq, self.heads, -1)
        k = self.key(k).view(b, lk, self.heads, -1)
        v = self.value(v).view(b, lk, self.heads, -1)
        scores = 1.0 / math.sqrt(q.shape[-1]) * torch.einsum("blhe,bshe->bhls", q, k)
        weights = self.dropout(torch.softmax(scores, dim=-1))
        out = torch.einsum("bhls,bshd->blhd", weights, v).contiguous()
        return self.out(out.view(b, lq, -1))


class CrossPhaseRouting(nn.Module):
    def __init__(self, d_model, routers, heads, period, dropout, pos_embed, pos_dropout):
        super().__init__()
        self.router = nn.Parameter(torch.randn(routers, d_model))
        nn.init.trunc_normal_(self.router, std=0.02)
        self.pos_embedding = None
        if pos_embed:
            self.pos_embedding = nn.Parameter(torch.zeros(period, d_model))
            nn.init.trunc_normal_(self.pos_embedding, std=0.02)
            self.pos_dropout = nn.Dropout(pos_dropout)
        self.sender = Attention(d_model, heads, dropout)
        self.receiver = Attention(d_model, heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(self, z):
        b, c, p, d = z.shape
        x = z.view(b * c, p, d)
        if self.pos_embedding is not None:
            x = self.pos_dropout(x + self.pos_embedding.unsqueeze(0).expand(b * c, -1, -1))
        routers = self.router.unsqueeze(0).expand(b * c, -1, -1)
        buffer = self.sender(routers, x, x)
        x = self.norm1(x + self.dropout(self.receiver(x, buffer, buffer)))
        x = self.norm2(x + self.dropout(self.mlp(x)))
        return x.view(b, c, p, d)


class RoutingUnit(nn.Module):
    def __init__(self, cycles, d_model, routers, heads, period, dropout, pos_embed, pos_dropout, in_proj, out_proj):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(cycles, d_model), nn.LayerNorm(d_model)) if in_proj else None
        self.routing = CrossPhaseRouting(d_model, routers, heads, period, dropout, pos_embed, pos_dropout)
        self.out_proj = nn.Linear(d_model, cycles) if out_proj else None

    def forward(self, tokens, z):
        if self.in_proj is not None:
            z = z + self.in_proj(tokens)
        z = self.routing(z)
        return z, self.out_proj(z) if self.out_proj is not None else tokens


class PhaseFormerPlus(nn.Module):
    def __init__(self, configs):
        super().__init__()
        seq_len, pred_len, period = configs.seq_len, configs.pred_len, configs.period_len
        if seq_len % period or pred_len % period:
            raise ValueError("seq_len and pred_len must be multiples of the period")
        d_model, rank, basis = configs.latent_dim, configs.trend_rank, configs.trend_basis
        self.pred_len, self.period, self.basis = pred_len, period, basis
        cycles_in, cycles_out = seq_len // period, pred_len // period
        pooled = math.ceil(seq_len / 24)

        self.revin = RevIN(configs.enc_in, configs.revin_affine)
        advance_init_stream((pooled, 3), (3, pred_len))

        self.embedding = nn.Linear(cycles_in, d_model)
        self.units = nn.ModuleList(
            RoutingUnit(cycles_in, d_model, configs.phase_num_routers, configs.phase_attn_heads, period,
                        configs.phase_attn_dropout, configs.phase_use_pos_embed, configs.phase_pos_dropout,
                        in_proj=i > 0, out_proj=i < configs.phase_layers - 1)
            for i in range(configs.phase_layers))
        self.pred_dropout = nn.Dropout(configs.predictor_dropout)
        self.predictor = nn.Linear(d_model, cycles_out)

        if basis == "legendre":
            advance_init_stream((pooled, 3), (3, 3))
        if rank != 3:
            advance_init_stream((d_model, 3))
        self.trend_encoder = nn.Linear(d_model, rank)
        self.trend_decoder = nn.Linear(rank, 3 if basis == "legendre" else pred_len)
        nn.init.zeros_(self.trend_decoder.weight)
        nn.init.zeros_(self.trend_decoder.bias)
        if basis == "legendre":
            self.register_buffer("profiles", legendre_basis(pred_len), persistent=False)

        gates = 1 if configs.shared_gate else configs.enc_in
        logit = float(torch.logit(torch.tensor(configs.gate_init)))
        self.level_gate = nn.Parameter(torch.full((1, 1, gates), logit))
        self.shape_gate = nn.Parameter(torch.zeros(1, gates, 1))

    def phase_forecast(self, z):
        b, c = z.shape[:2]
        y = self.predictor(self.pred_dropout(z)).permute(0, 1, 3, 2).contiguous()
        return y.reshape(b, c, -1).permute(0, 2, 1)

    def trend_forecast(self, z0, x):
        delta = self.trend_decoder(self.trend_encoder(z0.mean(2)))
        if self.basis == "legendre":
            delta = delta @ self.profiles.T
        anchor = x[:, -self.period:, :].mean(1, keepdim=True)
        return delta.permute(0, 2, 1).contiguous() + anchor.expand(-1, self.pred_len, -1)

    def fuse(self, yp, yt):
        b, _, c = yp.shape
        level = self.level_gate.transpose(1, 2).expand(b, -1, -1)
        gate = torch.cat([level, level + self.shape_gate], -1).sigmoid()
        cycles_p = yp.reshape(b, -1, self.period, c)
        cycles_t = yt.reshape(b, -1, self.period, c)
        level_delta = cycles_t.mean(2, keepdim=True) - cycles_p.mean(2, keepdim=True)
        a_level, a_shape = gate[..., 0][:, None, None], gate[..., 1][:, None, None]
        mixed = (1 - a_shape) * cycles_p + a_shape * cycles_t + (a_level - a_shape) * level_delta
        return mixed.reshape_as(yp)

    def forward(self, x):
        x, mu, sigma = self.revin.normalize(x)
        b, _, c = x.shape
        tokens = x.permute(0, 2, 1).view(b, c, -1, self.period).permute(0, 1, 3, 2).contiguous()
        z0 = self.embedding(tokens)
        z = z0
        for unit in self.units:
            z, tokens = unit(tokens, z)
        yt = self.trend_forecast(z0, x)
        yp = self.phase_forecast(z)
        return self.fuse(yp, yt) * sigma + mu
