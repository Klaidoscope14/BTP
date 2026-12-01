"""
Station-order-independent policy for MaskablePPO (Track 2, "v6").

Instead of one input slot per station (which ties a model to one station count
and layout), every station is described by the same row of features and goes
through the SAME small network. The env must be built with
station_encoder=True (see envs/evrp_env.station_encoder_layout).

    global features ─► glob MLP ─────────────────────────────┐
    station rows ─► shared station MLP ─► embeddings ─► mean+max over real stations
                        (optional: one self-attention layer)  │
                                                              ▼
                                    trunk_pi ─► context ─► "go direct" score
                                         context + each station's embedding
                                           ─► shared head ─► that station's charge-level scores
                                    trunk_vf ─► value

Permuting the stations permutes the station scores the same way and leaves the
"go direct" score and the value unchanged (tested in tests/test_engine.py).
Padding slots (present flag 0) are ignored by pooling and attention; their
actions are always masked by the env.
"""

from __future__ import annotations

import torch as th
from torch import nn

from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy


def _mlp(sizes, act=nn.Tanh):
    layers = []
    for a, b in zip(sizes, sizes[1:]):
        layers += [nn.Linear(a, b), act()]
    return nn.Sequential(*layers)


class StationEncoderNet(nn.Module):
    """Replaces SB3's mlp_extractor. latent_pi = [context | station embeddings],
    latent_vf = value context."""

    def __init__(self, global_dim: int, row_dim: int, slots: int, encoder: str = "deepsets",
                 emb: int = 64, ctx: int = 256, heads: int = 4):
        super().__init__()
        if encoder not in ("deepsets", "attention"):
            raise ValueError("encoder must be 'deepsets' or 'attention'")
        self.global_dim, self.row_dim, self.slots = global_dim, row_dim, slots
        self.emb, self.ctx, self.encoder = emb, ctx, encoder
        self.station = _mlp([row_dim - 1, 64, emb])          # present flag is not an input
        if encoder == "attention":
            self.attn = nn.MultiheadAttention(emb, heads, batch_first=True)
            self.norm = nn.LayerNorm(emb)
        self.glob = _mlp([global_dim, ctx])
        self.trunk_pi = _mlp([ctx + 2 * emb, ctx, ctx])
        self.trunk_vf = _mlp([ctx + 2 * emb, ctx, ctx])
        self.latent_dim_pi = ctx + slots * emb
        self.latent_dim_vf = ctx

    def _encode(self, obs: th.Tensor):
        b = obs.shape[0]
        g = obs[:, :self.global_dim]
        rows = obs[:, self.global_dim:].reshape(b, self.slots, self.row_dim)
        present = rows[..., -1] > 0.5                        # (B, S)
        e = self.station(rows[..., :-1]) * present.unsqueeze(-1)
        if self.encoder == "attention":
            a, _ = self.attn(e, e, e, key_padding_mask=~present, need_weights=False)
            e = self.norm(e + a) * present.unsqueeze(-1)
        cnt = present.sum(1, keepdim=True).clamp(min=1).to(e.dtype)
        mean = e.sum(1) / cnt
        mx = e.masked_fill(~present.unsqueeze(-1), -1e9).max(1).values
        mx = th.where(present.any(1, keepdim=True), mx, th.zeros_like(mx))
        pooled = th.cat([self.glob(g), mean, mx], dim=1)
        return pooled, e

    def forward_actor(self, features: th.Tensor) -> th.Tensor:
        pooled, e = self._encode(features)
        return th.cat([self.trunk_pi(pooled), e.flatten(1)], dim=1)

    def forward_critic(self, features: th.Tensor) -> th.Tensor:
        pooled, _ = self._encode(features)
        return self.trunk_vf(pooled)

    def forward(self, features: th.Tensor):
        pooled, e = self._encode(features)
        return th.cat([self.trunk_pi(pooled), e.flatten(1)], dim=1), self.trunk_vf(pooled)


class StationActionHead(nn.Module):
    """Replaces SB3's action_net: logits in the env's action order
    [go direct, station 0 level 0..L-1, station 1 level 0..L-1, ...]."""

    def __init__(self, ctx: int, emb: int, slots: int, n_levels: int):
        super().__init__()
        self.ctx, self.emb, self.slots, self.n_levels = ctx, emb, slots, n_levels
        self.direct = nn.Linear(ctx, 1)
        self.per_station = nn.Sequential(nn.Linear(emb + ctx, 128), nn.Tanh(),
                                         nn.Linear(128, n_levels))

    def forward(self, latent: th.Tensor) -> th.Tensor:
        b = latent.shape[0]
        c = latent[:, :self.ctx]
        e = latent[:, self.ctx:].reshape(b, self.slots, self.emb)
        per = self.per_station(th.cat([e, c.unsqueeze(1).expand(b, self.slots, self.ctx)], dim=2))
        return th.cat([self.direct(c), per.reshape(b, self.slots * self.n_levels)], dim=1)


class StationEncoderPolicy(MaskableActorCriticPolicy):
    """MaskablePPO policy with the shared station encoder. Extra kwargs
    (pass through policy_kwargs): global_dim, row_dim, slots (from
    station_encoder_layout), encoder ("deepsets" | "attention"), emb, ctx."""

    def __init__(self, observation_space, action_space, lr_schedule, global_dim: int,
                 row_dim: int, slots: int, encoder: str = "deepsets", emb: int = 64,
                 ctx: int = 256, **kwargs):
        self.enc_cfg = dict(global_dim=global_dim, row_dim=row_dim, slots=slots,
                            encoder=encoder, emb=emb, ctx=ctx)
        n = action_space.n - 1
        if n % slots:
            raise ValueError(f"action space {action_space.n} doesn't split into {slots} station slots")
        self.n_levels = n // slots
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = StationEncoderNet(**self.enc_cfg)

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        c = self.enc_cfg
        self.action_net = StationActionHead(c["ctx"], c["emb"], c["slots"], self.n_levels)
        if self.ortho_init:
            self.action_net.apply(lambda m: self.init_weights(m, gain=0.01))
        # the optimizer built by super() holds the replaced action_net's parameters
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1),
                                              **self.optimizer_kwargs)
