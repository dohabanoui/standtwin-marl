"""Politique : encodeur à attention sur le graphe rotation–stands candidats, acteur « pointeur » partagé par les
agents (jetées, identifiés par un one-hot dans les caractéristiques de la rotation), critique centralisé.

- Tokens : 1 token « rotation » + N tokens candidats (garder, transferts, stands de la jetée, stands éloignés).
- Encodeur : 2 couches Transformer (attention multi-têtes) sur les tokens -> chaque candidat « voit » la
  rotation et les autres candidats (graphe biparti complet rotation–candidats).
- Acteur : logit par token candidat (pointeur), masque des actions infaisables.
- Critique : MAPPO -> état global (occupation, conflits prévus et attentes par jetée) ;
  IPPO -> observation locale seulement (rotation + moyenne des candidats).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from standtwin.twin.simulator import C_DIM, F_DIM, G_DIM


class Policy(nn.Module):
    def __init__(self, d_model=64, n_heads=4, n_layers=2, critic="central"):
        super().__init__()
        self.critic_type = critic
        self.f_emb = nn.Sequential(nn.Linear(F_DIM, d_model), nn.ReLU(), nn.Linear(d_model, d_model))
        self.c_emb = nn.Sequential(nn.Linear(C_DIM, d_model), nn.ReLU(), nn.Linear(d_model, d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model, dropout=0.0,
                                           batch_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers)
        self.head = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
        v_in = (G_DIM + d_model) if critic == "central" else 2 * d_model
        self.v = nn.Sequential(nn.Linear(v_in, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, flight, cand, mask, glob):
        """flight (B,F) cand (B,N,C) mask (B,N) bool glob (B,G) -> logits (B,N), value (B,)"""
        f = self.f_emb(flight).unsqueeze(1)                       # (B,1,d)
        c = self.c_emb(cand)                                      # (B,N,d)
        tok = torch.cat([f, c], 1)
        pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], 1)  # le token rotation n'est jamais masqué
        h = self.enc(tok, src_key_padding_mask=pad)
        hf, hc = h[:, :1], h[:, 1:]
        logits = self.head(torch.cat([hc, hf.expand_as(hc)], -1)).squeeze(-1)
        logits = logits.masked_fill(~mask, -1e9)
        if self.critic_type == "central":
            v_in = torch.cat([glob, hf.squeeze(1)], -1)
        else:
            m = mask.float().unsqueeze(-1)
            pooled = (hc * m).sum(1) / m.sum(1).clamp(min=1)
            v_in = torch.cat([hf.squeeze(1), pooled], -1)
        return logits, self.v(v_in).squeeze(-1)
