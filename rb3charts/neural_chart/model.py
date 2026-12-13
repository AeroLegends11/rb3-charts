"""Beat-synchronous encoder-decoder transformer for chart tokens."""
from __future__ import annotations

import math

import torch
from torch import nn

from ..chart_tokens import BEAT, PAD, VOCAB_SIZE


class ChartModel(nn.Module):
    def __init__(self, feature_dim, d_model=384, heads=None, enc_layers=4, dec_layers=6, ffn=1536,
                 dropout=.1, max_beats=256, max_tokens=1024, beat_conditioning=False):
        super().__init__()
        heads = heads or next(h for h in (8, 6, 4, 2, 1) if d_model % h == 0)
        self.config = dict(feature_dim=feature_dim, d_model=d_model, heads=heads, enc_layers=enc_layers,
                           dec_layers=dec_layers, ffn=ffn, dropout=dropout, max_beats=max_beats, max_tokens=max_tokens,
                           beat_conditioning=beat_conditioning)
        self.embed_features = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, d_model))
        self.beat_pos = nn.Embedding(max_beats, d_model)
        self.tok = nn.Embedding(VOCAB_SIZE, d_model, padding_idx=PAD)
        self.tok_pos = nn.Embedding(max_tokens, d_model)
        make = lambda cls, n, **kw: cls(nn.TransformerEncoderLayer(d_model, heads, ffn, dropout, batch_first=True, norm_first=True)
                                        if cls is nn.TransformerEncoder else
                                        nn.TransformerDecoderLayer(d_model, heads, ffn, dropout, batch_first=True, norm_first=True), n, **kw)
        self.encoder = make(nn.TransformerEncoder, enc_layers, enable_nested_tensor=False)
        self.decoder = make(nn.TransformerDecoder, dec_layers)
        self.out = nn.Linear(d_model, VOCAB_SIZE)
        self.scale = math.sqrt(d_model)

    def forward(self, feats, feat_pad_mask, tokens):
        memory = self.embed_features(feats)+self.beat_pos(torch.arange(feats.shape[1], device=feats.device))
        memory = self.encoder(memory, src_key_padding_mask=feat_pad_mask)
        x = self.tok(tokens)*self.scale+self.tok_pos(torch.arange(tokens.shape[1], device=tokens.device))
        if self.config["beat_conditioning"]:
            # The current audio beat is determined only by the generated prefix.
            # No reference attacks, future tokens or song-specific priors enter.
            beat_index = (tokens == BEAT).long().cumsum(1)-1
            last_valid = (~feat_pad_mask).sum(1, keepdim=True)-1
            indices = torch.minimum(beat_index.clamp(min=0), last_valid)
            aligned = memory.gather(1, indices[..., None].expand(-1, -1, memory.shape[-1]))
            aligned = torch.nn.functional.layer_norm(aligned, (memory.shape[-1],))
            x = x+aligned*self.scale*(beat_index >= 0)[..., None]
        causal = torch.triu(torch.ones(tokens.shape[1], tokens.shape[1], dtype=torch.bool, device=tokens.device), 1)
        x = self.decoder(x, memory, tgt_mask=causal, tgt_is_causal=True,
                         tgt_key_padding_mask=(tokens == PAD), memory_key_padding_mask=feat_pad_mask)
        return self.out(x)
