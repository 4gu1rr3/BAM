"""DAPE-Kerple com SSMax (baseline do ICML 2027, 12/2026).

DAPE (Zheng et al., NeurIPS 2024) com o bias Kerple-log aprendido no lugar do ALiBi estatico.
E a variante que o paper do DAPE reporta como a melhor (DAPE-Kerple). Segue o codigo oficial
(chuanyang-Zheng/DAPE, DAPE.py, ParallelKerpleLog_DAPE):

    B[m, n] = -p_h * log(1 + a_h * |m - n|)          p ~ U[0, 2), a ~ U[0, 1), clamp >= 1e-2,
                                                      por cabeca e POR CAMADA (aprendido)
    A = QK^T + B + f([QK^T, B])                       Eq. 3, com residual  (dape_residual=True, oficial)
    A = QK^T + f([QK^T, B])                           Eq. 2, sem residual  (dape_residual=False)

f = MLP 2H -> mlp_width -> H com LeakyReLU (o DAPEModule de dape_alibi.py). O config oficial do
DAPE-Kerple usa mlp_width 32 (125M_kerple_c.yml).

SSMax: multiplica a soma INTEIRA por s*log(n), a mesma convencao de dape_alibi_ssmax, bam_ssmax e
cabam_ssmax. O nosso DAPE-ALiBi SSMax usa a Eq. 2 porque a Eq. 3 com o ALiBi divergiu (jobs 954/955:
o bias ALiBi tinha RMS 52 contra 0.33 do QK^T). O Kerple-log e limitado (|B| <= ~2*log(1+512) no
comprimento de treino), por isso o padrao aqui e a Eq. 3 oficial; dape_residual=False volta para a Eq. 2.

A distancia |m - n| e sempre calculada em float32 (o ChunkedCausalPlan.alibi converte para o dtype do
modelo, o que em bf16 arredondaria as distancias longas).
"""
import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from .alibi_wo_fa import RMSNorm, FeedForward, repeat_kv
from .chunked_attn import plan_if_chunked
from .cope_ssmax import section_log_len_rows
from .dape_alibi_ssmax import (DAPEALiBiSSMaxModelArgs, DAPEALiBiSSMaxAttention,
                               DAPEALiBiSSMaxTransformer)


@dataclass
class DAPEKerpleSSMaxModelArgs(DAPEALiBiSSMaxModelArgs):
    dape_residual: bool = True


def _dist_rows(i0: int, i1: int, device) -> torch.Tensor:
    """|m - n| das linhas [i0, i1) sobre as colunas [0, i1), float32, [1, 1, i1-i0, i1]."""
    pq = torch.arange(i0, i1, device=device, dtype=torch.float32).unsqueeze(-1)
    pk = torch.arange(i1, device=device, dtype=torch.float32).unsqueeze(0)
    return (pk - pq).abs().view(1, 1, i1 - i0, i1)


class DAPEKerpleSSMaxAttention(DAPEALiBiSSMaxAttention):
    def __init__(self, args: DAPEKerpleSSMaxModelArgs):
        super().__init__(args)
        self.kerple_p = nn.Parameter(torch.rand(args.n_heads) * 2.0)
        self.kerple_a = nn.Parameter(torch.rand(args.n_heads) * 1.0)
        self.dape_residual = bool(getattr(args, "dape_residual", True))

    def _kerple(self, dist: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        p = self.kerple_p.float().view(1, -1, 1, 1)
        a = self.kerple_a.float().view(1, -1, 1, 1)
        return (-p * torch.log1p(a * dist)).to(dtype)

    def _scores(self, queries, keys, mask, dist, section_log_len):
        """QK^T + f(QK^T, B) [+ B] -> *SSMax -> +mascara.  `dist` ocupa o lugar do alibi_bias."""
        qk_t = torch.matmul(queries, keys.transpose(2, 3)) / math.sqrt(self.head_dim)
        scores = qk_t
        if dist is not None:
            bias = self._kerple(dist, qk_t.dtype)
            scores = qk_t + self.dape(qk_t, bias)
            if self.dape_residual:
                scores = scores + bias
        if section_log_len is not None:
            scores = scores * section_log_len * self.seq_scale.unsqueeze(-1)
        if mask is not None:
            scores = scores + mask
        return scores

    def _forward_chunked(self, x: torch.Tensor, plan) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        queries, keys, values = self.wq(x), self.wk(x), self.wv(x)
        queries = queries.view(bsz, seqlen, self.n_local_heads, self.head_dim).transpose(1, 2)
        keys    = keys.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        values  = values.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        keys   = repeat_kv(keys, self.n_rep).transpose(1, 2)
        values = repeat_kv(values, self.n_rep).transpose(1, 2)

        out = None
        for i0, i1 in plan.chunks():
            q = queries[:, :, i0:i1]
            k = keys[:, :, :i1]
            v = values[:, :, :i1]
            dist = _dist_rows(i0, i1, x.device)
            mask = plan.mask(i0, i1)
            section_log_len = torch.isfinite(mask).sum(-1, keepdim=True).float().log()

            scores = self._scores(q, k, mask, dist, section_log_len)
            scores = F.softmax(scores.float(), dim=-1).type_as(queries)
            chunk_out = torch.matmul(scores, v)
            if out is None:
                out = torch.empty(bsz, self.n_local_heads, seqlen, self.head_dim,
                                  dtype=chunk_out.dtype, device=chunk_out.device)
            out[:, :, i0:i1] = chunk_out
            del scores, chunk_out, dist, mask, section_log_len

        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        return self.wo(out)


class DAPEKerpleSSMaxTransformerBlock(nn.Module):
    def __init__(self, layer_id: int, args: DAPEKerpleSSMaxModelArgs):
        super().__init__()
        self.layer_id = layer_id
        self.attention = DAPEKerpleSSMaxAttention(args)
        self.feed_forward = FeedForward(
            dim=args.dim,
            hidden_dim=args.dim,
            multiple_of=args.multiple_of,
            ffn_dim_multiplier=args.ffn_dim_multiplier,
        )
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)

    def forward(self, x, mask, dist, section_log_len=None, plan=None):
        h = x + self.attention(self.attention_norm(x), mask, dist, section_log_len, plan)
        return h + self.feed_forward(self.ffn_norm(h))


class DAPEKerpleSSMaxTransformer(DAPEALiBiSSMaxTransformer):
    BLOCK_CLS = DAPEKerpleSSMaxTransformerBlock
    KERPLE_EPS = 1e-2

    @torch.compiler.disable
    def _project_kerple_(self):
        # igual ao oficial: p.data = p.data.clamp(min=eps) a cada forward
        with torch.no_grad():
            for layer in self.layers:
                layer.attention.kerple_p.clamp_(min=self.KERPLE_EPS)
                layer.attention.kerple_a.clamp_(min=self.KERPLE_EPS)

    def forward(self, tokens: torch.Tensor, seq_codes: Optional[torch.Tensor] = None,
                return_hidden: bool = False):
        _bsz, seqlen = tokens.shape
        self._project_kerple_()
        h = self.tok_embeddings(tokens)

        plan = plan_if_chunked(self, seqlen, h.dtype, tokens.device, seq_codes, None)
        if plan is not None:
            for layer in self.layers:
                h = layer(h, None, None, None, plan)
            h = self.norm(h)
            if return_hidden:
                return h
            return self.output(h).float()

        mask = None
        dist = None
        section_log_len = None
        if seqlen > 1:
            mask = torch.full((seqlen, seqlen), float("-inf"), device=tokens.device)
            mask = torch.triu(mask, diagonal=1)
            if seq_codes is not None:
                mask = mask.unsqueeze(0).repeat(_bsz, 1, 1)
                section_mask = seq_codes.unsqueeze(-1) != seq_codes.unsqueeze(-2)
                mask[section_mask] = float("-inf")
                mask = mask.unsqueeze(-3)
            dist = _dist_rows(0, seqlen, tokens.device)
            mask = mask.type_as(h)
            section_log_len = section_log_len_rows(seqlen, _bsz, tokens.device, seq_codes)

        for layer in self.layers:
            if self.grad_checkpoint and self.training:
                h = torch.utils.checkpoint.checkpoint(
                    layer, h, mask, dist, section_log_len, use_reentrant=False
                )
            else:
                h = layer(h, mask, dist, section_log_len)

        h = self.norm(h)
        if return_hidden:
            return h
        return self.output(h).float()
