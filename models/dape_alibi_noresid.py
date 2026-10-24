import math
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from .alibi_wo_fa import RMSNorm, FeedForward, repeat_kv
from .dape_alibi import DAPEModule, DAPEALiBiModelArgs, DAPEALiBiTransformer


class DAPEALiBiNoResidAttention(nn.Module):
    """Atencao do DAPE-ALiBi pela Equacao 2 do paper (`Concat`, sem residual).

        scores = QK^T + f(QK^T, B)

    O bias ALiBi entra so como ENTRADA do MLP f(), nunca somado direto ao
    score -- diferente do dape_alibi.py, que implementa a Eq 3
    (`Concat_Residual`, QK^T + B + f(QK^T, B)).  E a mesma formula do
    dape_alibi_ssmax.py sem o escalonamento do SSMax, para separar o efeito
    de tirar o residual do efeito do SSMax.
    """

    def __init__(self, args: DAPEALiBiModelArgs):
        super().__init__()
        self.n_kv_heads = args.n_heads if args.n_kv_heads is None else args.n_kv_heads
        self.n_local_heads = args.n_heads
        self.n_local_kv_heads = self.n_kv_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = args.dim // args.n_heads

        self.wq = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(args.n_heads * self.head_dim, args.dim, bias=False)

        self.dape = DAPEModule(self.n_local_heads, args.dape_mlp_width)

    def _scores(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        mask: Optional[torch.Tensor],
        alibi_bias: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """QK^T + f(QK^T, B) -> +mascara."""
        qk_t = torch.matmul(queries, keys.transpose(2, 3)) / math.sqrt(self.head_dim)

        correction = self.dape(qk_t, alibi_bias) if alibi_bias is not None else 0
        scores = qk_t + correction

        if mask is not None:
            scores = scores + mask
        return scores

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
        alibi_bias: Optional[torch.Tensor],
        plan=None,
    ) -> torch.Tensor:
        if plan is not None:
            return self._forward_chunked(x, plan)

        bsz, seqlen, _ = x.shape

        queries, keys, values = self.wq(x), self.wk(x), self.wv(x)

        queries = queries.view(bsz, seqlen, self.n_local_heads, self.head_dim).transpose(1, 2)
        keys    = keys.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        values  = values.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)

        keys   = repeat_kv(keys, self.n_rep).transpose(1, 2)
        values = repeat_kv(values, self.n_rep).transpose(1, 2)

        scores = self._scores(queries, keys, mask, alibi_bias)

        scores = F.softmax(scores.float(), dim=-1).type_as(queries)
        output = torch.matmul(scores, values)
        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        return self.wo(output)

    def _forward_chunked(self, x: torch.Tensor, plan) -> torch.Tensor:
        """Mesma matemática do forward acima, um bloco de linhas por vez."""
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

            alibi_bias = plan.alibi(i0, i1)
            mask = plan.mask(i0, i1)

            scores = self._scores(q, k, mask, alibi_bias)

            scores = F.softmax(scores.float(), dim=-1).type_as(queries)
            chunk_out = torch.matmul(scores, v)

            if out is None:
                out = torch.empty(
                    bsz, self.n_local_heads, seqlen, self.head_dim,
                    dtype=chunk_out.dtype, device=chunk_out.device,
                )
            out[:, :, i0:i1] = chunk_out

            del scores, chunk_out, alibi_bias, mask

        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        return self.wo(out)


class DAPENoResidTransformerBlock(nn.Module):
    def __init__(self, layer_id: int, args: DAPEALiBiModelArgs):
        super().__init__()
        self.layer_id = layer_id
        self.attention = DAPEALiBiNoResidAttention(args)
        self.feed_forward = FeedForward(
            dim=args.dim,
            hidden_dim=args.dim,
            multiple_of=args.multiple_of,
            ffn_dim_multiplier=args.ffn_dim_multiplier,
        )
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
        alibi_bias: Optional[torch.Tensor],
        plan=None,
    ) -> torch.Tensor:
        h = x + self.attention(self.attention_norm(x), mask, alibi_bias, plan)
        out = h + self.feed_forward(self.ffn_norm(h))
        return out


class DAPEALiBiNoResidTransformer(DAPEALiBiTransformer):
    BLOCK_CLS = DAPENoResidTransformerBlock
