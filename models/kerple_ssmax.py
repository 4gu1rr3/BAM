import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention
from torch.nn.attention.flex_attention import create_block_mask


@dataclass
class KerpleSSMaxModelArgs:
    dim: int = 1024
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: Optional[int] = None
    vocab_size: int = 32768 
    multiple_of: int = 1  # make SwiGLU hidden layer size multiple of large power of 2
    ffn_dim_multiplier: Optional[float] = None
    norm_eps: float = 1e-5
    max_batch_size: int = 32
    max_seq_len: int = 1024

    seq_scale: bool = True


class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """torch.repeat_interleave(x, dim=2, repeats=n_rep)"""
    bs, slen, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, :, None, :]
        .expand(bs, slen, n_kv_heads, n_rep, head_dim)
        .reshape(bs, slen, n_kv_heads * n_rep, head_dim)
    )


@torch.compiler.disable
def _materialize(*tensors):
    return tuple(t.contiguous() for t in tensors)


class Attention(nn.Module):
    def __init__(self, args: KerpleSSMaxModelArgs):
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

        seq_scale =  torch.ones((1, args.n_heads, 1), dtype=torch.float)
        self.seq_scale = nn.Parameter(seq_scale, requires_grad=args.seq_scale)

        # Kerple-log (Chi et al., NeurIPS 2022), como o ParallelKerpleLog do codigo oficial do DAPE:
        #   b(m, n) = -p_h * log(1 + a_h * |m - n|),  p ~ U[0, 2), a ~ U[0, 1) por cabeca e por camada,
        #   projetados para >= 1e-2 (clamp em .data, ver _project_kerple_ no Transformer).
        # Com SSMax o bias entra DENTRO do fator s*log(n), a mesma convencao de bam/alibi/cabam _ssmax.
        self.kerple_p = nn.Parameter(torch.rand(args.n_heads) * 2.0)
        self.kerple_a = nn.Parameter(torch.rand(args.n_heads) * 1.0)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
        section_log_len: Optional[torch.Tensor] = None,
        slopes: Optional[torch.Tensor] = None,
    ):
        bsz, seqlen, _ = x.shape
        queries, keys, values = self.wq(x), self.wk(x), self.wv(x)

        queries = queries.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        keys = keys.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        values = values.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)

        # repeat k/v heads if n_kv_heads < n_heads
        keys = repeat_kv(keys, self.n_rep)      # (bs, seqlen, n_local_heads, head_dim)
        values = repeat_kv(values, self.n_rep)  # (bs, seqlen, n_local_heads, head_dim)

        queries = queries.transpose(1, 2)  # (bs, n_local_heads, seqlen, head_dim)
        keys = keys.transpose(1, 2)  # (bs, n_local_heads, cache_len + seqlen, head_dim)
        values = values.transpose(1, 2)  # (bs, n_local_heads, cache_len + seqlen, head_dim)

        ssmax_mul = section_log_len * self.seq_scale
        # p e a expandidos para (b, h, q): indexados so por [h], o grad do flex vira atomic
        # add de TODOS os blocos no mesmo escalar (smoke job 1200: 38.9 s/passo vs 6.8 do NAPE).
        # Por query, a reducao sai no loop sobre kv do backward, como o alpha/beta do CA-BAM;
        # o autograd soma de volta para (H,). Valores identicos.
        kp, ka = _materialize(self.kerple_p.view(1, -1, 1).expand(bsz, -1, seqlen),
                              self.kerple_a.view(1, -1, 1).expand(bsz, -1, seqlen))
        def score_mod(score, b, h, q_idx, kv_idx):
            dist = (q_idx - kv_idx).abs()
            return (score - kp[b, h, q_idx] * torch.log1p(ka[b, h, q_idx] * dist)) * ssmax_mul[b, h, q_idx]

        output = flex_attention(queries, keys, values, score_mod=score_mod, block_mask=mask,
                                kernel_options = {
                                    "BLOCK_M":  32,
                                    "BLOCK_N":  32,
                                    "BLOCK_M1": 32,
                                    "BLOCK_N1": 32,
                                    "BLOCK_M2": 32,
                                    "BLOCK_N2": 32,
                                }
                                )
        
        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        return self.wo(output)


class FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        multiple_of: int,
        ffn_dim_multiplier: Optional[float],
    ):
        super().__init__()
        # custom dim factor multiplier
        if ffn_dim_multiplier is not None:
            hidden_dim = int(ffn_dim_multiplier * hidden_dim)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, layer_id: int, args: KerpleSSMaxModelArgs):
        super().__init__()
        self.n_heads = args.n_heads
        self.dim = args.dim
        self.head_dim = args.dim // args.n_heads
        self.attention = Attention(args)
        self.feed_forward = FeedForward(
            dim=args.dim,
            hidden_dim=args.dim,
            multiple_of=args.multiple_of,
            ffn_dim_multiplier=args.ffn_dim_multiplier,
        )
        self.layer_id = layer_id
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
        section_log_len: Optional[torch.Tensor] = None,
        slopes: Optional[torch.Tensor] = None,
    ):
        h = x + self.attention(self.attention_norm(x), mask, section_log_len, slopes)
        out = h + self.feed_forward(self.ffn_norm(h))
        return out


class KerpleSSMaxTransformer(nn.Module):
    def __init__(self, params: KerpleSSMaxModelArgs):
        super().__init__()
        self.params = params
        self.vocab_size = params.vocab_size
        self.n_layers = params.n_layers

        self.tok_embeddings = nn.Embedding(params.vocab_size, params.dim)

        self.layers = torch.nn.ModuleList()
        for layer_id in range(params.n_layers):
            self.layers.append(TransformerBlock(layer_id, params))

        self.norm = RMSNorm(params.dim, eps=params.norm_eps)
        self.output = nn.Linear(params.dim, params.vocab_size, bias=False)

        self.kerple_eps = 1e-2

    @torch.compiler.disable
    def _project_kerple_(self):
        # igual ao oficial: p.data = p.data.clamp(min=eps) a cada forward
        with torch.no_grad():
            for layer in self.layers:
                layer.attention.kerple_p.clamp_(min=self.kerple_eps)
                layer.attention.kerple_a.clamp_(min=self.kerple_eps)

    def forward(self, tokens: torch.Tensor, seq_codes: Optional[torch.Tensor] = None,
                return_hidden: bool = False):
        bsz, seqlen = tokens.shape
        self._project_kerple_()
        h = self.tok_embeddings(tokens)

        if seq_codes is not None:
            correction = torch.zeros_like(seq_codes, device=tokens.device)
            positions = torch.arange(seq_codes.size(-1), device=tokens.device).unsqueeze(0)
            positions = positions.repeat(seq_codes.size(0), 1)

            first_tokens = seq_codes.diff(dim=-1) != 0
            correction[:,1:][first_tokens] = positions[:,1:][first_tokens]

            correction = correction.cummax(dim=-1).values
            positions = positions - correction + 1
            section_log_len = positions.log().unsqueeze(1)
        else:
            section_log_len = torch.arange(1, seqlen+1).log().unsqueeze(0).unsqueeze(0).to(tokens.device).repeat(bsz, 1, 1)
            seq_codes = torch.zeros_like(tokens, device=tokens.device) 
            
        def mask_mod(b, h, q_idx, kv_idx):
            causal_mask = q_idx >= kv_idx
            seq_mask = seq_codes[b, q_idx] == seq_codes[b, kv_idx]
            return causal_mask & seq_mask
        mask = create_block_mask(mask_mod, B=bsz, H=None, Q_LEN=seqlen, KV_LEN=seqlen, device=tokens.device, BLOCK_SIZE=128)

        for layer in self.layers:
            h = layer(h, mask, section_log_len, None)
        h = self.norm(h)
        if return_hidden:
            return h
        output = self.output(h).float()
        return output
    
    def get_slopes(self, n):
        if math.log2(n).is_integer():
            return self.get_slopes_power_of_2(n)              #In the paper, we only train models that have 2^a heads for some a. This function has
        else:                                                 #some good properties that only occur when the input is a power of 2. To maintain that even
            closest_power_of_2 = 2**math.floor(math.log2(n))  #when the number of heads is not a power of 2, we use this workaround. 
            return self.get_slopes_power_of_2(closest_power_of_2) + self.get_slopes(2*closest_power_of_2)[0::2][:n-closest_power_of_2]

    def get_slopes_power_of_2(self, n):
        start = (2**(-2**-(math.log2(n)-3)))
        ratio = start
        return [start*ratio**i for i in range(n)]
