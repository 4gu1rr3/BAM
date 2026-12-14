import argparse
import os
import math
import glob
import inspect
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import time
from typing import (
    List
)
import json

import numpy as np
import torch
import torch.nn.functional as F
import torch._inductor.config as config
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group
import torch.distributed as dist

########################################################################################
########################################################################################
# from models.model import Transformer, ModelArgs
from models.sinusoidal import SinusoidalModelArgs, SinusoidalTransformer
from models.sinusoidal_ssmax import SinusoidalSSMaxModelArgs, SinusoidalSSMaxTransformer
from models.rotary import RotaryModelArgs, RotaryTransformer
from models.rotary_ssmax import RotarySSMaxModelArgs, RotarySSMaxTransformer
from models.alibi import ALiBiModelArgs, ALiBiTransformer
from models.alibi_ssmax import ALiBiSSMaxModelArgs, ALiBiSSMaxTransformer
from models.bam import BATransformer, BATModelArgs
from models.bam_ssmax import SSMaxBATransformer, SSMaxBATModelArgs
from models.nope import NoPEModelArgs, NoPETransformer
from models.nope_ssmax import NoPESSMaxModelArgs, NoPESSMaxTransformer
from models.cabam_ssmax import SSMaxBATransformer as CABAMTransformer, SSMaxBATModelArgs as CABAMModelArgs
from models.cabam_gated_ssmax import SSMaxBATransformer as CABAMGatedTransformer, SSMaxBATModelArgs as CABAMGatedModelArgs
from models.cabam_wnorm_ssmax import SSMaxBATransformer as CABAMWNormTransformer, SSMaxBATModelArgs as CABAMWNormModelArgs
from models.cabam_wnorm import SSMaxBATransformer as CABAMWNormNoSSTransformer, SSMaxBATModelArgs as CABAMWNormNoSSModelArgs
from models.dape_alibi import DAPEALiBiTransformer, DAPEALiBiModelArgs
from models.cable import CABLEModelArgs, CABLETransformer
from models.kerple_ssmax import KerpleSSMaxModelArgs, KerpleSSMaxTransformer
from models.cable_ssmax import CABLESSMaxModelArgs, CABLESSMaxTransformer
from models.dape_kerple_ssmax import DAPEKerpleSSMaxModelArgs, DAPEKerpleSSMaxTransformer
from models.cope import CoPETransformer, CoPEModelArgs
from models.cope_ssmax import CoPESSMaxTransformer, CoPESSMaxModelArgs
from models.dape_alibi_ssmax import DAPEALiBiSSMaxTransformer, DAPEALiBiSSMaxModelArgs
from models.dape_alibi_noresid import DAPEALiBiNoResidTransformer
from models.dape_alibi_eq2 import DAPEALiBiEq2Transformer, DAPEALiBiEq2ModelArgs
from models.dape_alibi_ssmax_pein import DAPEALiBiSSMaxPEInTransformer, DAPEALiBiSSMaxPEInModelArgs
from models.dape_alibi_ssmax_pein import PROBE as _PEIN_PROBE

from utils import print0, round_to_multiple, set_lr, compute_radam_lr, DistributedShardedDataset, StateMonitor
########################################################################################
########################################################################################

class PriorStatMonitor:
    """Estatisticas de |alpha|, |beta|, |mu| por step, via hook nos AttentionPrior.
    So diagnostico -- nao afeta o treino nem a matematica do prior.

    Alem do max global (que ja existia), agora tambem guarda:
      - em que camada (e cabeca) o max ocorreu, pra saber se e sempre a mesma
        camada/cabeca "espetando" ou se o max roda entre varias;
      - a media global, pra comparar com o max e ver o quao extremo ele e
        frente ao valor tipico;
      - fracao de entradas (batch x cabeca x posicao) acima de alguns
        limiares, pra distinguir um outlier raro (fracao ~0) de um
        comportamento amplo entre camadas/cabecas/tokens (fracao alta);
      - max por camada, pra ver concentracao/especializacao entre camadas.
    Esses sinais servem pra responder se o comportamento extremo da MLP e
    generalizado (muitas cabecas/tokens fazendo isso) ou um outlier isolado
    (parecido com decorar poucos casos) -- sem precisar mudar a formulacao.
    """

    THRESHOLDS = {"a": (1.0, 2.0, 4.0), "b": (2.0, 5.0, 10.0)}
    LABELS = {"a": "alpha", "b": "beta", "m": "mu"}

    def __init__(self, model, device):
        self.device = device
        self.handles = []
        prior_modules = [(name, m) for name, m in model.named_modules() if type(m).__name__ == "AttentionPrior"]
        self.n_layers = len(prior_modules)
        self.reset()
        for layer_idx, (_name, m) in enumerate(prior_modules):
            self.handles.append(m.register_forward_hook(self._make_hook(layer_idx)))

    def _make_hook(self, layer_idx):
        def _hook(mod, inp, out):
            # Diagnostic only. CABAM's AttentionPrior returns a (alpha, beta, mu)
            # tuple; plain BAM's AttentionPrior (same class name, different
            # module) returns a single combined bias tensor instead -- nothing
            # to break out per-component, so just skip stats for that case.
            if not (isinstance(out, tuple) and len(out) == 3):
                return
            alpha, beta, mu = out
            with torch.no_grad():
                for key, val in (("a", alpha), ("b", beta), ("m", mu)):
                    v = val.detach().abs().float()  # (bs, n_heads, seqlen)
                    s = self.stats[key]
                    vmax = v.max()
                    if vmax > s["max"]:
                        s["max"].copy_(vmax)
                        s["max_layer"] = layer_idx
                        head_maxes = v.amax(dim=(0, 2))  # per-head max within this layer/call
                        s["max_head"] = int(head_maxes.argmax().item())
                    s["sum"] += v.sum()
                    s["count"] += v.numel()
                    s["layer_max"][layer_idx] = torch.maximum(s["layer_max"][layer_idx], vmax)
                    for t in self.THRESHOLDS.get(key, ()):
                        s["above"][t] += (v > t).sum()
                    # min/max COM SINAL por (camada, cabeca), sem sync com a GPU; o argmin/argmax sai no report()
                    sv = val.detach().float()
                    if s["smin"] is None:
                        H = sv.shape[1]
                        s["smin"] = torch.full((self.n_layers, H), float("inf"), device=sv.device)
                        s["smax"] = torch.full((self.n_layers, H), float("-inf"), device=sv.device)
                    s["smin"][layer_idx] = torch.minimum(s["smin"][layer_idx], sv.amin(dim=(0, 2)))
                    s["smax"][layer_idx] = torch.maximum(s["smax"][layer_idx], sv.amax(dim=(0, 2)))
        return _hook

    def reset(self):
        z = torch.zeros((), device=self.device)
        self.stats = {}
        for key in ("a", "b", "m"):
            self.stats[key] = {
                "max": z.clone(), "max_layer": -1, "max_head": -1,
                "sum": z.clone(), "count": torch.zeros((), device=self.device),
                "layer_max": torch.zeros(self.n_layers, device=self.device),
                "above": {t: torch.zeros((), device=self.device) for t in self.THRESHOLDS.get(key, ())},
                "smin": None, "smax": None,
            }

    def report(self):
        parts = []
        for key in ("a", "b", "m"):
            s = self.stats[key]
            label = self.LABELS[key]
            count = s["count"].clamp(min=1)
            mean = (s["sum"] / count).item()
            seg = f"max|{label}| {s['max'].item():.3e} (L{s['max_layer']}H{s['max_head']}) | mean|{label}| {mean:.3e}"
            if self.THRESHOLDS.get(key):
                frac = " ".join(f">{t:g}:{(s['above'][t] / count).item() * 100:.2f}%" for t in self.THRESHOLDS[key])
                seg += f" | frac_{label}[{frac}]"
            parts.append(seg)
        # extremos com sinal: valor mais negativo e mais positivo de cada parametro, com onde ocorreram
        for key in ("a", "b", "m"):
            s = self.stats[key]
            if s["smin"] is None:
                continue
            H = s["smin"].shape[1]
            imin, imax = int(s["smin"].argmin().item()), int(s["smax"].argmax().item())
            parts.append(f"signed_{self.LABELS[key]}[min {s['smin'].min().item():.3e} (L{imin // H}H{imin % H}) "
                         f"max {s['smax'].max().item():.3e} (L{imax // H}H{imax % H})]")
        for key in ("a", "b"):
            s = self.stats[key]
            if s["smin"] is not None:
                parts.append(f"layer_min_{self.LABELS[key]}=[" + ",".join(f"{v:.2f}" for v in s["smin"].amin(dim=1).tolist()) + "]")
        # guarda o min/max com sinal por (camada, cabeca) deste step para o --prior_trace
        self.last_signed = {self.LABELS[k]: (self.stats[k]["smin"].cpu().clone(), self.stats[k]["smax"].cpu().clone())
                            for k in ("a", "b", "m") if self.stats[k]["smin"] is not None}
        alpha_layer_max = ",".join(f"{v:.1f}" for v in self.stats["a"]["layer_max"].tolist())
        beta_layer_max = ",".join(f"{v:.1f}" for v in self.stats["b"]["layer_max"].tolist())
        parts.append(f"layer_max_alpha=[{alpha_layer_max}]")
        parts.append(f"layer_max_beta=[{beta_layer_max}]")
        return " | ".join(parts)
        
if __name__ == "__main__":
    print0(f"Running pytorch {torch.version.__version__}")

    # default settings will overfit a tiny batch of data
    # and save model weights and debug state to disk on the first iteration
    parser = argparse.ArgumentParser()
    # file system input / output
    parser.add_argument("--dataset", type=str, default="10B", help="data/ directory containing the training data")
    parser.add_argument("--log_dir", type=str, default="logs", help="output directory to which to write logs and checkpoints")
    parser.add_argument("--position_encoding", type=str, default="nope", help="nope|nope_ssmax|sinusoidal|sinusoidal_ssmax|rotary|rotary_ssmax|alibi|alibi_ssmax|bam|bam_ssmax|cabam|cabam_wnorm|cabam_wnorm_ssmax|dape_alibi|dape_alibi_noresid|dape_alibi_eq2|dape_alibi_ssmax|cope|cope_ssmax|cable")
    parser.add_argument("--model_size", type=str, default="l12", help="l6|l8|l12|l15|l18|l24|bam1b (1.1B do paper do BAM)")
    # Bayesian Attention Mechanism arguments
    parser.add_argument("--global_prior", action=argparse.BooleanOptionalAction, help="whether to use a global prior for BAM")
    parser.add_argument("--thata_beta_init", type=str, default='0', help="initial theta beta (shape) exponent for BAM, either a string, or float")
    parser.add_argument("--theta_alpha_init", type=str, default='0', help="initial exponential scale multiplier for BAM, either a string or float")
    parser.add_argument("--theta_mu_init", type=str, default='0', help="initial theta mu (location parameter - exp(theta_mu) - exp(-theta_mu)) sum for BAM")
    parser.add_argument("--theta_beta_trainable", type=int, default=1, help="trainable theta beta (shape) exponent for BAM")
    parser.add_argument("--theta_alpha_trainable", type=int, default=1, help="trainable theta alpha exponent multiplier (scale) for BAM")
    parser.add_argument("--theta_mu_trainable", type=int, default=0, help="trainable theta mu (location parameter - exp(theta_mu) - exp(-theta_mu)) for BAM")
    parser.add_argument("--prior_lr", type=float, default=None, help="specific learning rate for the BAM prior parameters, if not set, will use the learning rate")
    parser.add_argument("--prior_weight_decay", type=float, default=0.0, help="weight decay applied only to the BAM/CABAM prior parameters (theta_alpha/beta/mu or their MLP), pulls them back from numerically extreme regions")
    parser.add_argument("--alpha_scale_init", type=float, default=1.3862943611198906, help="cabam_gated_ssmax: initial value of alpha's per-head ceiling (post-softplus). Default 2*softplus(0) makes alpha at init equal softplus(0)=0.6931, identical to plain CABAM. Measured operating range of alpha on l12/version_04 (--prior_weight_decay 20) was [0.21, 3.49]")
    parser.add_argument("--beta_scale_init", type=float, default=0.0, help="cabam_gated_ssmax: initial value of beta's per-head scale, sign free. Default 0.0 keeps beta=0 at init, identical to plain CABAM -- note this also makes alpha's gradient exactly zero at step 0 (beta=0 => prior constant in kv => cancels in the softmax)")
    parser.add_argument("--prior_scale_weight_decay", type=float, default=None, help="cabam_gated_ssmax: weight decay for the per-head prior scales only (alpha_scale/beta_scale), so their leash can be swept apart from the prior MLP's. Defaults to --prior_weight_decay")
    parser.add_argument("--prior_gain_init", type=float, default=0.0, help="cabam_wnorm_ssmax: initial gain of the prior's NormLinear, one per (head, param). 0.0 reproduces plain CABAM's neutral init (alpha=softplus(0)=0.6931, beta=0, mu=0). The prior's MLP is a SINGLE NormLinear reading the attention_norm output directly, so the geometric ceiling it implies is |pre-activation| <= gain*sqrt(dim) = 27.71*gain at dim 768 (NOT sqrt(mlp_width): mlp_width is unused by this model); alpha's measured range on l12/version_04 (--prior_weight_decay 20) was [0.21, 3.49], i.e. |pre-activation| <~ 3.5, which corresponds to gain ~ 0.126")
    parser.add_argument("--prior_beta_max", type=float, default=0.0, help="cabam_wnorm(_ssmax): soft ceiling on |beta|, beta = B*tanh(beta_raw/B). ~identity near 0, so the init is unchanged. 0 disables. Motivation: cabam_wnorm (no SSMax) hit grad norm inf at step ~255 right after one head's beta jumped 2.6->4.4 in a single step (Sout/972)")
    parser.add_argument("--prior_static", type=str, default="", choices=["", "alpha", "beta", "alpha,beta"], help="'alpha,beta' makes both static (as in BAM) and leaves only mu contextual (use with --theta_mu_trainable 1). cabam_wnorm(_ssmax), TCC ablation: replaces the content-dependent alpha (or beta) with one learnable scalar per head, as in BAM, with the same neutral init. '' = full CA-BAM. mu is already static (train_theta_mu=False)")
    parser.add_argument("--softmax_eps", type=float, default=0.0, help="cabam_wnorm(_ssmax): fixed eps in the attention softmax denominator, p_i = e^{s_i}/(eps + sum_j e^{s_j}), i.e. an extra key with logit ln(eps) and value 0. Implemented as out*sigmoid(lse - ln eps), no extra key. 0 disables. Motivation: single-key rows (first token of each document) have p=1 and an exact grad of 0, but the flex bwd leaves a ~1e-8 residue that the prior multiplies by alpha*ln(1e5)*10^(5|beta|) when beta<0 (Sout/1076, 1078)")
    parser.add_argument("--prior_pow_clamp", type=float, default=0.0, help="cabam_wnorm(_ssmax): ceiling C on the prior's exponent, (|d|+eps)^beta -> exp(min(beta*ln(|d|+eps), C)). In fp32 the diagonal term (1e-5)^beta overflows for beta < -7.706 and its beta-derivative t*ln(1e-5) for beta < -7.494; the nan_to_num backward then gives 0*inf = NaN (job 1122 stopped this way at step 637, beta_min -7.509). With C=80, t <= e^80 = 5.5e34 and t*|ln(...)|*alpha stays finite. Below the ceiling it only swaps pow for exp(beta*ln). 0 disables (original path, bitwise)")
    parser.add_argument("--prior_norm_clamp", type=float, default=1e-6, help="cabam_wnorm(_ssmax): floor c on the row norm of the prior's NormLinear, out = g*(Wx)/max(||W_row||, c). With ||W_row|| < c the layer is a plain linear of scale g/c, which removes the weight-norm singularity at W=0 (direction-free init: --prior_dir_init zeros with a small --prior_gain_init). 1e-6 is the original value. Any c < 0.515 is bitwise identical on all checkpoints trained so far (smallest row norm: 0.515 in cabam_wnorm_ssmax version_02)")
    parser.add_argument("--prior_dir_init", type=str, default="zeros", choices=["zeros", "randn", "orthogonal"], help="cabam_wnorm_ssmax: direction init of the prior's NormLinear. The row norm cancels in the forward, so this only picks directions; 'orthogonal' (unit rows, mutually orthogonal) spreads them most, 'randn' is unit-row in expectation, 'zeros' is the singularity of the parameterization -- with --prior_gain_init 0 both gradients vanish and the layer never leaves the origin.")
    parser.add_argument("--prior_clamp", type=float, default=0.0, help="cabam_gated_ssmax: hard floor on the positional prior, clamp(prior, min=-PRIOR_CLAMP). Where the prior saturates the gradient wrt alpha is exactly zero, so alpha stops growing on its own instead of being held back by weight decay. 0 disables. On l12/version_04 ~40%% of (head,token) pairs reach below -30 at their farthest kv position")
    parser.add_argument("--prior_trace", type=str, default=None, help="diagnostico: arquivo .pt onde gravar, a cada step, o min e o max COM SINAL de alpha/beta/mu por (camada, cabeca). Leve: so os tensores (n_layers, n_heads). Desligado por padrao")
    parser.add_argument("--param_trace", type=str, default=None, help="diagnostico: arquivo .pt onde gravar, a cada step, o seq_scale por cabeca e a norma do gradiente por tensor (PRE-clip). Desligado por padrao")
    parser.add_argument("--no_seq_scale", action=argparse.BooleanOptionalAction, help="whether to disable the SSMax sequence scale in BAM")
    # Contextual Position Encoding (CoPE) arguments
    parser.add_argument("--cope_npos_max", type=int, default=64, help="maximum contextual position p_max for CoPE (paper uses 64 for a 1024 context)")
    parser.add_argument("--cope_gate_mode", type=str, default="attn", choices=["attn", "sep_keys"], help="how CoPE computes its gates: reuse the attention logits (attn, the paper's headline config and the only param-matched one) or a dedicated key projection (sep_keys, best PPL in the paper's Table 8 but adds one projection per layer)")
    parser.add_argument("--cope_no_share_layers", action=argparse.BooleanOptionalAction, help="give each layer its own CoPE position embeddings instead of sharing them across layers")
    # DAPE arguments
    parser.add_argument("--nape_alibi_heads", type=int, default=0, help="nape_ssmax: numero de cabecas (as primeiras) com ALiBi; as demais sao NoPE. 0 = n_heads//2 (NAPE do paper, ICLR 2026). Ex.: 12 de 16 = 3:1")
    parser.add_argument("--dape_no_residual", action="store_true", help="dape_kerple_ssmax: usa a Eq. 2 (QK + f(QK,B)) em vez da Eq. 3 oficial (QK + B + f(QK,B))")
    parser.add_argument("--dape_mlp_width", type=int, default=32, help="hidden width of DAPE's 2-layer LeakyReLU MLP. The paper sets D_DAPE to the number of attention heads (16 for l12); the default 32 here predates that check and is kept only so existing runs stay reproducible")
    # Memory/compute trade-off, currently wired for cope and dape_alibi only
    parser.add_argument("--grad_checkpoint", action=argparse.BooleanOptionalAction, help="recompute each layer's activations during the backward pass instead of storing them. Mathematically identical (pure recomputation), costs ~30%% wall clock, and cuts activation memory by roughly the layer count. Needed by cope/dape_alibi, which keep several [b, h, T, T] tensors per layer and do not fit in 24 GiB otherwise")
    # token layout for each step of the optimization
    parser.add_argument("--batch_size", type=int, default=4, help="batch size, in units of #batch dimensions")
    parser.add_argument("--sequence_length", type=int, default=64, help="sequence length")
    parser.add_argument("--min_tokens_per_step", type=int, default=None, help="minimum number of tokens per step")
    parser.add_argument("--tokens_per_step", type=int, default=None, help="exact number of tokens per step")
    parser.add_argument("--max_tokens_per_step", type=int, default=None, help="maximum number of tokens per step")
    # workload (number of steps)
    parser.add_argument("--num_iterations", type=int, required=True, help="number of iterations to run")
    parser.add_argument("--stop_at_step", type=int, default=0, help="stop early at this step (with a final val), keeping the lr schedule of --num_iterations. 0 disables")
    # optimization
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="learning rate warmup iterations")
    parser.add_argument("--warmup_iters", type=int, default=0, help="learning rate warmup iterations, not needed due to the use of RAdam optimizer")
    parser.add_argument("--learning_rate_decay_frac", type=float, default=1.0, help="learning rate sinusoidal decay fraction, 0.1 means 10%% of the initial learning rate at the end of training")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="weight decay")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="maximum gradient magnitude")
    # evaluation
    parser.add_argument("--min_val_tokens", type=int, default=None, help="minimum number of tokens for validation")
    parser.add_argument("--val_tokens", type=int, default=None, help="number of tokens for validation")
    parser.add_argument("--max_val_tokens", type=int, default=None, help="maximum number of tokens for validation")
    parser.add_argument("--val_tokens_padding", type=int, default=1_000_000, help="Number of tokens between validation and training data")
    parser.add_argument("--val_loss_every", type=int, default=0, help="every how mant steps to evaluate val loss?")
    parser.add_argument("--sample_every", type=int, default=0, help="how often to sample from the model?")
    # debugging
    parser.add_argument("--overfit_single_batch", type=bool, default=0, help="overfit just one batch of data")
    # numerics
    parser.add_argument("--tensorcores", action=argparse.BooleanOptionalAction, help="use tensorcores")
    # memory management
    parser.add_argument("--device", type=str, default="", help="by default we autodetect, or set it here")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, help="torch.compile the model")
    parser.add_argument("--dtype", type=str, default="float32", help="float32|float16|bfloat16")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for weight init. The data order is deterministic regardless (the dataset is not shuffled), so this is the only source of run-to-run variation")
    # Checkpoint Arguments
    parser.add_argument("--checkpoint", type=str, default=None, help="path to the checkpoint to load from")
    parser.add_argument("--checkpoint_args", action=argparse.BooleanOptionalAction, help="load args from the checkpoint")
    parser.add_argument("--reset_steps", action=argparse.BooleanOptionalAction, help="reset the steps in the checkpoint to 0 (affect lr scheduling)")
    parser.add_argument("--reset_data", action=argparse.BooleanOptionalAction, help="when resuming from a checkpoint, restart the data stream from the first shard instead of fast-forwarding to the checkpoint step (needed when the previous run already consumed the dataset)")

    args = parser.parse_args()

    args.theta_beta_trainable = bool(args.theta_beta_trainable)
    args.theta_alpha_trainable = bool(args.theta_alpha_trainable)
    args.theta_mu_trainable = bool(args.theta_mu_trainable)
    

    if args.checkpoint is not None:
        # load the checkpoint
        print0(f"Loading checkpoint from {args.checkpoint}")
        if not os.path.exists(args.checkpoint):
            raise FileNotFoundError(f"Checkpoint {args.checkpoint} does not exist")
        if args.checkpoint_args:
            checkpoint_dir = args.checkpoint
            with open(os.path.join(args.checkpoint, "args.json"), "r") as f:
                ckpt_args = json.load(f)["args"]
            for k, v in ckpt_args.items():
                setattr(args, k, v)
            args.checkpoint = checkpoint_dir

    # args error checking and convenience variables
    batch_size, seq_len = args.batch_size, args.sequence_length
    assert args.dtype in {"float32", "float16", "bfloat16"}
    # assert args.model_size in {"l6", "l8", "l12", "l15", "l18", "l24"}
    assert args.position_encoding in {"rotary", "rotary_ssmax", "sinusoidal", "sinusoidal_ssmax", 
                                      "alibi", "alibi_ssmax", "bam", "bam_ssmax", "nope", "nope_ssmax", 
                                      "cabam", "cabam_ssmax", "cabam_gated_ssmax", "cabam_wnorm_ssmax", "cabam_wnorm",
                                      "dape_alibi", "dape_alibi_noresid", "cope",
                                      "dape_alibi_ssmax", "cope_ssmax", "dape_alibi_ssmax_pein", "dape_alibi_eq2", "cable",
                                      "nape_ssmax", "kerple_ssmax", "cable_ssmax", "dape_kerple_ssmax"}
    # assert only one of min_tokens_per_step, tokens_per_step, max_tokens_per_step is set
    assert sum([args.min_tokens_per_step is not None, 
                args.tokens_per_step is not None, 
                args.max_tokens_per_step is not None]) == 1, "only one of min_tokens_per_step, tokens_per_step, max_tokens_per_step can be set"
    assert sum([args.max_val_tokens is not None, 
                args.val_tokens is not None, 
                args.min_val_tokens is not None]) <= 1, "only one of max_val_tokens, val_tokens, min_val_tokens can be set"

    if args.prior_lr is None:
        args.prior_lr = args.learning_rate

    # set up DDP (distributed data parallel). torchrun sets this env variable
    ddp = int(os.environ.get('RANK', -1)) != -1 # is this a ddp run?
    if ddp:
        # use of DDP atm demands CUDA, we set the device appropriately according to rank
        assert torch.cuda.is_available(), "for now i think we need CUDA for DDP"
        init_process_group(backend='nccl')
        ddp_rank = int(os.environ['RANK'])
        ddp_local_rank = int(os.environ['LOCAL_RANK'])
        ddp_world_size = int(os.environ['WORLD_SIZE'])
        device = f'cuda:{ddp_local_rank}'
        torch.cuda.set_device(device)
    else:
        ddp_rank = 0
        ddp_local_rank = 0
        ddp_world_size = 1
        # select the device
        if args.device:
            # provided explicitly by the user
            device = args.device
        else:
            # attempt to autodetect the device
            device = "cpu"
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
    # ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = get_execution_vars(device=args.device)
    print(f"using device: {device}")
    device_type = 'cuda' if 'cuda' in device else 'cpu'

    # calculate gradient accumulation from the desired total batch size and the current run configuration
    
    tokens_per_fwdbwd = int(batch_size * seq_len * ddp_world_size)
    if args.min_tokens_per_step is not None:
        grad_accum_steps = round_to_multiple(args.min_tokens_per_step, multiple=tokens_per_fwdbwd, up=True) // tokens_per_fwdbwd
    elif args.tokens_per_step is not None:
        grad_accum_steps = args.tokens_per_step // tokens_per_fwdbwd
        assert args.tokens_per_step % tokens_per_fwdbwd == 0, f"tokens_per_step {args.tokens_per_step} must be a multiple of {tokens_per_fwdbwd}"
    elif args.max_tokens_per_step is not None:
        grad_accum_steps = round_to_multiple(args.max_tokens_per_step, multiple=tokens_per_fwdbwd, down=True) // tokens_per_fwdbwd
    tokens_per_batch = tokens_per_fwdbwd * grad_accum_steps
    print0(f"Tokens per Forward Pass:                       {tokens_per_fwdbwd:16,}")
    print0(f"Tokens per Batch:                              {tokens_per_batch:16,}")
    print0(f"=> calculated gradient accumulation steps:     {grad_accum_steps:16,}")

    if args.val_tokens is not None:
        val_tokens = args.val_tokens
    elif args.max_val_tokens is not None:
        val_tokens = round_to_multiple(args.max_val_tokens, multiple=tokens_per_fwdbwd, up=False)
    elif args.min_val_tokens is not None:
        val_tokens = round_to_multiple(args.min_val_tokens, multiple=tokens_per_fwdbwd, up=True)
    else:
        val_tokens = 3_932_160
    args.val_tokens = val_tokens
    print0(f"Validation Tokens:                             {val_tokens:16,}")


    # set up a context manager following the desired dtype and device
    ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[args.dtype]
    ctx = torch.autocast(device_type=device_type, dtype=ptdtype) if (device_type == "cuda") else nullcontext()

    # rng / reproducibility
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    # set the torch precision mode to use TensorFloat32 (TF32) for matmuls
    # docs https://pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html
    if args.tensorcores:
        torch.set_float32_matmul_precision('high')

    # -------------------------------------------------------------------------
    ModelArgs, Transformer = {
        "sinusoidal":       (SinusoidalModelArgs,   SinusoidalTransformer        ),
        "sinusoidal_ssmax": (SinusoidalSSMaxModelArgs, SinusoidalSSMaxTransformer),
        "rotary":           (RotaryModelArgs,       RotaryTransformer            ),
        "rotary_ssmax":     (RotarySSMaxModelArgs,  RotarySSMaxTransformer       ),
        "alibi":            (ALiBiModelArgs,        ALiBiTransformer             ),
        "alibi_ssmax":      (ALiBiSSMaxModelArgs,   ALiBiSSMaxTransformer        ),
        "bam":              (BATModelArgs,          BATransformer                ),
        "bam_ssmax":        (SSMaxBATModelArgs,     SSMaxBATransformer           ),
        "nope":             (NoPEModelArgs,         NoPETransformer              ),
        "nope_ssmax":       (NoPESSMaxModelArgs,    NoPESSMaxTransformer         ),
        "cabam":            (CABAMModelArgs,        CABAMTransformer             ),
        "cabam_ssmax":      (CABAMModelArgs,        CABAMTransformer             ),
        "cabam_gated_ssmax":(CABAMGatedModelArgs,   CABAMGatedTransformer        ),
        "cabam_wnorm_ssmax":(CABAMWNormModelArgs,   CABAMWNormTransformer        ),
        "cabam_wnorm":      (CABAMWNormNoSSModelArgs, CABAMWNormNoSSTransformer  ),
        "dape_alibi":       (DAPEALiBiModelArgs,    DAPEALiBiTransformer         ),
        "cope":             (CoPEModelArgs,         CoPETransformer              ),
        "cable":            (CABLEModelArgs,        CABLETransformer             ),
        "cable_ssmax":      (CABLESSMaxModelArgs,   CABLESSMaxTransformer        ),
        "nape_ssmax":       (ALiBiSSMaxModelArgs,   ALiBiSSMaxTransformer        ),
        "kerple_ssmax":     (KerpleSSMaxModelArgs,  KerpleSSMaxTransformer       ),
        "dape_kerple_ssmax": (DAPEKerpleSSMaxModelArgs, DAPEKerpleSSMaxTransformer),
        "cope_ssmax":       (CoPESSMaxModelArgs,    CoPESSMaxTransformer         ),
        "dape_alibi_noresid": (DAPEALiBiModelArgs,  DAPEALiBiNoResidTransformer  ),
        "dape_alibi_eq2":   (DAPEALiBiEq2ModelArgs, DAPEALiBiEq2Transformer      ),
        "dape_alibi_ssmax": (DAPEALiBiSSMaxModelArgs, DAPEALiBiSSMaxTransformer  ),
        "dape_alibi_ssmax_pein": (DAPEALiBiSSMaxPEInModelArgs, DAPEALiBiSSMaxPEInTransformer),
    }[args.position_encoding]

    # init the model
    model_config = {
        "l6":  ModelArgs(dim=512,  n_layers=6,  n_heads=16, ffn_dim_multiplier=2),
        "l8":  ModelArgs(dim=768,  n_layers=8,  n_heads=16, ffn_dim_multiplier=2),
        "l12": ModelArgs(dim=768,  n_layers=12, n_heads=16, ffn_dim_multiplier=2),
        "l15": ModelArgs(dim=1152, n_layers=15, n_heads=24, ffn_dim_multiplier=2),
        "l18": ModelArgs(dim=1536, n_layers=18, n_heads=32, ffn_dim_multiplier=2),
        "l24": ModelArgs(dim=2048, n_layers=24, n_heads=64, ffn_dim_multiplier=2),
        # 1.1B do paper do BAM (Tabela 1): 15 camadas, hidden 2048, 32 cabecas, FFN 4x2048, sem GQA. Usar --learning_rate 3e-4
        "bam1b": ModelArgs(dim=2048, n_layers=15, n_heads=32, ffn_dim_multiplier=4),
        # "llama1b": ModelArgs(dim=2048, n_layers=16, n_heads=32, ffn_dim_multiplier=4),
        "llama1b": ModelArgs(dim=2048, n_layers=16, n_heads=32, ffn_dim_multiplier=4,   n_kv_heads=8),
        "llama8b": ModelArgs(dim=4096, n_layers=32, n_heads=32, ffn_dim_multiplier=3.5, n_kv_heads=8),

        "l14.0": ModelArgs(dim=1536, n_layers=14, n_heads=48, ffn_dim_multiplier=2),
        "l14.1": ModelArgs(dim=1536, n_layers=14, n_heads=32, ffn_dim_multiplier=2),
        "l14.2": ModelArgs(dim=1536, n_layers=14, n_heads=24, ffn_dim_multiplier=2),
        "l14.3": ModelArgs(dim=1536, n_layers=14, n_heads=16, ffn_dim_multiplier=2),
        "l14.4": ModelArgs(dim=1536, n_layers=14, n_heads=12, ffn_dim_multiplier=2),
    }[args.model_size]
    model_config.max_seq_len = seq_len
    model_config.max_batch_size = batch_size
    if "bam" in args.position_encoding:
        model_config.thata_beta_init = args.thata_beta_init
        model_config.theta_alpha_init = args.theta_alpha_init
        model_config.theta_mu_init = args.theta_mu_init
        model_config.train_theta_beta = args.theta_beta_trainable
        model_config.train_theta_alpha = args.theta_alpha_trainable
        model_config.train_theta_mu = args.theta_mu_trainable
        model_config.global_positional_encoding = args.global_prior
    if args.position_encoding in {"cabam_wnorm_ssmax", "cabam_wnorm"}:
        model_config.prior_gain_init = args.prior_gain_init
        model_config.prior_dir_init = args.prior_dir_init
        model_config.prior_beta_max = args.prior_beta_max
        model_config.prior_static = args.prior_static
        model_config.softmax_eps = args.softmax_eps
        model_config.prior_pow_clamp = args.prior_pow_clamp
        model_config.prior_norm_clamp = args.prior_norm_clamp
    if args.position_encoding == "cabam_gated_ssmax":
        model_config.alpha_scale_init = args.alpha_scale_init
        model_config.beta_scale_init = args.beta_scale_init
        model_config.prior_clamp = args.prior_clamp
    if "ssmax" in args.position_encoding:
        model_config.seq_scale = not args.no_seq_scale
    if args.position_encoding in {"cope", "dape_alibi", "dape_alibi_noresid", "cope_ssmax", "dape_alibi_ssmax", "dape_alibi_ssmax_pein", "dape_alibi_eq2", "dape_kerple_ssmax"}:
        model_config.grad_checkpoint = bool(args.grad_checkpoint)
    if args.position_encoding in {"dape_alibi", "dape_alibi_noresid", "dape_alibi_ssmax", "dape_alibi_ssmax_pein", "dape_alibi_eq2", "dape_kerple_ssmax"}:
        model_config.dape_mlp_width = args.dape_mlp_width
    if args.position_encoding == "dape_kerple_ssmax":
        model_config.dape_residual = not args.dape_no_residual
    if args.position_encoding == "nape_ssmax":
        # NAPE: por padrao metade das cabecas com ALiBi (primeiras) e metade NoPE
        model_config.nape_alibi_heads = args.nape_alibi_heads if args.nape_alibi_heads > 0 else model_config.n_heads // 2
    if args.position_encoding in {"cope", "cope_ssmax"}:
        model_config.cope_npos_max = args.cope_npos_max
        model_config.cope_gate_mode = args.cope_gate_mode
        model_config.cope_share_layers = not args.cope_no_share_layers

    model = Transformer(model_config)
    if args.checkpoint is not None:
        print0(f"Loading model from checkpoint {args.checkpoint}")
        model_path = os.path.join(args.checkpoint, "model.pt")
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        print0("Model loaded successfully.")

    param_count = sum(p.numel() for p in model.parameters())
    embed_param_count = sum(p.numel() for p in model.tok_embeddings.parameters())
    print0()
    print0(f"Parameters:                                    {param_count:16,}")
    print0(f"Non-Embedding Parameters:                      {param_count - embed_param_count:16,}")
    print0()
    model.train()
    model = model.to(device)
    if args.compile:
        if hasattr(config, "coordinate_descent_tuning"):
            config.coordinate_descent_tuning = True # suggested by @Chillee
        print0("Compiling the Model...")
        model = torch.compile(model)

    # -------------------------------------------------------------------------
    # Our own version of a simple DistributedDataLoader

    # load tokens
    dataset = DistributedShardedDataset(args.dataset, batch_size, seq_len, ddp_rank, ddp_world_size, grad_accum_steps, 
                                        val_tokens=val_tokens, val_tokens_padding=args.val_tokens_padding)
    dataset_args = dataset.get_args()
    val_dataset = dataset.get_val_dataset(device=device)
    train_loader = torch.utils.data.DataLoader(dataset, num_workers=1, batch_size=None, prefetch_factor=4, pin_memory=True, pin_memory_device=device)
    num_iterations = args.num_iterations
    # print(f"Dataset Iterations: {dataset_args.iterations:16,}")
    print(f"Total Training Iterations: {num_iterations:16,}")


    # -------------------------------------------------------------------------
    # main training loop

    # here we wrap model into DDP container
    if ddp:
        model = DDP(model, device_ids=[ddp_local_rank])
    raw_model = model.module if ddp else model # always contains the "raw" unwrapped model
    raw_model = raw_model._orig_mod if args.compile else model

    stat_monitor = PriorStatMonitor(raw_model, device) # monitor the max of |alpha|, |beta|, |mu| for BAM
    
    # init the optimizer
    # optimizer = torch.optim.AdamW(raw_model.parameters(), lr=args.learning_rate, 
    #                               betas=(0.9, 0.95), weight_decay=args.weight_decay,
    #                               fused=('fused' in inspect.signature(torch.optim.AdamW).parameters and device_type == 'cuda')
    # )
    # param_dict = {pn: p for pn, p in model.module.named_parameters() if p.requires_grad}
    # optim_groups = [
    #     {'params': [p for n, p in param_dict.items() if p.dim() >= 2], 'weight_decay': args.weight_decay},
    #     {'params': [p for n, p in param_dict.items() if p.dim() < 2], 'weight_decay': 0.0}
    # ]
    param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
    _is_prior_scale = lambda n: n.endswith('alpha_scale') or n.endswith('beta_scale') or n.endswith('.gain')
    _prior_scale_wd = args.prior_scale_weight_decay if args.prior_scale_weight_decay is not None else args.prior_weight_decay
    _dirs = {id(m.weight) for m in model.modules() if type(m).__name__ == 'NormLinear'}
    _is_dir = lambda p: id(p) in _dirs
    _body  = lambda n: 'prior' not in n
    optim_groups = [
        {'params': [p for n, p in param_dict.items() if _body(n) and not _is_dir(p) and p.squeeze().dim() >= 2], 'weight_decay': args.weight_decay,
         'init_lr': args.learning_rate, 'lr': args.learning_rate},
        {'params': [p for n, p in param_dict.items() if _body(n) and not _is_dir(p) and p.squeeze().dim() <  2], 'weight_decay': 0.0,
         'init_lr': args.learning_rate, 'lr': args.learning_rate},
        {'params': [p for n, p in param_dict.items() if not _body(n) and not _is_dir(p) and not _is_prior_scale(n)], 'weight_decay': args.prior_weight_decay,
         'init_lr': args.prior_lr, 'lr': args.prior_lr},
        {'params': [p for n, p in param_dict.items() if not _body(n) and not _is_dir(p) and     _is_prior_scale(n)], 'weight_decay': _prior_scale_wd,
         'init_lr': args.prior_lr, 'lr': args.prior_lr},
        {'params': [p for n, p in param_dict.items() if _body(n)     and _is_dir(p)], 'weight_decay': 0.0,
         'init_lr': args.learning_rate, 'lr': args.learning_rate},
        {'params': [p for n, p in param_dict.items() if not _body(n) and _is_dir(p)], 'weight_decay': 0.0,
         'init_lr': args.prior_lr, 'lr': args.prior_lr},
    ]
    optim_groups = [g for g in optim_groups if g['params']]
    optimizer = torch.optim.RAdam(optim_groups, betas=(0.9, 0.95), weight_decay=args.weight_decay, decoupled_weight_decay=True)
    # optimizer = torch.optim.AdamW(optim_groups, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    checkpoint_step = -1
    if args.checkpoint is not None:
        print0(f"Loading optimizer state from checkpoint {args.checkpoint}")
        optimizer_path = os.path.join(args.checkpoint, "optimizer.pt")
        opt_dict = torch.load(optimizer_path, map_location='cpu')

        if len(opt_dict['param_groups']) != len(optimizer.param_groups):
            kept = [g for g in opt_dict['param_groups'] if g['params']]
            if len(kept) == len(optimizer.param_groups):
                print0(f"Checkpoint has {len(opt_dict['param_groups'])} optimizer param groups, "
                       f"this run builds {len(optimizer.param_groups)}: dropping "
                       f"{len(opt_dict['param_groups']) - len(kept)} empty group(s) from the checkpoint")
                opt_dict['param_groups'] = kept

        # load_state_dict restores the SAVED param_group hyperparameters on top
        # of the ones we just built, so init_lr/lr/weight_decay silently revert
        # to whatever the checkpointed run used and this run's --learning_rate,
        # --prior_lr and --weight_decay are ignored (set_lr schedules off
        # init_lr, so the whole LR curve comes from the old run). Keep the
        # optimizer STATE (moments, step count) but re-apply this run's
        # hyperparameters. For a plain resume these are identical, so nothing
        # changes; it only matters for fine-tuning at a different LR.
        intended_groups = [{'init_lr': g['init_lr'], 'lr': g['lr'], 'weight_decay': g['weight_decay']}
                           for g in optimizer.param_groups]
        optimizer.load_state_dict(opt_dict)
        for group, intended in zip(optimizer.param_groups, intended_groups):
            group.update(intended)
        print0(f"Optimizer hyperparameters set from this run's args: "
               f"init_lr={[g['init_lr'] for g in optimizer.param_groups]}, "
               f"weight_decay={[g['weight_decay'] for g in optimizer.param_groups]}")


        for key in opt_dict['state']:
            if checkpoint_step == -1:
                checkpoint_step = opt_dict['state'][key]['step']
            if opt_dict['state'][key]['step'] != opt_dict['state'][0]['step']:
                raise ValueError(f"Optimizer state is not consistent, step mismatch: {opt_dict['state'][key]['step']} != {opt_dict['state'][0]['step']}")
        checkpoint_step = checkpoint_step.int().item()
        del opt_dict
        print0("Optimizer state loaded successfully.")

    step_correction = 0
    if args.reset_steps and (args.checkpoint is not None):
        step_correction = checkpoint_step if checkpoint_step >= 0 else 0
        # num_iterations += step_correction

    # How many steps of the data stream to fast-forward past before training.
    # Normally this is the checkpoint's step, so a resumed run picks up the
    # data exactly where it stopped. That only works while the dataset still
    # has unseen tokens left: a full pretraining run consumes essentially all
    # of FineWeb 10B, so a short fine-tune appended to it would hit
    # StopIteration mid-run. --reset_data restarts the stream from shard 0
    # instead (validation tokens stay excluded either way, see
    # DistributedShardedDataset.reset).
    data_start_step = 0 if args.reset_data else checkpoint_step
    if args.reset_data and (args.checkpoint is not None):
        print0(f"--reset_data: restarting the data stream from shard 0 (checkpoint step was {checkpoint_step})")


    # learning rate decay scheduler (cosine with warmup)
    def get_lr(it):
        min_lr = args.learning_rate * args.learning_rate_decay_frac
        # 1) linear warmup for warmup_iters steps
        if it < args.warmup_iters:
            return args.learning_rate * (it+1) / args.warmup_iters
        # 2) if it > lr_decay_iters, return min learning rate
        if it > num_iterations:
            return min_lr
        # 3) in between, use cosine decay down to min learning rate
        decay_ratio = (it - args.warmup_iters) / (num_iterations - args.warmup_iters)
        assert 0 <= decay_ratio <= 1
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff starts at 1 and goes to 0
        return min_lr + coeff * (args.learning_rate - min_lr)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    timings = []
    norm = -1.0   # dummy value to print in inference-only mode
    # monitor0 = StateMonitor(log_dir=args.log_dir, model_type=args.model_size, rank=ddp_rank, 
    #                         num_iterations=num_iterations, val_tokens=dataset.val_tokens,
    #                         tokens_per_batch=tokens_per_batch, model=raw_model)
    
    # def __init__(self, args, dataset_args, model_args, model, rank=0):
    monitor0 = StateMonitor(args, dataset_args, model_config, raw_model, optimizer, step_correction, rank=ddp_rank)
                            
    _ptrace = [] if (args.param_trace and ddp_rank == 0) else None
    _prior_trace = [] if (args.prior_trace and ddp_rank == 0) else None
    _probe_batch = None

    # for step in range(args.num_iterations + 1):
    for step, batches in enumerate(train_loader):
        if step < data_start_step:
            continue

        t0 = time.time()
        last_step = (step == num_iterations + step_correction)
        # --stop_at_step encerra cedo (com val final) sem mexer no cronograma de lr,
        # que continua sendo o de --num_iterations. Usado nos smokes de estabilidade.
        if args.stop_at_step > 0 and step == args.stop_at_step + step_correction:
            last_step = True

        # once in a while evaluate the validation dataset
        if (args.val_loss_every > 0 \
            and (step % args.val_loss_every == 0 or last_step)) \
            and (val_dataset is not None):
            model.eval()
            # checkpoint(model, rank=ddp_rank)
            # val_dataset.reset()
            with torch.no_grad():
                val_loss = 0.0
                for input_ids, seq_codes, targets in val_dataset:
                    logits = model(input_ids, seq_codes=seq_codes)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
                    val_loss += loss.item()
                val_loss /= len(val_dataset)
            if ddp:
                val_loss = torch.tensor(val_loss).to(device)
                dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
                val_loss /= ddp_world_size
                val_loss = val_loss.item()
            # log to console and to file
            monitor0.log_val(step, val_loss)
            if not val_loss == val_loss:
                print0("NaN Loss, Stop Training")
                break

        # once in a while perform model inference on the master process
        if (args.sample_every > 0 \
            and (step % args.sample_every == 0 or last_step)) \
            and ddp_local_rank == 0:
            model.eval()
            prompts: List[str] = [
        "Clearly, the meaning of life is",
        "Simply put, the theory of relativity states that",
        """The repo llm.c on GitHub is""",
        """Translate English to French:

        sea otter => loutre de mer
        peppermint => menthe poivrée
        plush girafe => girafe peluche
        cheese =>""",
            ]
            if args.use_hf:
                prompt_tokens = [model.tokenizer(x).input_ids for x in prompts]
            else:  # Meta
                prompt_tokens = [model.tokenizer.encode(x, bos=True, eos=False) for x in prompts]

            generation_tokens = model.generate(prompt_tokens, max_gen_len=64, temperature=0.6, top_p=0.9, echo=False)
            results = [{"generation": model.tokenizer.decode(t)} for t in generation_tokens]
            for prompt, result in zip(prompts, results):
                print(prompt, end="")
                print(f"{result['generation']}")
                print("\n==================================\n")

        # bit confusing: we want to make sure to eval and sample on 0th iteration
        # but also after the very last iteration. so we loop for step <= num_iterations
        # instead of just < num_iterations (one extra due to <=), only to do
        # the validation/sampling one last time, and then we break right here as we're done.
        if last_step:
            break

        # --------------- TRAINING SECTION BEGIN -----------------
        model.train()
        optimizer.zero_grad(set_to_none=True)
        # if we are trying to overfit a single batch, we reset the loader here
        if args.overfit_single_batch:
            train_loader.reset()
        # micro-batch loop where we do gradient accumulation to reach desired total batch size
        lossf = 0.0 # for getting the mean loss (as simple float) over the accumulation steps
        stat_monitor.reset() # reset the BAM prior monitor for this step
        _probe_rec = {} if _ptrace is not None else None
        for micro_step, (input_ids, seq_codes, targets) in enumerate(batches):
            input_ids, seq_codes, targets = input_ids.to(device), seq_codes.to(device), targets.to(device)
            if _ptrace is not None and _probe_batch is None and micro_step == 0:
                _probe_batch = (input_ids[:2].clone(), seq_codes[:2].clone(),
                                targets[:2].clone())
            # input_ids, targets = input_ids.to(device), targets.to(device)
            if ddp:
                # we want only the last micro-step to sync grads in a DDP model
                # the official way to do this is with model.no_sync(), but that is a
                # context manager that bloats the code, so we just toggle this variable
                model.require_backward_grad_sync = (micro_step == grad_accum_steps - 1)
            # forward pass
            with ctx:
                logits = model(input_ids, seq_codes=seq_codes)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
                # we have to scale the loss to account for gradient accumulation,
                # because the gradients just add on each successive backward().
                # addition of gradients corresponds to a SUM in the objective, but
                # instead of a SUM we want MEAN, so we scale the loss here
                loss = loss / grad_accum_steps
                lossf += loss.detach() # keep track of the mean loss
            # backward pass
            loss.backward()
        if ddp:
            dist.all_reduce(lossf, op=dist.ReduceOp.AVG)
        lossf = lossf.item()
        # (14/12) Teste de grad accumulation/DDP: so com CABAM_GRADDUMP=<dir> no ambiente.
        # Grava, por rank, o grad ja sincronizado (pre-clip) no step 0 e um resumo dos params a cada step.
        _gd = os.environ.get("CABAM_GRADDUMP", "")
        if _gd:
            os.makedirs(_gd, exist_ok=True)
            if step == 0:
                torch.save({n: p.grad.detach().float().cpu() for n, p in raw_model.named_parameters() if p.grad is not None},
                           os.path.join(_gd, f"grad_step0_rank{ddp_rank}.pt"))
                torch.save({"lossf": lossf, "grad_accum_steps": grad_accum_steps, "world": ddp_world_size},
                           os.path.join(_gd, f"meta_rank{ddp_rank}.pt"))
        
        # --- diagnóstico: grad só dos parâmetros do prior (pré-clip) ---
        with torch.no_grad():
            prior_sq   = torch.zeros((), device=device)
            prior_max  = torch.zeros((), device=device)
            prior_finite = True
            for _n, _p in raw_model.named_parameters():
                if 'prior' in _n and _p.grad is not None:
                    _g = _p.grad.detach()
                    prior_finite = prior_finite and bool(torch.isfinite(_g).all())
                    prior_sq  += _g.float().pow(2).sum()
                    prior_max  = torch.maximum(prior_max, _g.abs().max())
            prior_grad_norm = prior_sq.sqrt()
            
            
        if _ptrace is not None and _probe_batch is not None:
            _pb_i, _pb_c, _pb_t = _probe_batch
            _PEIN_PROBE["on"] = True
            _PEIN_PROBE["rec"] = _probe_rec
            try:
                with ctx:
                    _plogits = raw_model(_pb_i, seq_codes=_pb_c)
                    _ploss = F.cross_entropy(_plogits.view(-1, _plogits.size(-1)),
                                             _pb_t.view(-1), ignore_index=-1)
                torch.autograd.grad(_ploss, [raw_model.tok_embeddings.weight])
            except Exception as _e:
                _probe_rec["erro"] = repr(_e)
            finally:
                _PEIN_PROBE["on"] = False
                _PEIN_PROBE["rec"] = None
                _plogits = _ploss = None

        if _ptrace is not None:
            with torch.no_grad():
                _rec = {"step": step, "loss": lossf, "seq_scale": {}, "seq_scale_grad": {}, "grad_rms": {}}
                _sq = 0.0
                for _n, _p in raw_model.named_parameters():
                    if _p.grad is None:
                        continue
                    _g = _p.grad.detach().float()
                    _sq += float(_g.pow(2).sum())
                    _rec["grad_rms"][_n] = float(_g.pow(2).mean().sqrt())
                    if _n.endswith("seq_scale"):
                        _rec["seq_scale"][_n] = _p.detach().float().reshape(-1).cpu().clone()
                        _rec["seq_scale_grad"][_n] = _g.reshape(-1).cpu().clone()
                _rec["total_grad_norm_preclip"] = _sq ** 0.5
                _rec["probe"] = {k: dict(v) for k, v in (_probe_rec or {}).items()}
                _rec["w_rms"] = {
                    _n: float(_p.detach().float().pow(2).mean().sqrt())
                    for _n, _p in raw_model.named_parameters()
                    if ("dape.mlp" in _n or _n.endswith("seq_scale")
                        or _n.endswith("wq.weight") or _n.endswith("wo.weight"))
                }
                _ptrace.append(_rec)
            torch.save(_ptrace, args.param_trace)

        _PEIN_PROBE["on"] = False
        _PEIN_PROBE["rec"] = None

        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        # # determine and set the learning rate for this iteration
        optimizer = set_lr(optimizer, step-step_correction, num_iterations, args)
        # lr = get_lr(step)
        # all_lrs = set()
        # for param_group in optimizer.param_groups:
        #     # param_group['lr'] = lr
        #     # print(param_group['lr'], end='\t')
        #     all_lrs.add(param_group['lr'])
        # print(all_lrs)

        
        # step the optimizer
        # if lossf == lossf: # check for NaN
        
        # diagnóstico: print do monitor de estatísticas do prior
        print0(f"[prior] step {step} | {stat_monitor.report()} | "
       f"grad_norm {prior_grad_norm.item():.3e} | grad_max {prior_max.item():.3e} | "
       f"finite {prior_finite} | total_norm {norm.item():.3e}")
        if _prior_trace is not None:
            _prior_trace.append({"step": step, "loss": lossf, "total_norm": norm.item(), **getattr(stat_monitor, "last_signed", {})})
            torch.save(_prior_trace, args.prior_trace)
        
        if lossf == lossf and norm == norm: # check for NaN
            optimizer.step()
            if os.environ.get("CABAM_GRADDUMP", ""):
                torch.save({n: p.detach().float().cpu() for n, p in raw_model.named_parameters()},
                           os.path.join(os.environ["CABAM_GRADDUMP"], f"params_step{step}_rank{ddp_rank}.pt"))
        else:
            print0("NaN Loss, Stop Training")
            if _ptrace is not None:
                torch.save(_ptrace, args.param_trace)
            break

        # --------------- TRAINING SECTION END -------------------
        # everything that follows now is just diagnostics, prints, logging, etc.

        # wait on the CPU for all device work to end so we get accurate per-iteration timings below
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()

        # log
        monitor0.log(step, lossf, norm, compute_radam_lr(optimizer))
        
    monitor0.save_model()
    monitor0.save_optimizer()
    monitor0.max_memory()

    # once in a while evaluate the validation dataset
    if (args.val_loss_every > 0) and (val_dataset is not None):
        model.eval()
        # checkpoint(model, rank=ddp_rank)
        # val_dataset.reset()
        with torch.no_grad():
            val_loss = 0.0
            for input_ids, seq_codes, targets in val_dataset:
                logits = model(input_ids, seq_codes=seq_codes)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
                val_loss += loss.item()
            val_loss /= len(val_dataset)
            if ddp:
                val_loss = torch.tensor(val_loss).to(device)
                dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
                val_loss /= ddp_world_size
                val_loss = val_loss.item()
        # log to console and to file
        monitor0.log_val(step+1, val_loss)


    # -------------------------------------------------------------------------
    # clean up nice
    if ddp:
        destroy_process_group()
