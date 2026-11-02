import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from einops import rearrange
from dataclasses import dataclass

@dataclass
class BrainCoTConfig:
    # ---------- model size ----------
    dim: int = 768
    hidden_dim: int = 3072
    n_layers: int = 12
    # ---------- attention ----------
    num_heads: int = 12
    num_key_value_heads: int = 2
    rope_base: float = 1e6
    max_seq_len: int = 2048
    # ---------- tokenizer / vocab ----------
    vocab_size: int = 151936
    start_latent_id: int = 151667
    end_latent_id: int = 151668
    # ---------- task ----------
    num_classes: int = 5

##----------------------------------------------------------------------------------------------------------------------
##----------------------------------------------MoE---------------------------------------------------------------------
class Gate(nn.Module):
    def __init__(self, dim, topk=2, n_routed_experts=8):
        super().__init__()
        self.dim = dim
        self.topk = topk
        self.n_routed_experts = n_routed_experts
        self.score_func = "softmax"
        self.route_scale = 1
        self.weight = nn.Parameter(torch.empty(n_routed_experts, dim))
        self.bias = nn.Parameter(torch.zeros(n_routed_experts))
        self.alpha = 0.0001
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor):
        scores = F.linear(x, self.weight)
        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1, dtype=torch.float32)
        else:
            scores = scores.sigmoid()
        original_scores = scores
        scores = scores + self.bias
        indices = torch.topk(scores, self.topk, dim=-1)[1]
        weights = original_scores.gather(1, indices)
        if self.score_func == "sigmoid":
            weights /= weights.sum(dim=-1, keepdim=True)
        weights *= self.route_scale
        # 计算辅助损失（如果 alpha > 0 且是训练阶段）
        if self.training and self.alpha > 0:
            mask_ce = F.one_hot(indices.view(-1), num_classes=self.n_routed_experts)
            ce = mask_ce.float().mean(0)  # 每个专家被选中的概率
            Pi = original_scores.mean(0)
            fi = ce * self.n_routed_experts
            aux_loss = (Pi * fi).sum() * self.alpha
        else:
            aux_loss = 0.0
        return weights.type_as(x), indices, aux_loss

class Expert(nn.Module):
    def __init__(self, dim: int, inter_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, inter_dim, bias=False)
        self.w2 = nn.Linear(inter_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, inter_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class MoE(nn.Module):
    def __init__(self, dim, moe_inter_dim, n_routed_experts=8, n_activated_experts=2, n_shared_experts=2):
        super().__init__()
        self.dim = dim
        self.n_routed_experts = n_routed_experts
        self.n_activated_experts = n_activated_experts
        self.gate = Gate(dim=dim, topk=n_activated_experts, n_routed_experts=n_routed_experts)
        self.experts = nn.ModuleList([Expert(dim, moe_inter_dim) for i in range(self.n_routed_experts)])
        self.shared_experts =Expert(dim, n_shared_experts * moe_inter_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.size()
        x = x.view(-1, self.dim)
        weights, indices, aux_loss = self.gate(x)
        y = torch.zeros_like(x)
        counts = torch.bincount(indices.flatten(), minlength=self.n_routed_experts).tolist()
        for i in range(0, self.n_routed_experts):
            if counts[i] == 0:
                continue
            expert = self.experts[i]
            idx, top = torch.where(indices == i)
            y[idx] += expert(x[idx]) * weights[idx, top, None]
        z = self.shared_experts(x)
        self.aux_loss = aux_loss
        return (y + z).view(shape)

##----------------------------------------------------------------------------------------------------------------------
##----------------------------------------------------------------------------------------------------------------------
class LayerNorm2D(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        mean = x.mean(dim=1, keepdim=True)
        var  = (x - mean).to(torch.float32).pow(2).mean(dim=1, keepdim=True)
        x_hat = (x - mean) / torch.sqrt(var.to(dtype) + self.eps)
        return x_hat * self.weight[:, None, None] + self.bias[:, None, None]

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return self.weight * self._norm(x.float()).type_as(x)

class MLP(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), rope_base: float = 1e5):
    freqs = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1)
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1)
    return freqs_cos, freqs_sin

def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    def rotate_half(x):
        return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)

    q_embed = (q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))
    k_embed = (k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))
    return q_embed, k_embed


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen, num_key_value_heads * n_rep, head_dim)
    )

class Attention(nn.Module):
    def __init__(self, dim, n_heads, num_key_value_heads, qk_norm=True):
        super().__init__()
        self.num_key_value_heads = num_key_value_heads
        self.n_local_heads = n_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = dim // n_heads
        self.q_proj = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, dim, bias=False)
        self.qk_norm = qk_norm
        if self.qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')

    def forward(self,x, position_embeddings=None, past_key_value=None, is_causal=True):
        bsz, q_len, _ = x.shape
        xq = self.q_proj(x).view(bsz, q_len, self.n_local_heads, self.head_dim)
        xk = self.k_proj(x).view(bsz, q_len, self.n_local_kv_heads, self.head_dim)
        xv = self.v_proj(x).view(bsz, q_len, self.n_local_kv_heads, self.head_dim)

        if self.qk_norm:
            xq, xk = self.q_norm(xq), self.k_norm(xk)

        past_len = 0
        if past_key_value is not None:
            past_len = past_key_value[0].shape[1]

        if position_embeddings is not None:
            cos, sin = position_embeddings
            xq, xk = apply_rotary_pos_emb(xq, xk, cos[past_len:past_len + q_len], sin[past_len:past_len + q_len])

        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv)

        xq = xq.transpose(1, 2)
        xk = repeat_kv(xk, self.n_rep).transpose(1, 2)
        xv = repeat_kv(xv, self.n_rep).transpose(1, 2)

        #if self.flash:
        #    output = F.scaled_dot_product_attention(xq, xk, xv, is_causal=is_causal)
        if self.flash:
            causal = is_causal and (past_key_value is None)  # 只有 prefill 才用 causal
            output = F.scaled_dot_product_attention(xq, xk, xv, is_causal=causal)
        else:
            scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if is_causal:
                k_len = scores.size(-1)
                q_idx = torch.arange(q_len, device=scores.device)[:, None]
                k_idx = torch.arange(k_len, device=scores.device)[None, :]
                mask = k_idx > (past_len + q_idx)
                scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))
            scores = F.softmax(scores.float(), dim=-1).type_as(xq)
            output = scores @ xv

        output = output.transpose(1, 2).reshape(bsz, q_len, -1)
        output = self.o_proj(output)
        return output, past_kv

class TransformerBlock(nn.Module):
    def __init__(self, dim, hidden_dim, num_heads=12, num_key_value_heads=2, use_moe=False):
        super(TransformerBlock, self).__init__()
        self.self_attn = Attention(dim=dim, n_heads=num_heads, num_key_value_heads=num_key_value_heads)
        if use_moe:
            self.mlp = MoE(dim=dim, moe_inter_dim=dim)
        else:
            self.mlp = MLP(dim=dim, hidden_dim=hidden_dim)
        self.input_norm = RMSNorm(dim)
        self.post_attention_layernorm = RMSNorm(dim)

    def forward(self, x, position_embeddings=None, past_key_value=None, is_causal=True):
        res = x
        x, present_key_value = self.self_attn(self.input_norm(x), position_embeddings, past_key_value, is_causal)
        x = x + res
        out = x + self.mlp(self.post_attention_layernorm(x))
        return out, present_key_value

class SignalTokenizer(nn.Module):
    def __init__(self, dim=768, patch_size=100):
        super().__init__()
        self.dim = dim
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(1, 25), padding=(0, 12), bias=False),
            LayerNorm2D(num_channels=32),
            nn.GELU(approximate="tanh"),
            nn.Conv2d(in_channels=32, out_channels=dim, kernel_size=(1, patch_size), stride=(1, patch_size), bias=False),
            LayerNorm2D(num_channels=dim),
            nn.GELU(approximate="tanh")
        )
        self.channel_attention = Attention(dim=dim, n_heads=16, num_key_value_heads=16, qk_norm=False)

    def forward(self, x):
        b, c, l = x.shape
        # ----------------------------------------Pre-process-----------------------------------------------------------
        x_mean = torch.mean(x, dim=-1, keepdim=True)
        x_std = torch.std(x, dim=-1, keepdim=True)
        x = (x - x_mean) / (x_std + 1e-6)
        remainder = 200 * math.ceil(l / 200) - l
        if remainder > 0:
            x = F.pad(x, (0, remainder), mode='constant', value=0)
        # --------------------------------------------------------------------------------------------------------------
        x_embedding = self.conv(x.unsqueeze(dim=1))
        b, d, c, n = x_embedding.shape
        x_embedding = rearrange(x_embedding, 'b d c n -> (b n) c d')
        res = x_embedding
        x_embedding, _ = self.channel_attention(x_embedding, is_causal=False)
        x_embedding = x_embedding + res
        x_embedding = rearrange(x_embedding, '(b n) c d -> b n c d', b=b, n=n, c=c, d=d)
        x_embedding = torch.mean(x_embedding, dim=2, keepdim=False)
        return x_embedding

class BrainCoT(nn.Module):
    def __init__(self, config: BrainCoTConfig):
        super(BrainCoT, self).__init__()
        self.config = config
        self.signal_tokenizer = SignalTokenizer(
            dim=config.dim
        )
        self.embedding = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList([
            TransformerBlock(
                dim=config.dim,
                hidden_dim=config.hidden_dim,
                num_heads=config.num_heads,
                num_key_value_heads=config.num_key_value_heads,
                use_moe=False
            ) if i < 2
            else TransformerBlock(
                dim=config.dim,
                hidden_dim=config.hidden_dim,
                num_heads=config.num_heads,
                num_key_value_heads=config.num_key_value_heads,
                use_moe=True
            )
            for i in range(config.n_layers)
        ])
        self.norm = RMSNorm(config.dim)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.embedding.weight = self.lm_head.weight  # tie weights
        self.start_latent_id = config.start_latent_id # <think>
        self.end_latent_id = config.end_latent_id # </think>
        freqs_cos, freqs_sin = precompute_freqs_cis(
            dim=config.dim // config.num_heads,
            end=config.max_seq_len,
            rope_base=config.rope_base
        )
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self, signal, input_ids=None, return_aux_loss=False):
        signal_embeds = self.signal_tokenizer(signal)
        if input_ids is not None:
            language_embeds = self.embedding(input_ids)
            hidden_states = torch.cat([signal_embeds, language_embeds], dim=1)
        else:
            hidden_states = signal_embeds
        position_embeddings = (self.freqs_cos, self.freqs_sin)
        for layer_idx, layer in enumerate(self.layers):
            hidden_states, _ = layer(hidden_states, position_embeddings)

        hidden_states = self.norm(hidden_states)
        if input_ids is not None:
            hidden_states = self.lm_head(hidden_states[:, signal_embeds.shape[1]:])
        if return_aux_loss:
            aux_loss = sum(
                layer.mlp.aux_loss
                for layer in self.layers
                if isinstance(layer.mlp, MoE)
            )
            return hidden_states, aux_loss

        return hidden_states

class BrainCoTClassifier(nn.Module):
    def __init__(self, config: BrainCoTConfig):
        super(BrainCoTClassifier, self).__init__()
        self.backbone = BrainCoT(config)
        self.classification_head = nn.Linear(config.dim, config.num_classes)

    def forward(self, x):
        hidden_states = self.backbone(x)
        hidden_states = torch.mean(hidden_states, dim=1, keepdim=False)
        pre = self.classification_head(hidden_states)
        return pre
