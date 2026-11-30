import torch
import torch.nn.functional as F
from typing import Tuple

def compute_qkv(X: torch.Tensor, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute Query, Key, and Value matrices.
    """
    X = X.to(dtype=torch.float64)
    Q = X @ W_q.to(dtype=torch.float64)
    K = X @ W_k.to(dtype=torch.float64)
    V = X @ W_v.to(dtype=torch.float64)

    return Q, K, V

def self_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Compute scaled dot-product self-attention.
    """
    Q = Q.to(dtype=torch.float64)
    K = K.to(dtype=torch.float64)
    V = V.to(dtype=torch.float64)
    
    d_k = K.shape[-1]
    scores = (Q @ K.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k, dtype=Q.dtype, device=Q.device))
    
    attention_weights = F.softmax(scores, dim=-1)
    
    return attention_weights @ V

def multi_head_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, n_heads: int) -> torch.Tensor:
    """
    Compute multi-head attention.
    """
    Q_heads = torch.chunk(Q, n_heads, dim=-1)
    K_heads = torch.chunk(K, n_heads, dim=-1)
    V_heads = torch.chunk(V, n_heads, dim=-1)
    
    head_outputs = [
        self_attention(q_h, k_h, v_h)
        for q_h, k_h, v_h in zip(Q_heads, K_heads, V_heads)
    ]
    
    return torch.cat(head_outputs, dim=-1)
