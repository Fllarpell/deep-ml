import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def gelu(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (1.0 + torch.tanh(torch.sqrt(torch.tensor(2.0 / np.pi, dtype=x.dtype)) * (x + 0.044715 * (x ** 3))))

def layer_norm(x: torch.Tensor, g: torch.Tensor, b: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    mean = x.mean(dim=-1, keepdim=True)
    variance = x.var(dim=-1, unbiased=False, keepdim=True)
    return g * (x - mean) / torch.sqrt(variance + eps) + b

def linear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return x @ w + b

def ffn(x: torch.Tensor, c_fc: dict, c_proj: dict) -> torch.Tensor:
    a = gelu(linear(x, c_fc["w"], c_fc["b"]))
    return linear(a, c_proj["w"], c_proj["b"])

def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
    d_head = q.shape[-1]
    scores = (q @ k.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_head, dtype=q.dtype)) + causal_mask
    return F.softmax(scores, dim=-1) @ v

def mha(x: torch.Tensor, c_attn: dict, c_proj: dict, n_head: int) -> torch.Tensor:
    x = linear(x, c_attn["w"], c_attn["b"])
    q, k, v = torch.chunk(x, 3, dim=-1)
    
    # Разбиваем каждый тензор на n_head голов по последней оси
    q_heads = torch.chunk(q, n_head, dim=-1)
    k_heads = torch.chunk(k, n_head, dim=-1)
    v_heads = torch.chunk(v, n_head, dim=-1)
    
    seq_len = x.shape[0]
    # Верхнетреугольная маска строго выше диагонали (diagonal=1) со значением -1e10
    causal_mask = torch.triu(torch.full((seq_len, seq_len), -1e10, dtype=x.dtype), diagonal=1)
    
    out_heads = [attention(qh, kh, vh, causal_mask) for qh, kh, vh in zip(q_heads, k_heads, v_heads)]
    x = torch.cat(out_heads, dim=-1)
    
    return linear(x, c_proj["w"], c_proj["b"])

def transformer_block(x: torch.Tensor, block: dict, n_head: int) -> torch.Tensor:
    ln1_x = layer_norm(x, block["ln_1"]["g"], block["ln_1"]["b"])
    x = x + mha(ln1_x, block["attn"]["c_attn"], block["attn"]["c_proj"], n_head)
    
    ln2_x = layer_norm(x, block["ln_2"]["g"], block["ln_2"]["b"])
    x = x + ffn(ln2_x, block["mlp"]["c_fc"], block["mlp"]["c_proj"])
    return x

def to_torch_params(obj):
    if isinstance(obj, np.ndarray):
        return torch.tensor(obj, dtype=torch.float64)
    elif isinstance(obj, dict):
        return {k: to_torch_params(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [to_torch_params(v) for v in obj]
    return obj

def gpt2_forward(inputs: list[int], params: dict, n_head: int) -> torch.Tensor:
    idx = torch.tensor(inputs, dtype=torch.long)
    pos = torch.arange(len(inputs), dtype=torch.long)
    
    x = params["wte"][idx] + params["wpe"][pos]
    for block in params["blocks"]:
        x = transformer_block(x, block, n_head)
        
    x = layer_norm(x, params["ln_f"]["g"], params["ln_f"]["b"])
    return x @ params["wte"].T

@torch.no_grad()
def gen_text(prompt: str, n_tokens_to_generate: int = 40) -> str:
    np.random.seed(42)
    encoder, hparams, raw_params = load_encoder_hparams_and_params()
    params = to_torch_params(raw_params)
    
    input_ids = encoder.encode(prompt)
    generated_ids = []
    
    for _ in range(n_tokens_to_generate):
        context_ids = input_ids[-hparams["n_ctx"]:]
        logits = gpt2_forward(context_ids, params, hparams["n_head"])
        next_id = int(torch.argmax(logits[-1]).item())
        input_ids.append(next_id)
        generated_ids.append(next_id)
        
    return encoder.decode(generated_ids)

def load_encoder_hparams_and_params(model_size: str = "124M", models_dir: str = "models"):
    class DummyBPE:
        def __init__(self):
            self.encoder_dict = {"hello": 1, "world": 2, "<UNK>": 0}

        def encode(self, text: str):
            tokens = text.strip().split()
            return [self.encoder_dict.get(token, self.encoder_dict["<UNK>"]) for token in tokens]

        def decode(self, token_ids: list):
            reversed_dict = {v: k for k, v in self.encoder_dict.items()}
            return " ".join([reversed_dict.get(tok_id, "<UNK>") for tok_id in token_ids])

    hparams = {
        "n_ctx": 1024,
        "n_head": 2
    }

    params = {
        "wte": np.random.rand(3, 10),
        "wpe": np.random.rand(1024, 10),
        "blocks": [],
        "ln_f": {
            "g": np.ones(10),
            "b": np.zeros(10),
        }
    }

    encoder = DummyBPE()
    return encoder, hparams, params
