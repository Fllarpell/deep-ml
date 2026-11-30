import numpy as np
def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x ** 3))))

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

def layer_norm(x, g, b, eps=1e-5):
    mean = np.mean(x, axis=-1, keepdims=True)
    variance = np.var(x, axis=-1, keepdims=True)
    return g * (x - mean) / np.sqrt(variance + eps) + b

def linear(x, w, b):
    return x @ w + b

def ffn(x, c_fc, c_proj):
    a = gelu(linear(x, c_fc["w"], c_fc["b"]))
    return linear(a, c_proj["w"], c_proj["b"])

def attention(q, k, v, causal_mask):
    d_head = q.shape[-1]
    scores = (q @ k.T) / np.sqrt(d_head) + causal_mask
    return softmax(scores) @ v

def mha(x, c_attn, c_proj, n_head):
    x = linear(x, c_attn["w"], c_attn["b"])
    qkv = np.split(x, 3, axis=-1)
    qkv_heads = [np.split(tensor, n_head, axis=-1) for tensor in qkv]
    
    seq_len = x.shape[0]
    causal_mask = (1.0 - np.tri(seq_len, dtype=x.dtype)) * -1e10
    
    out_heads = [attention(q, k, v, causal_mask) for q, k, v in zip(*qkv_heads)]
    x = np.hstack(out_heads)
    
    return linear(x, c_proj["w"], c_proj["b"])

def transformer_block(x, block, n_head):
    x = x + mha(layer_norm(x, **block["ln_1"]), block["attn"]["c_attn"], block["attn"]["c_proj"], n_head)
    x = x + ffn(layer_norm(x, **block["ln_2"]), block["mlp"]["c_fc"], block["mlp"]["c_proj"])
    return x

def gpt2_forward(inputs, wte, wpe, blocks, ln_f, n_head):
    x = wte[inputs] + wpe[range(len(inputs))]
    for block in blocks:
        x = transformer_block(x, block, n_head)
    x = layer_norm(x, **ln_f)
    return x @ wte.T

def gen_text(prompt: str, n_tokens_to_generate: int = 40):
    np.random.seed(42)
    encoder, hparams, params = load_encoder_hparams_and_params()
    
    input_ids = encoder.encode(prompt)
    generated_ids = []
    
    for _ in range(n_tokens_to_generate):
        context_ids = input_ids[-hparams["n_ctx"]:]
        logits = gpt2_forward(
            context_ids,
            params["wte"],
            params["wpe"],
            params["blocks"],
            params["ln_f"],
            hparams["n_head"]
        )
        next_id = int(np.argmax(logits[-1]))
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
        "blocks": [{
            "mlp": {
                "c_fc": {"w": np.random.rand(10, 20), "b": np.random.rand(20)},
                "c_proj": {"w": np.random.rand(20, 10), "b": np.random.rand(10)}
            },
            "attn": {
                "c_attn": {"w": np.random.rand(10, 30), "b": np.random.rand(30)},
                "c_proj": {"w": np.random.rand(10, 10), "b": np.random.rand(10)}
            },
            "ln_1": {"g": np.ones(10), "b": np.zeros(10)},
            "ln_2": {"g": np.ones(10), "b": np.zeros(10)},
        }],
        "ln_f": {
            "g": np.ones(10),
            "b": np.zeros(10),
        }
    }

    encoder = DummyBPE()
    return encoder, hparams, params