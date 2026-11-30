import torch

def softmax(t, dim):
    """Numerically stable softmax along dim.

    Args:
        t (torch.Tensor): input tensor
        dim (int): dimension along which to apply softmax

    Returns:
        torch.Tensor: tensor of same shape as t; slices along dim sum to 1
    """
    max_vals = torch.max(t, dim=dim, keepdim=True).values
    shifted = t - max_vals
    exp_t = torch.exp(shifted)

    return exp_t / torch.sum(exp_t, dim=dim, keepdim=True)
