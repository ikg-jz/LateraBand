import torch

def entropy(alpha):
    a = alpha.squeeze()
    if a.numel() == 0:
        return torch.tensor(0.0, device=alpha.device, requires_grad=True)

    eps = 1e-8
    entropy = -torch.sum(a * torch.log(a + eps))

    return entropy

def entropy_loss(aux):
    entropy_loss_W = entropy(aux['b_W'])
    entropy_loss_L = entropy(aux['b_L'])
    entropy_loss_R = entropy(aux['b_R'])

    return entropy_loss_W + entropy_loss_L + entropy_loss_R

def consistency_loss(aux,target):
    """
    beta: [B,3]
    outputs: dict from CDMM
    """
    y_G = aux["y_G"]
    y_L = aux["y_L"]
    y_R = aux["y_R"]

    # KL divergence
    def kl(p, q):
        return torch.sum(p * torch.log((p + 1e-8) / (q + 1e-8)), dim=-1)

    kl_L = kl(y_L, y_G)
    kl_R = kl(y_R, y_G)

    if target.dim() > 1:
        target = target.squeeze(-1)
    is_nc = (target == 0).float()

    beta = aux["beta"]
    beta_L = beta[:, 1]
    beta_R = beta[:, 2]
    weighted_kl = beta_L * kl_L + beta_R * kl_R

    mask = 0.1 + 0.9 * is_nc

    loss = (weighted_kl * mask).mean()

    return loss