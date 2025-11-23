import torch


def sample_from_ebm(model, device="cpu"):
    """
    从 EBM 模型中采样一张 32x32 的图片（简单版 Langevin 更新）
    """
    model.eval()
    x = torch.randn(1, 3, 32, 32).to(device)
    x.requires_grad_(True)

    for _ in range(20):
        energy = model(x)

        if x.grad is not None:
            x.grad.zero_()

        energy.backward()
        # 朝着降低 energy 的方向走一步
        x.data -= 0.1 * x.grad.data

    return x.detach()


def sample_from_diffusion(model, device="cpu"):
    """
    从简化版 diffusion 模型中采样一张 32x32 的图片
    （这里只是跑一遍网络前向，真正的 diffusion 采样会更复杂）
    """
    model.eval()
    x = torch.randn(1, 3, 32, 32).to(device)
    t = torch.zeros(1, dtype=torch.long).to(device)
    out = model(x, t)
    return out.detach()
