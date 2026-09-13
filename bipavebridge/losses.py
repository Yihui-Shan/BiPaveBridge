import torch
import torch.nn as nn
import torch.nn.functional as F


class SobelGradient(nn.Module):
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        ky = kx.t()
        self.register_buffer("kx", kx[None, None])
        self.register_buffer("ky", ky[None, None])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c = x.shape[1]
        kx = self.kx.expand(c, 1, 3, 3)
        ky = self.ky.expand(c, 1, 3, 3)
        gx = F.conv2d(x, kx, padding=1, groups=c)
        gy = F.conv2d(x, ky, padding=1, groups=c)
        return gx, gy


def gradient_magnitude(gx: torch.Tensor, gy: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.sqrt(gx.square() + gy.square() + eps)


def normalize_map(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dims = tuple(range(1, x.ndim))
    x_min = x.amin(dim=dims, keepdim=True)
    x_max = x.amax(dim=dims, keepdim=True)
    return (x - x_min) / (x_max - x_min + eps)


class DirectionalRegularization(nn.Module):
    """Implements Eq. (9) in the revised paper.

    L_bg  = || (1-Y)(1-M_D) * grad(I_hat) ||_1
    L_def = || (1+alpha Y) * (grad(D_hat) - grad(D)) ||_1
    """

    def __init__(self, alpha: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.sobel = SobelGradient()

    def forward(
        self,
        d_real: torch.Tensor,
        i_hat: torch.Tensor,
        d_hat: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Make mask channel-compatible.
        if mask.shape[1] == 1 and d_real.shape[1] > 1:
            mask = mask.repeat(1, d_real.shape[1], 1, 1)
        if mask.shape[-2:] != d_real.shape[-2:]:
            mask = F.interpolate(mask, size=d_real.shape[-2:], mode="nearest")

        d_gx, d_gy = self.sobel(d_real)
        i_gx, i_gy = self.sobel(i_hat)
        dh_gx, dh_gy = self.sobel(d_hat)

        m_d = normalize_map(gradient_magnitude(d_gx, d_gy))
        i_grad = gradient_magnitude(i_gx, i_gy)

        l_bg = ((1.0 - mask) * (1.0 - m_d) * i_grad).abs().mean()

        weight = 1.0 + self.alpha * mask
        # Vector gradient matching, safer than rewarding arbitrarily large gradients.
        l_def = 0.5 * (
            (weight * (dh_gx - d_gx)).abs().mean()
            + (weight * (dh_gy - d_gy)).abs().mean()
        )
        return l_bg, l_def
