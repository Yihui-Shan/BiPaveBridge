import math
from dataclasses import dataclass

import torch


@dataclass
class ConstantBridgeSchedule:
    """Endpoint-conditioned Gaussian bridge with constant beta_t = beta.

    For beta=1:
        sigma_t^2 = t
        barsigma_t^2 = 1-t
        gamma_t = t
        rho_t^2 = t(1-t)
    """

    beta: float = 1.0

    def sigma2(self, t: torch.Tensor) -> torch.Tensor:
        return self.beta * t

    def barsigma2(self, t: torch.Tensor) -> torch.Tensor:
        return self.beta * (1.0 - t)

    def gamma(self, t: torch.Tensor) -> torch.Tensor:
        # Constant beta cancels in the ratio.
        return t

    def rho2(self, t: torch.Tensor) -> torch.Tensor:
        return self.beta * t * (1.0 - t)

    def rho(self, t: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(torch.clamp(self.rho2(t), min=0.0))

    @staticmethod
    def _expand(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        while x.ndim < ref.ndim:
            x = x.unsqueeze(-1)
        return x

    def mean(self, z_d: torch.Tensor, z_i: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        g = self._expand(self.gamma(t), z_d)
        return (1.0 - g) * z_d + g * z_i

    def sample_training_state(
        self,
        z_d: torch.Tensor,
        z_i: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if noise is None:
            noise = torch.randn_like(z_d)
        g = self._expand(self.gamma(t), z_d)
        r = self._expand(self.rho(t), z_d)
        z_t = (1.0 - g) * z_d + g * z_i + r * noise
        return z_t, noise

    def forward_transition(
        self,
        z_t: torch.Tensor,
        z_d: torch.Tensor,
        z_i_hat: torch.Tensor,
        t: torch.Tensor,
        s: torch.Tensor,
        stochastic: bool = True,
    ) -> torch.Tensor:
        """Sample q(z_s | z_t, z_D, z_I_hat), s > t.

        For constant beta, the Gaussian conditional is
          mu_s + ((1-s)/(1-t)) (z_t - mu_t)
        with variance beta * (1-s)(s-t)/(1-t).
        """
        eps = 1e-12
        mu_t = self.mean(z_d, z_i_hat, t)
        mu_s = self.mean(z_d, z_i_hat, s)

        coeff = (1.0 - s) / torch.clamp(1.0 - t, min=eps)
        var = self.beta * (1.0 - s) * (s - t) / torch.clamp(1.0 - t, min=eps)
        coeff = self._expand(coeff, z_t)
        var = self._expand(torch.clamp(var, min=0.0), z_t)
        mean = mu_s + coeff * (z_t - mu_t)
        if not stochastic:
            return mean
        return mean + torch.sqrt(var) * torch.randn_like(z_t)

    def reverse_transition(
        self,
        z_t: torch.Tensor,
        z_d_hat: torch.Tensor,
        z_i: torch.Tensor,
        t: torch.Tensor,
        s: torch.Tensor,
        stochastic: bool = True,
    ) -> torch.Tensor:
        """Sample q(z_s | z_t, z_D_hat, z_I), s < t.

        For constant beta, the Gaussian conditional is
          mu_s + (s/t) (z_t - mu_t)
        with variance beta * s(t-s)/t.
        """
        eps = 1e-12
        mu_t = self.mean(z_d_hat, z_i, t)
        mu_s = self.mean(z_d_hat, z_i, s)

        coeff = s / torch.clamp(t, min=eps)
        var = self.beta * s * (t - s) / torch.clamp(t, min=eps)
        coeff = self._expand(coeff, z_t)
        var = self._expand(torch.clamp(var, min=0.0), z_t)
        mean = mu_s + coeff * (z_t - mu_t)
        if not stochastic:
            return mean
        return mean + torch.sqrt(var) * torch.randn_like(z_t)

    def reconstruct_endpoints(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        delta_hat: torch.Tensor,
        noise_hat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g = self._expand(self.gamma(t), z_t)
        r = self._expand(self.rho(t), z_t)
        z_d_hat = z_t - g * delta_hat - r * noise_hat
        z_i_hat = z_t + (1.0 - g) * delta_hat - r * noise_hat
        return z_d_hat, z_i_hat
