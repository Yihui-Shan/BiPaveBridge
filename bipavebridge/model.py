import torch
import torch.nn as nn

from .bridge import ConstantBridgeSchedule
from .unet import SharedBridgeUNet


class BiPaveBridge(nn.Module):
    def __init__(
        self,
        latent_channels: int,
        base_channels: int = 128,
        channel_mult=(1, 2, 4, 4),
        num_res_blocks: int = 2,
        beta: float = 1.0,
    ):
        super().__init__()
        self.schedule = ConstantBridgeSchedule(beta=beta)
        self.net = SharedBridgeUNet(
            in_channels=latent_channels,
            base_channels=base_channels,
            channel_mult=channel_mult,
            num_res_blocks=num_res_blocks,
        )

    def forward(self, z_t: torch.Tensor, t: torch.Tensor):
        return self.net(z_t, t)

    def training_forward(self, z_d: torch.Tensor, z_i: torch.Tensor, t: torch.Tensor):
        z_t, eps = self.schedule.sample_training_state(z_d, z_i, t)
        delta = z_i - z_d
        delta_hat, eps_hat = self.net(z_t, t)
        z_d_hat, z_i_hat = self.schedule.reconstruct_endpoints(z_t, t, delta_hat, eps_hat)
        return {
            "z_t": z_t,
            "noise": eps,
            "delta": delta,
            "delta_hat": delta_hat,
            "noise_hat": eps_hat,
            "z_d_hat": z_d_hat,
            "z_i_hat": z_i_hat,
        }

    @torch.no_grad()
    def sample_d2i(self, z_d: torch.Tensor, steps: int = 50, stochastic: bool = True):
        """Iterative endpoint-estimation sampling, Eq. (5)-(6)."""
        b = z_d.shape[0]
        device = z_d.device
        z = z_d.clone()
        times = torch.linspace(0.0, 1.0, steps + 1, device=device)
        z_i_hat = z_d.clone()

        for j in range(steps):
            t0 = times[j]
            s0 = times[j + 1]
            t = torch.full((b,), float(t0), device=device)
            s = torch.full((b,), float(s0), device=device)

            # Network was trained on k=1...999; clamp only the network-conditioning time.
            t_net = t.clamp(1.0 / 1000.0, 999.0 / 1000.0)
            delta_hat, eps_hat = self.net(z, t_net)
            _, z_i_hat = self.schedule.reconstruct_endpoints(z, t, delta_hat, eps_hat)

            if j < steps - 1:
                z = self.schedule.forward_transition(
                    z, z_d=z_d, z_i_hat=z_i_hat, t=t, s=s, stochastic=stochastic
                )
            else:
                z = z_i_hat
        return z

    @torch.no_grad()
    def sample_i2d(self, z_i: torch.Tensor, steps: int = 50, stochastic: bool = True):
        """Iterative endpoint-estimation sampling, Eq. (7)."""
        b = z_i.shape[0]
        device = z_i.device
        z = z_i.clone()
        times = torch.linspace(1.0, 0.0, steps + 1, device=device)
        z_d_hat = z_i.clone()

        for j in range(steps):
            t0 = times[j]
            s0 = times[j + 1]
            t = torch.full((b,), float(t0), device=device)
            s = torch.full((b,), float(s0), device=device)

            t_net = t.clamp(1.0 / 1000.0, 999.0 / 1000.0)
            delta_hat, eps_hat = self.net(z, t_net)
            z_d_hat, _ = self.schedule.reconstruct_endpoints(z, t, delta_hat, eps_hat)

            if j < steps - 1:
                z = self.schedule.reverse_transition(
                    z, z_d_hat=z_d_hat, z_i=z_i, t=t, s=s, stochastic=stochastic
                )
            else:
                z = z_d_hat
        return z
