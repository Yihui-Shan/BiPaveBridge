import torch
import torch.nn as nn


class FrozenVQGAN(nn.Module):
    """Thin adapter around diffusers.VQModel.

    The paper specifies a pretrained, frozen VQGAN, but does not specify its
    exact checkpoint/configuration. This adapter keeps that component pluggable.

    A single VQGAN is intentionally shared by depth and intensity so bridge
    subtraction/interpolation occurs in one latent coordinate system.
    """

    def __init__(self, pretrained: str, latent_scale: float = 1.0):
        super().__init__()
        try:
            from diffusers import VQModel
        except ImportError as e:
            raise ImportError("Install diffusers to use FrozenVQGAN: pip install diffusers") from e

        self.model = VQModel.from_pretrained(pretrained)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.latent_scale = latent_scale
        self.latent_channels = int(getattr(self.model.config, "latent_channels", 3))
        self.in_channels = int(getattr(self.model.config, "in_channels", 3))
        self.out_channels = int(getattr(self.model.config, "out_channels", 3))

    def _adapt_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == self.in_channels:
            return x
        if x.shape[1] == 1 and self.in_channels == 3:
            return x.repeat(1, 3, 1, 1)
        raise ValueError(f"Cannot map {x.shape[1]} input channels to VQGAN {self.in_channels} channels")

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self._adapt_input(x)
        # Encoder is frozen; no gradient is required for real-image encoding.
        with torch.no_grad():
            z = self.model.encode(x).latents
        return z * self.latent_scale

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z = z / self.latent_scale
        # Do NOT use torch.no_grad here: image-space regularizers must backpropagate
        # through the frozen decoder to z.
        out = self.model.decode(z, force_not_quantize=True).sample
        if out.shape[1] == 3:
            out = out.mean(dim=1, keepdim=True)
        return out.clamp(-1.0, 1.0)
