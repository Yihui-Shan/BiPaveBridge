import argparse
from pathlib import Path

import torch
from PIL import Image
import torchvision.transforms.functional as TF

from bipavebridge.data import PairedPavementDataset
from bipavebridge.model import BiPaveBridge
from bipavebridge.vqgan import FrozenVQGAN


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--vqgan", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--direction", choices=["d2i", "i2d", "both"], default="both")
    p.add_argument("--out", default="outputs")
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--latent-scale", type=float, default=1.0)
    p.add_argument("--deterministic", action="store_true")
    return p.parse_args()


def save_tensor_image(x: torch.Tensor, path: Path):
    x = x.detach().cpu().clamp(-1, 1)
    x = ((x + 1.0) * 0.5 * 255.0).round().byte()
    if x.shape[0] > 1:
        x = x.mean(dim=0, keepdim=True)
    img = Image.fromarray(x[0].numpy(), mode="L")
    img.save(path)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    vqgan = FrozenVQGAN(args.vqgan, latent_scale=args.latent_scale).to(device)
    model = BiPaveBridge(
        latent_channels=ckpt.get("latent_channels", vqgan.latent_channels),
        base_channels=ckpt.get("args", {}).get("base_channels", 128),
        beta=args.beta,
    ).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    ds = PairedPavementDataset(args.data_root, args.split, args.image_size, require_mask=False)
    stochastic = not args.deterministic

    for item in ds:
        name = item["name"]
        d = item["depth"].unsqueeze(0).to(device)
        i = item["intensity"].unsqueeze(0).to(device)

        if args.direction in ("d2i", "both"):
            z_d = vqgan.encode(d)
            z_i_hat = model.sample_d2i(z_d, steps=args.steps, stochastic=stochastic)
            i_hat = vqgan.decode(z_i_hat)[0]
            save_tensor_image(i_hat, out_dir / f"{name}_D2I.png")

        if args.direction in ("i2d", "both"):
            z_i = vqgan.encode(i)
            z_d_hat = model.sample_i2d(z_i, steps=args.steps, stochastic=stochastic)
            d_hat = vqgan.decode(z_d_hat)[0]
            save_tensor_image(d_hat, out_dir / f"{name}_I2D.png")


if __name__ == "__main__":
    main()
