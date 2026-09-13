import argparse
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from bipavebridge.data import PairedPavementDataset
from bipavebridge.losses import DirectionalRegularization
from bipavebridge.model import BiPaveBridge
from bipavebridge.vqgan import FrozenVQGAN


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--vqgan", required=True, help="diffusers VQModel path or HF repo")
    p.add_argument("--out", default="runs/bipavebridge")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--train-steps", type=int, default=1000)
    p.add_argument("--base-channels", type=int, default=128)
    p.add_argument("--lambda-end", type=float, default=1.0)
    p.add_argument("--lambda-bg", type=float, default=0.1)
    p.add_argument("--lambda-def", type=float, default=0.1)
    p.add_argument("--alpha", type=float, default=2.0)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--latent-scale", type=float, default=1.0)
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--save-every", type=int, default=10)
    return p.parse_args()


def save_ckpt(path, model, opt, scheduler, epoch, args, latent_channels):
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "latent_channels": latent_channels,
            "args": vars(args),
        },
        path,
    )


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = PairedPavementDataset(args.data_root, "train", args.image_size, require_mask=True)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.workers > 0,
    )

    vqgan = FrozenVQGAN(args.vqgan, latent_scale=args.latent_scale).to(device)
    model = BiPaveBridge(
        latent_channels=vqgan.latent_channels,
        base_channels=args.base_channels,
        beta=args.beta,
    ).to(device)
    reg = DirectionalRegularization(alpha=args.alpha).to(device)

    opt = AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4)
    scheduler = CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = GradScaler(enabled=(args.amp and device.type == "cuda"))

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = {"loss": 0.0, "bridge": 0.0, "end": 0.0, "bg": 0.0, "def": 0.0}

        pbar = tqdm(loader, desc=f"epoch {epoch}/{args.epochs}")
        for batch in pbar:
            d = batch["depth"].to(device, non_blocking=True)
            i = batch["intensity"].to(device, non_blocking=True)
            y = batch["mask"].to(device, non_blocking=True)

            z_d = vqgan.encode(d)
            z_i = vqgan.encode(i)

            # Paper: k ~ U{1,...,999}, t = k/1000.
            bsz = z_d.shape[0]
            k = torch.randint(1, args.train_steps, (bsz,), device=device)
            t = k.float() / float(args.train_steps)

            opt.zero_grad(set_to_none=True)
            with autocast(enabled=(args.amp and device.type == "cuda")):
                out = model.training_forward(z_d, z_i, t)

                l_delta = F.mse_loss(out["delta_hat"], out["delta"])
                l_noise = F.mse_loss(out["noise_hat"], out["noise"])
                l_bridge = l_delta + l_noise
                l_end = F.l1_loss(out["z_d_hat"], z_d) + F.l1_loss(out["z_i_hat"], z_i)

                # Decode reconstructed endpoints for image-space directional losses.
                d_hat = vqgan.decode(out["z_d_hat"])
                i_hat = vqgan.decode(out["z_i_hat"])
                l_bg, l_def = reg(d_real=d, i_hat=i_hat, d_hat=d_hat, mask=y)

                loss = (
                    l_bridge
                    + args.lambda_end * l_end
                    + args.lambda_bg * l_bg
                    + args.lambda_def * l_def
                )

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            vals = {
                "loss": loss.detach().item(),
                "bridge": l_bridge.detach().item(),
                "end": l_end.detach().item(),
                "bg": l_bg.detach().item(),
                "def": l_def.detach().item(),
            }
            for k_, v_ in vals.items():
                running[k_] += v_
            n = max(1, pbar.n + 1)
            pbar.set_postfix({k_: f"{running[k_] / n:.4f}" for k_ in running})

        scheduler.step()

        if epoch % args.save_every == 0 or epoch == args.epochs:
            save_ckpt(
                out_dir / f"epoch_{epoch:04d}.pt",
                model,
                opt,
                scheduler,
                epoch,
                args,
                vqgan.latent_channels,
            )


if __name__ == "__main__":
    main()
