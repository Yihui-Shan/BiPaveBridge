
## Data layout

```text
data/
  train/
    depth/
      0001.png
    intensity/
      0001.png
    mask/
      0001.png
  val/
    depth/
    intensity/
    mask/
  test/
    depth/
    intensity/
    mask/      # optional at inference
```

Files are matched by filename stem. Inputs are treated as grayscale, resized while preserving aspect ratio, and cropped to 512×512.

## Training

```bash
python train.py \
  --data-root /path/to/data \
  --vqgan /path/to/or-hf-id-of-vqmodel \
  --out runs/bipavebridge \
  --batch-size 8 \
  --epochs 200 \
  --lr 1e-4 \
  --image-size 512 \
  --train-steps 1000 \
  --lambda-bg 0.1 \
  --lambda-def 0.1 \
  --alpha 2.0 \
  --beta 1.0
```


```text
k ~ Uniform{1,...,999}
t = k / 1000
z_t = (1-t) z_D + t z_I + sqrt(t(1-t)) epsilon
```

for `beta_t = 1`.

## Inference

```bash
python sample.py \
  --data-root /path/to/data \
  --vqgan /path/to/or-hf-id-of-vqmodel \
  --checkpoint runs/bipavebridge/epoch_0200.pt \
  --steps 50 \
  --direction both \
  --out outputs
```

Add `--deterministic` to use posterior means instead of stochastic posterior samples.


### Bridge state

```text
z_t = (1-gamma_t) z_D + gamma_t z_I + rho_t epsilon
```

For the paper's constant schedule `beta_t=1`:

```text
gamma_t = t
rho_t^2 = t(1-t)
```

Implemented in `bipavebridge/bridge.py`.

### Dual-head parameterization

```text
f_theta(z_t,t) = (Delta_theta, epsilon_theta)
Delta = z_I - z_D
```

Endpoint reconstruction:

```text
z_D_hat = z_t - gamma_t Delta_theta - rho_t epsilon_theta
z_I_hat = z_t + (1-gamma_t) Delta_theta - rho_t epsilon_theta
```

Implemented in `bipavebridge/model.py` and `bipavebridge/unet.py`.

### Iterative endpoint estimation

D→I:

```text
z_I_hat^(t) = z_t + (1-gamma_t)Delta_theta - rho_t epsilon_theta
z_s ~ q(z_s | z_t, z_D, z_I_hat^(t)), s>t
```

I→D:

```text
z_D_hat^(t) = z_t - gamma_t Delta_theta - rho_t epsilon_theta
z_s ~ q(z_s | z_t, z_D_hat^(t), z_I), s<t
```

Implemented in `sample_d2i()` / `sample_i2d()`.

### Losses

```text
L_bridge = MSE(Delta_theta, Delta) + MSE(epsilon_theta, epsilon)
L_end    = L1(z_D_hat,z_D) + L1(z_I_hat,z_I)
L        = L_bridge + L_end + 0.1 L_bg + 0.1 L_def
```

The revised directional losses are implemented in `bipavebridge/losses.py` with `alpha=2`.
### Downstream validation
<img width="1413" height="1623" alt="segment" src="https://github.com/user-attachments/assets/9e8a20fc-ce17-4f49-9cdf-d8fb06e38d08" />
<img width="788" height="504" alt="ScreenShot_2026-12-03_142731_829" src="https://github.com/user-attachments/assets/2aea3dd6-0b0d-4d72-9e5b-ece58ed5d1a0" />

### Iterative Endpoint Estimation
<img width="816" height="340" alt="ScreenShot_2026-12-03_154933_534" src="https://github.com/user-attachments/assets/82f6d794-ab2b-4e1c-9e98-fa9a0b4698c4" />
Increasing the endpoint update frequency consistently improves translation quality in both directions. Compared with a fixed endpoint estimate, iterative refinement reduces accumulated sampling errors and progressively improves PSNR and LPIPS. The gains become smaller when the update frequency is sufficiently high, indicating that the endpoint estimates gradually stabilize along the sampling trajectory. Updating the endpoint at every step achieves the best overall performance and is therefore adopted in the full model.

### Sensitivity
<img width="810" height="540" alt="ScreenShot_2026-12-03_160339_184" src="https://github.com/user-attachments/assets/17b2056f-1488-46a7-a424-0b6b996e6f10" />
We independently vary while fixing the other to 0.1. As shown in Table, \(\lambda_{\rm bg}\) mainly affects D\(\rightarrow\)I, whereas \(\lambda_{\rm def}\) primarily influences I\(\rightarrow\)D. Both regularizers achieve the best overall performance around 0.1, which is used as the default setting.
