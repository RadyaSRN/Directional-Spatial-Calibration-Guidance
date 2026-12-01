# Directional Spatial Calibration Guidance

Directional Spatial Calibration Guidance (DSCG) is a training-free modification
of classifier-free guidance (CFG) for flow-matching text-to-image models. It
changes how the guidance residual is applied at each spatial position of the
latent, while keeping the overall guidance strength of CFG. DSCG uses the same
two model evaluations per sampling step as CFG, so its cost is close to that of
standard CFG. This repository contains the implementation developed for my
bachelor's thesis at MIPT.

## Method

At sampling step $i$ and spatial position $p$, the guidance residual is
$g_{i,p} = v_{c,i,p} - v_{u,i,p}$, where $v_c$ and $v_u$ are the conditional and
unconditional velocity predictions. Standard CFG uses
$v^{\mathrm{CFG}} = v_c + \lambda g$ with $\lambda = s - 1$ for a single global
guidance scale $s$. My analysis of the guidance residual showed that its energy
is distributed unevenly across spatial positions and that a substantial part of
it can be parallel to the conditional prediction. DSCG uses both observations.

1. The residual at each position is split into a component parallel to
   $v_{c,i,p}$ and an orthogonal component,
   $g_{i,p} = g^{\parallel}_{i,p} + g^{\perp}_{i,p}$.
2. A local risk score $z_{i,p} = a_{i,p} r_{i,p}$ is computed for each position.
   Here $a_{i,p}$ is the non-negative cosine similarity between $g_{i,p}$ and
   $v_{c,i,p}$, and $r_{i,p} \in [0, 1]$ is the percentile rank of the local
   residual norm within the image.
3. The parallel component is attenuated where the risk is high,
   $\tilde g_{i,p} = g^{\perp}_{i,p} + \rho_{i,p} g^{\parallel}_{i,p}$ with
   $\rho_{i,p} = \mathrm{clip}_{[\rho_{\min}, 1]}(1 - \alpha z_{i,p})$.
   The orthogonal component is left unchanged.
4. The modified residual is rescaled to the root mean square of the original
   residual, and the sampler uses $v^{\mathrm{DSCG}} = v_c + \lambda \hat g$.

In this way the global scale of the guidance stays at the CFG level, and only its
local directional structure changes. All experiments use $\alpha = 0.75$ and
$\rho_{\min} = 0.35$. These values were selected on a separate set of 200 MS COCO
validation prompts that does not overlap with the evaluation prompts.

## Results

DSCG was compared with CFG and Rectified-CFG++ on Stable Diffusion 3.5 Medium
(40 sampling steps, $s = 4.5$) and FLUX.2 [klein] 4B Base (50 steps, $s = 4.0$).
The evaluation used all 400 unique prompts from the HPDv3 test split at
$1024 \times 1024$ resolution. For each prompt, all methods started from the same
initial latent. The table reports the mean score over the 400 images, and higher
is better for every metric. The best value for each model is shown in bold.

| Model | Method | HPSv3 ↑ | PickScore ↑ | CLIPScore ↑ |
|---|---|---|---|---|
| SD 3.5 Medium | CFG | 9.4941 | 22.5060 | 27.0345 |
| | Rectified-CFG++ | 9.3551 | 22.4466 | **27.1444** |
| | DSCG | **9.5485** | **22.5190** | 27.0402 |
| FLUX.2 [klein] 4B Base | CFG | 9.8596 | 22.3774 | 26.8648 |
| | Rectified-CFG++ | 9.8276 | 22.3566 | 26.8492 |
| | DSCG | **9.8724** | **22.3837** | **26.8701** |

On both models DSCG obtains the best HPSv3 and PickScore. On FLUX.2 [klein] 4B
Base it also obtains the best CLIPScore, while on SD 3.5 Medium Rectified-CFG++
has the highest CLIPScore. DSCG does not add model evaluations. Rectified-CFG++
needs three model predictions per step instead of two.

The figure below shows the three metrics on SD 3.5 Medium as a function of the
guidance scale $s$. The advantage of DSCG in HPSv3 is preserved as the
guidance scale changes, including at the main setting $s = 4.5$.

<p align="center">
  <img src="assets/metrics_by_scale.png" width="640" alt="HPSv3, PickScore and CLIPScore as functions of the guidance scale for CFG, Rectified-CFG++ and DSCG on SD 3.5 Medium">
</p>

### Visual comparison

The examples below were generated with SD 3.5 Medium at $s = 8.5$. The three
methods in each row share the same prompt and the same initial latent. The
columns are CFG, Rectified-CFG++ and DSCG, from left to right.

<p align="center">
  <img src="assets/visual_comparison.jpg" width="720" alt="Images generated with CFG, Rectified-CFG++ and DSCG for four prompts">
</p>

The prompts, from top to bottom, are taken from the HPDv3 test split.

1. Painting of a boy sitting with a puppy.
2. A motor yacht sails on a wavy sea under a cloudy sky.
3. The image captures a beautiful bride in her wedding attire, standing near a window with a thoughtful expression (shortened).
4. Black and white cat stretches on a tiled patio.

## Installation

```bash
pip install -e .
```

For the diffusers example:

```bash
pip install -e ".[examples]"
```

## Usage

```python
from dscg import dscg_guidance

v_used = dscg_guidance(
    v_cond=v_cond,
    v_uncond=v_uncond,
    guidance_scale=4.5,
    alpha=0.75,
    rho_min=0.35,
)
```

The default formulation is conditional-anchored:

```text
v_used = v_cond + (guidance_scale - 1) * calibrated_residual
```

Supported tensor layouts:

```text
[B, C, H, W]  spatial latent tensors
[B, P, C]     packed latent tensors
```

## Single-GPU generation example

```bash
python examples/diffusers_sd35_single_gpu.py \
  --method dscg \
  --prompt "a cinematic photo of a red tram in winter" \
  --guidance-scale 4.5 \
  --num-steps 40 \
  --seed 0 \
  --output outputs/dscg_tram.png
```

CFG baseline:

```bash
python examples/diffusers_sd35_single_gpu.py \
  --method cfg \
  --prompt "a cinematic photo of a red tram in winter" \
  --guidance-scale 4.5 \
  --num-steps 40 \
  --seed 0 \
  --output outputs/cfg_tram.png
```

To save tensors for factor measurements:

```bash
python examples/diffusers_sd35_single_gpu.py \
  --method dscg \
  --prompt "a cinematic photo of a red tram in winter" \
  --guidance-scale 4.5 \
  --num-steps 40 \
  --seed 0 \
  --output outputs/dscg_tram.png \
  --save-forward-tensors outputs/dscg_tram_forward.pt
```

## Guidance factors

The package measures four per-step factors:

```text
top10_energy_share       energy share in the strongest 10% spatial positions
parallel_energy_share    energy share parallel to the conditional prediction
hotspot_iou_top10        top-10% hotspot IoU between adjacent steps
sideways_energy_share    energy transverse to the previous latent movement
```

From Python:

```python
from dscg import compute_guidance_factors

factors = compute_guidance_factors(
    v_cond=v_cond_steps,
    v_uncond=v_uncond_steps,
    v_used=v_used_steps,
    x=latents_before_step,
    sigmas=sigmas,
)
```

From a saved tensor payload:

```bash
python examples/measure_factors_from_saved_tensors.py \
  --input outputs/dscg_tram_forward.pt \
  --output outputs/dscg_tram_factors.csv
```

The expected `.pt` payload keys are:

```text
v_cond, v_uncond, v_used
```

Optional keys:

```text
x or x_i
sigmas or sigma
```
