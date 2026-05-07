# LeRobot Plain LAM Policy

Installable third-party LeRobot policy package that adds a continuous latent
action model under `policy.type=lam_plain`.

This is a direct `lam_lapa`-style clone with the same pairwise reconstruction
setup and bottleneck geometry, but without vector quantization or a codebook.

The installable package name is `lerobot_policy_lam_plain`.

## Install

```bash
conda run -n rlfv pip install -e .
```

## Smoke check

```bash
conda run -n rlfv python scripts/check_available.py
```

## Example train command

```bash
lerobot-train \
  --policy.push_to_hub=false \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --policy.type=lam_plain \
  --policy.camera_key=observation.images.image \
  --policy.future_frames=10 \
  --batch_size=8 \
  --steps=200
```

## Notes

- `policy.type` is `lam_plain`.
- This is a training-only policy. `select_action` is intentionally unsupported.
- The dataset `action` field is still present in standard LeRobot batches, but it is
  ignored by the LAM loss.
- The temporal offset is controlled by `policy.future_frames` or `policy.future_seconds`.
- Latent export is continuous-only and writes `continuous_vector_latents`.
- The bottleneck shape is controlled by `code_seq_len` and `quant_dim`, so the
  continuous latent tensor has shape `[B, code_seq_len, quant_dim]`.
