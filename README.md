# Calibration Temperature Study

Minimal, dependency-free Python reproduction script for post-hoc temperature scaling on an overconfident binary classifier.

## Claim
Applying scalar temperature scaling (`T = 1.5`) on held-out validation logits reduces Expected Calibration Error (ECE) and Brier score while preserving classification accuracy (`0.7917`).

## Run
```bash
python3 main.py
```
