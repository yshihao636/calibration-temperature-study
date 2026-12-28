# Calibration Temperature Study

> 此为 [ScholarAgent](https://github.com/yshihao636/ScholarAgent) 演示工作流的最小可控测试夹具，仅验证流程契约，不代表大规模真实基准。
> Minimal controlled test fixture for the [ScholarAgent](https://github.com/yshihao636/ScholarAgent) demo workflow (contract verification only, not a large-scale benchmark).

Minimal, dependency-free Python reproduction script for post-hoc temperature scaling on an overconfident binary classifier.

## Claim
Applying scalar temperature scaling (`T = 1.5`) on held-out validation logits reduces Expected Calibration Error (ECE) and Brier score while preserving classification accuracy (`0.7917`).

## Run
```bash
python3 main.py
```
