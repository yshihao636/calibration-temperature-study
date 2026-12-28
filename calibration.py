"""Pure-stdlib calibration metrics: accuracy, Brier score, and binned ECE."""

import math
from typing import Dict, List, Tuple

VALIDATION_LOGITS: List[Tuple[float, int]] = [
    (6.0, 1), (4.75, 1), (3.25, 1), (2.0, 1), (1.0, 1), (-0.75, 1),
    (5.25, 1), (3.75, 1), (2.25, 1), (2.75, 0), (1.5, 0), (-0.5, 0),
    (-1.75, 0), (-3.0, 0), (-4.5, 0), (-5.75, 0), (-3.5, 0), (-2.25, 0),
    (1.25, 1), (-1.0, 0), (4.25, 1), (-4.0, 0), (0.5, 0), (-0.25, 1),
]


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def evaluate_temperature(temperature: float, num_bins: int = 5) -> Dict[str, float]:
    probs = [sigmoid(z / temperature) for z, _ in VALIDATION_LOGITS]
    total = len(VALIDATION_LOGITS)
    accuracy = sum(
        1 for prob, (_, label) in zip(probs, VALIDATION_LOGITS)
        if (1 if prob >= 0.5 else 0) == label
    ) / total
    brier = sum((prob - label) ** 2 for prob, (_, label) in zip(probs, VALIDATION_LOGITS)) / total

    ece = 0.0
    for idx in range(num_bins):
        low = idx / num_bins
        high = (idx + 1) / num_bins
        bucket = []
        for prob, (_, label) in zip(probs, VALIDATION_LOGITS):
            conf = max(prob, 1.0 - prob)
            correct = 1.0 if ((1 if prob >= 0.5 else 0) == label) else 0.0
            if (low <= conf < high) or (idx == num_bins - 1 and conf == 1.0):
                bucket.append((conf, correct))
        if bucket:
            avg_conf = sum(c for c, _ in bucket) / len(bucket)
            avg_acc = sum(a for _, a in bucket) / len(bucket)
            ece += (len(bucket) / total) * abs(avg_acc - avg_conf)

    return {
        "temperature": temperature,
        "accuracy": round(accuracy, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
    }
