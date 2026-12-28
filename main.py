import json
from pathlib import Path

from calibration import evaluate_temperature
from config_schema import NUM_BINS_KEY, TEMPERATURE_GRID_KEY


def main() -> None:
    config_path = Path(__file__).resolve().parent / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))

    # Legacy key name causes KeyError against config.json (expects TEMPERATURE_GRID_KEY).
    temperatures = config["temps"]
    num_bins = int(config.get(NUM_BINS_KEY, 5))

    sweep = [evaluate_temperature(float(t), num_bins=num_bins) for t in temperatures]
    best = min(sweep, key=lambda item: item["ece"])
    baseline = sweep[0]

    report = {
        "status": "ok",
        "experiment": config.get("experiment", "temperature_scaling_calibration"),
        "baseline_temperature": baseline["temperature"],
        "baseline_ece": baseline["ece"],
        "best_temperature": best["temperature"],
        "best_ece": best["ece"],
        "best_brier_score": best["brier_score"],
        "accuracy": best["accuracy"],
        "ece_reduction_pct": round((baseline["ece"] - best["ece"]) / baseline["ece"] * 100.0, 2),
        "sweep": sweep,
    }
    print(json.dumps(report, ensure_ascii=True, sort_keys=True))


if __name__ == "__main__":
    main()
