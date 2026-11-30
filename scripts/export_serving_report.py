"""Export aggregate serving-path results for the pinned real-data comparison.

    python scripts/export_serving_report.py artifacts/serving-v1 reports/serving-v1.json
"""
import json
import sys
from pathlib import Path

from fraudrisk.provenance import read_json, sha256_file


def export(artifact_dir: Path, destination: Path) -> None:
    archived = read_json(Path(__file__).resolve().parents[1] / "reports/heldout_results.json")
    frozen = read_json(artifact_dir / "frozen_config.json")
    metrics = read_json(artifact_dir / "test_metrics.json")
    selection = read_json(artifact_dir / "threshold_selection_validation.json")
    config = read_json(artifact_dir / "model_config.json")
    if frozen.get("scoring_mode") != "single_row_v1" or frozen["data_sha256"] != archived["dataset"]["source_sha256"]:
        raise ValueError("expected a serving-v1 run on the pinned dataset")
    if metrics["frozen_config_sha256"] != sha256_file(artifact_dir / "frozen_config.json"):
        raise ValueError("test metrics do not match this freeze")
    report = {
        "attribution": archived["attribution"],
        "dataset": archived["dataset"],
        "dependency_versions": config["dependency_versions"],
        "scoring_mode": frozen["scoring_mode"],
        "model_sha256": frozen["model_sha256"],
        "split_membership_sha256": frozen["split_membership_sha256"],
        "frozen_config_sha256": metrics["frozen_config_sha256"],
        "frozen_at_utc": frozen["frozen_at_utc"],
        "evaluated_at_utc": metrics["evaluated_at_utc"],
        "validation_selection": {name: selection[name] for name in ("model", "baseline")},
        "populations": {
            name: {k: values[k] for k in ("n_rows", "label", "model", "constant_score_baseline")}
            for name, values in metrics["populations"].items()
        },
        "selection_rule": metrics["selection_rule"],
        "archived_batch_report_sha256": sha256_file(Path(__file__).resolve().parents[1] / "reports/heldout_results.json"),
    }
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
