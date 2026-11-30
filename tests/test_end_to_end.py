import json
import math

from mldp_fl.train import main

BASE = ["--synthetic", "--synthetic-samples", "300", "--image-size", "16", "--num-clients", "3",
        "--rounds", "2", "--batch-size", "16"]


def test_two_level_dp_run_writes_results(tmp_path):
    summary = main(BASE + ["--out", str(tmp_path), "--run-name", "both"])
    run = tmp_path / "both"
    rows = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
    assert [r["round"] for r in rows] == [1, 2]
    assert all(0 < e < math.inf for e in summary["epsilon_local_per_hospital"])
    assert 0 < summary["epsilon_server"] < math.inf
    # epsilon only grows over rounds
    assert rows[1]["epsilon_local_max"] >= rows[0]["epsilon_local_max"]
    for name in ["summary.json", "config.json", "confusion_matrix.png", "global_model.pt",
                 "classification_report.txt"]:
        assert (run / name).exists()


def test_target_epsilon_picks_noise(tmp_path):
    summary = main(BASE + ["--out", str(tmp_path), "--local-target-epsilon", "4",
                           "--server-target-epsilon", "50", "--run-name", "target"])
    assert max(summary["epsilon_local_per_hospital"]) <= 4.1
    assert summary["epsilon_server"] <= 50.5


def test_non_private_baseline_learns(tmp_path):
    summary = main(BASE + ["--out", str(tmp_path), "--no-local-dp", "--no-server-dp",
                           "--rounds", "5", "--lr", "0.05", "--run-name", "plain"])
    rows = [json.loads(l) for l in (tmp_path / "plain" / "metrics.jsonl").read_text().splitlines()]
    assert max(r["accuracy"] for r in rows) > 0.8
    assert math.isinf(summary["epsilon_server"])


def test_dirichlet_and_partial_participation(tmp_path):
    summary = main(BASE + ["--out", str(tmp_path), "--partition", "dirichlet", "--alpha", "1.0",
                           "--clients-per-round", "2", "--run-name", "partial"])
    assert len(summary["hospital_sizes"]) == 3


def test_centralized_baseline(tmp_path):
    summary = main(BASE + ["--out", str(tmp_path), "--mode", "centralized", "--run-name", "central"])
    assert "accuracy" in summary["final"]


def test_resnet18_trains_under_dp_sgd(tmp_path):
    summary = main(BASE + ["--out", str(tmp_path), "--arch", "resnet18", "--rounds", "1",
                           "--run-name", "resnet"])
    assert 0 < max(summary["epsilon_local_per_hospital"]) < math.inf
