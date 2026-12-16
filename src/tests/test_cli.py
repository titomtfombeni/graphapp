"""Tests for the unified graphapp CLI (src/cli.py)."""

import json
from pathlib import Path

from src.cli import main
from src.config import DATA_DIR, TPRMConfig


def test_cli_status_json(capsys):
    rc = main(["status", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "aml" in payload and "tprm" in payload


def test_cli_tprm_pipeline_kri_and_analytics(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("GRAPHAPP_TPRM_DATA_DIR", str(DATA_DIR / "tprm_data"))
    monkeypatch.setenv("GRAPHAPP_TPRM_DB_DIR", str(tmp_path))
    monkeypatch.setenv("GRAPHAPP_TPRM_DB_FILENAME", "cli_tprm.db")

    # Run TPRM pipeline
    assert main(["pipeline", "tprm", "--json"]) == 0
    pipe_out = json.loads(capsys.readouterr().out)
    assert pipe_out["vendor_rows"] == 250
    assert pipe_out["edge_rows"] == 1013

    # Show KRI scorecard
    assert main(["kri", "show", "--domain", "tprm", "--category", "leading", "--json"]) == 0
    kri_out = json.loads(capsys.readouterr().out)
    assert len(kri_out["tprm"]["kris"]) == 5

    # Snapshot + history
    assert main(["kri", "snapshot", "--domain", "tprm", "--json"]) == 0
    snap_out = json.loads(capsys.readouterr().out)
    assert snap_out[0]["recorded_count"] == 10

    assert main(["kri", "history", "--domain", "tprm", "--limit", "5", "--json"]) == 0
    hist_out = json.loads(capsys.readouterr().out)
    assert len(hist_out) == 5

    # TPRM cascade, risk, duplicates, quality
    assert main(["tprm", "cascade", "--top", "3", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 3

    assert main(["tprm", "risk", "--top", "3", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 3

    assert main(["tprm", "duplicates", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) >= 8

    assert main(["tprm", "quality", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) >= 5

    # GNN experiment via CLI (fast baseline-only run)
    out_dir = tmp_path / "gnn_out"
    assert (
        main(
            [
                "gnn",
                "experiment",
                "--no-graphsage",
                "--output-dir",
                str(out_dir),
                "--json",
            ]
        )
        == 0
    )
    gnn_out = json.loads(capsys.readouterr().out)
    assert len(gnn_out["metrics"]) == 2
    assert (out_dir / "gnn_experiment_summary.json").exists()


def test_cli_missing_tprm_db_returns_clean_error_code(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("GRAPHAPP_TPRM_DB_DIR", str(tmp_path))
    monkeypatch.setenv("GRAPHAPP_TPRM_DB_FILENAME", "missing.db")
    cfg = TPRMConfig()
    assert not cfg.db_url.exists()

    rc = main(["tprm", "cascade"])
    assert rc == 2
    assert "graphapp pipeline tprm" in capsys.readouterr().err
