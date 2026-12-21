"""Synthetic export test for Fold 0 diagnostics; no model or patient data."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_llm_diagnostics as d


def test_stats(tmp_path):
    rng = np.random.default_rng(9)
    parts, data = {}, {}
    for split in ("train", "validation", "test"):
        parts[split] = [
            dict(case_id=split + str(i), patient_id=split + str(i),
                 subtype=d.LABELS[i % 5], gland_code="PG")
            for i in range(30)
        ]
        for condition in d.CONDITIONS:
            data[split, condition] = dict(
                states=rng.normal(size=(30, 2, 3)), native=rng.normal(size=(30, 5)),
                fp32=rng.normal(size=(30, 5)), lens=rng.normal(size=(30, 2, 5)),
                prompt_tokens=np.ones(30), candidate_ids=["[]"] * 30,
            )
    args = SimpleNamespace(seed=1, bootstrap=3, parity_atol=0.25, joint_predictions=None)
    d.stats(parts, data, tmp_path, args, {})
    for filename, n_rows in {
        "layer_cases.csv": 2400, "paired_cases.csv": 240,
        "modality_delta.csv": 24, "native_endpoint_cases.csv": 300,
    }.items():
        assert len((tmp_path / filename).read_text().splitlines()) == n_rows + 1
    import json
    assert json.loads((tmp_path / "run.json").read_text())["status"] == "complete"
