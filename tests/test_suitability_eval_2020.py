"""suitability_eval_2020 on the synthetic world: separate outputs, no dates after the training year."""
import json

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("joblib")

from mosquitovision.prediction import eval_2020  # noqa: E402
from mosquitovision.utils.config import load_config  # noqa: E402
from test_environment_pipeline import synthetic_world  # noqa: E402


def test_trains_only_on_years_up_to_the_cutoff(tmp_path):
    cfg = json.loads(json.dumps(load_config()))
    cfg["prediction"].update(first_year=2018, last_year=2022)
    cfg["grid"]["spatial_block_deg"] = 1.5
    cfg["gbif"]["gate"] = {"min_records": 100, "min_cells": 10, "min_years": 2, "min_months": 6}
    records, cells = synthetic_world(tmp_path / "cache", cfg)
    out, models = tmp_path / "out", tmp_path / "models"
    result = eval_2020.run(out, tmp_path / "cache", models, cfg=cfg, records=records, cells=cells,
                           training_last_year=2020, map_years=(2019, 2020))
    data = json.loads((out / "suitability_eval.json").read_text())
    assert data["info"]["training_last_year"] == 2020 and data["info"]["replaces_suitability_v1"] is False
    assert list(data["genera"]) == ["Aedes"]
    assert (models / "ensemble_aedes.joblib").stat().st_size > 0 and (out / "REPORT.md").is_file()
    assert result["verdict"]["level"] in ("supported", "weak", "not_reliable")


def test_leakage_guard_trips_when_map_years_pass_the_cutoff(tmp_path):
    cfg = json.loads(json.dumps(load_config()))
    cfg["prediction"].update(first_year=2018, last_year=2022)
    cfg["grid"]["spatial_block_deg"] = 1.5
    cfg["gbif"]["gate"] = {"min_records": 100, "min_cells": 10, "min_years": 2, "min_months": 6}
    records, cells = synthetic_world(tmp_path / "cache", cfg)
    with pytest.raises(eval_2020.LeakageError):
        eval_2020.run(tmp_path / "out", tmp_path / "cache", tmp_path / "m", cfg=cfg, records=records, cells=cells,
                      training_last_year=2020, map_years=(2020, 2021))
