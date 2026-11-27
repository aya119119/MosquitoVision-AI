from mosquitovision.utils.config import load_config


def test_config_has_verified_dataset_registry_and_safe_grid():
    cfg = load_config()
    assert cfg["datasets"]["mosquito_alert_2023"]["doi"] == "10.5281/zenodo.15063886"
    assert cfg["datasets"]["mosquito_alert_2023"]["commercial_use"] == "not_allowed"
    native = cfg["climate"]["native_resolution_deg"]
    assert cfg["grid"]["cell_deg"] >= native["meteorology_lat"], "grid finer than the climate source"
    for genus in cfg["taxonomy"]["mosquito_alert_2023_to_genus"].values():
        assert genus in (None, *cfg["project"]["taxa"])
