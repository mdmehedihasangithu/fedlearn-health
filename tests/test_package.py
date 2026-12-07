import fedlearn_health
from fedlearn_health import data
from fedlearn_health.training import PrivacyConfig


def test_version_is_set():
    assert fedlearn_health.__version__


def test_column_names_are_distinct():
    assert len({data.PATIENT_ID, data.LABEL, data.SITE}) == 3


def test_privacy_config_defaults():
    cfg = PrivacyConfig(target_epsilon=8.0)
    assert cfg.target_delta == 1e-5
    assert cfg.max_grad_norm == 1.0
    assert cfg.noise_multiplier is None
