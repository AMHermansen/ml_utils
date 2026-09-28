import logging

import pytest

import ml_utils.env_backend as env_backend_module
from ml_utils.env_backend import _resolve_backend  # noqa: PLC2701

DEFAULT_ENV_VAR = "ML_UTILS_TEST_BACKEND"
OVERRIDE_ENV_VAR = "ML_UTILS_TEST_BACKEND_OVERRIDE"


def _parse_test_backend(raw_value: str) -> str:
    if raw_value not in {"a", "b", "c"}:
        raise ValueError(f"'{raw_value}' is not a valid test backend")
    return raw_value


@pytest.fixture(autouse=True)
def _clear_logged_env_vars() -> None:
    env_backend_module._logged_env_vars.clear()


def test_resolve_backend_uses_explicit_value_when_env_vars_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(DEFAULT_ENV_VAR, raising=False)
    monkeypatch.delenv(OVERRIDE_ENV_VAR, raising=False)
    assert (
        _resolve_backend(
            "a", _parse_test_backend, DEFAULT_ENV_VAR, OVERRIDE_ENV_VAR, "b"
        )
        == "a"
    )


def test_resolve_backend_uses_default_when_none_and_env_vars_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(DEFAULT_ENV_VAR, raising=False)
    monkeypatch.delenv(OVERRIDE_ENV_VAR, raising=False)
    assert (
        _resolve_backend(
            None, _parse_test_backend, DEFAULT_ENV_VAR, OVERRIDE_ENV_VAR, "b"
        )
        == "b"
    )


def test_resolve_backend_explicit_value_beats_default_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(DEFAULT_ENV_VAR, "c")
    monkeypatch.delenv(OVERRIDE_ENV_VAR, raising=False)
    assert (
        _resolve_backend(
            "a", _parse_test_backend, DEFAULT_ENV_VAR, OVERRIDE_ENV_VAR, "b"
        )
        == "a"
    )


def test_resolve_backend_default_env_var_applies_when_value_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(DEFAULT_ENV_VAR, "c")
    monkeypatch.delenv(OVERRIDE_ENV_VAR, raising=False)
    assert (
        _resolve_backend(
            None, _parse_test_backend, DEFAULT_ENV_VAR, OVERRIDE_ENV_VAR, "b"
        )
        == "c"
    )


def test_resolve_backend_override_beats_explicit_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(DEFAULT_ENV_VAR, raising=False)
    monkeypatch.setenv(OVERRIDE_ENV_VAR, "c")
    assert (
        _resolve_backend(
            "a", _parse_test_backend, DEFAULT_ENV_VAR, OVERRIDE_ENV_VAR, "b"
        )
        == "c"
    )


def test_resolve_backend_override_beats_default_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(DEFAULT_ENV_VAR, "a")
    monkeypatch.setenv(OVERRIDE_ENV_VAR, "c")
    assert (
        _resolve_backend(
            None, _parse_test_backend, DEFAULT_ENV_VAR, OVERRIDE_ENV_VAR, "b"
        )
        == "c"
    )


def test_resolve_backend_invalid_override_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(DEFAULT_ENV_VAR, raising=False)
    monkeypatch.setenv(OVERRIDE_ENV_VAR, "bogus")
    with pytest.raises(ValueError, match=f"{OVERRIDE_ENV_VAR}.*bogus"):
        _resolve_backend(
            "a", _parse_test_backend, DEFAULT_ENV_VAR, OVERRIDE_ENV_VAR, "b"
        )


def test_resolve_backend_invalid_default_env_var_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(DEFAULT_ENV_VAR, "bogus")
    monkeypatch.delenv(OVERRIDE_ENV_VAR, raising=False)
    with pytest.raises(ValueError, match=f"{DEFAULT_ENV_VAR}.*bogus"):
        _resolve_backend(
            None, _parse_test_backend, DEFAULT_ENV_VAR, OVERRIDE_ENV_VAR, "b"
        )


def test_resolve_backend_does_not_log_when_no_env_var_is_used(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv(DEFAULT_ENV_VAR, raising=False)
    monkeypatch.delenv(OVERRIDE_ENV_VAR, raising=False)
    logger = logging.getLogger("test_resolve_backend_does_not_log")

    with caplog.at_level(logging.INFO, logger=logger.name):
        _resolve_backend(
            "a", _parse_test_backend, DEFAULT_ENV_VAR, OVERRIDE_ENV_VAR, "b",
            logger=logger,
        )

    assert caplog.records == []


def test_resolve_backend_logs_at_info_when_default_env_var_used(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv(DEFAULT_ENV_VAR, "c")
    monkeypatch.delenv(OVERRIDE_ENV_VAR, raising=False)
    logger = logging.getLogger("test_resolve_backend_logs_default")

    with caplog.at_level(logging.INFO, logger=logger.name):
        _resolve_backend(
            None, _parse_test_backend, DEFAULT_ENV_VAR, OVERRIDE_ENV_VAR, "b",
            logger=logger,
        )

    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.INFO
    assert DEFAULT_ENV_VAR in caplog.records[0].message
    assert "c" in caplog.records[0].message


def test_resolve_backend_logs_at_info_when_override_env_var_used(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv(DEFAULT_ENV_VAR, raising=False)
    monkeypatch.setenv(OVERRIDE_ENV_VAR, "c")
    logger = logging.getLogger("test_resolve_backend_logs_override")

    with caplog.at_level(logging.INFO, logger=logger.name):
        _resolve_backend(
            "a", _parse_test_backend, DEFAULT_ENV_VAR, OVERRIDE_ENV_VAR, "b",
            logger=logger,
        )

    assert len(caplog.records) == 1
    assert OVERRIDE_ENV_VAR in caplog.records[0].message
    assert "c" in caplog.records[0].message


def test_resolve_backend_logs_only_once_for_repeated_identical_calls(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv(DEFAULT_ENV_VAR, "c")
    monkeypatch.delenv(OVERRIDE_ENV_VAR, raising=False)
    logger = logging.getLogger("test_resolve_backend_logs_once")

    with caplog.at_level(logging.INFO, logger=logger.name):
        for _ in range(3):
            _resolve_backend(
                None, _parse_test_backend, DEFAULT_ENV_VAR, OVERRIDE_ENV_VAR, "b",
                logger=logger,
            )

    assert len(caplog.records) == 1
