import logging
import os
from collections.abc import Callable
from typing import TypeVar

BackendT = TypeVar("BackendT", bound=str)

_logged_env_vars: set[tuple[str, str]] = set()


def _resolve_backend(
    backend: BackendT | None,
    parser: Callable[[str], BackendT],
    default_env_var: str,
    override_env_var: str,
    default: BackendT,
    logger: logging.Logger | None = None,
) -> BackendT:
    """Resolve a backend value from its env-var-aware precedence chain.

    Precedence, highest to lowest: `override_env_var`, `backend`, `default_env_var`,
    `default`. When `logger` is given and an environment variable actually
    determines the result, logs that fact at INFO level - at most once per
    distinct `(env_var, raw_value)` pair, regardless of how many times this
    function is called.

    Args:
        backend: The value the caller explicitly requested, or None if unset.
        parser: Converts a raw environment variable string into the backend
            value, raising ValueError if it names an unsupported backend.
        default_env_var: Environment variable consulted only when `backend` is None.
        override_env_var: Environment variable consulted first, taking
            precedence over `backend` when set.
        default: Value used when `backend` is None and neither environment
            variable is set.
        logger: Logger to report environment-variable-driven resolutions to.
            No logging happens if omitted.

    Returns:
        The resolved backend value.
    """
    override_raw_value = os.getenv(override_env_var)
    if override_raw_value is not None:
        resolved = _parse_backend_env_var(override_env_var, override_raw_value, parser)
        _log_env_var_usage_once(
            logger,
            override_env_var,
            override_raw_value,
            f"{override_env_var}={override_raw_value!r} overrides the backend.",
        )
        return resolved
    if backend is not None:
        return backend
    default_raw_value = os.getenv(default_env_var)
    if default_raw_value is None:
        return default
    resolved = _parse_backend_env_var(default_env_var, default_raw_value, parser)
    _log_env_var_usage_once(
        logger,
        default_env_var,
        default_raw_value,
        f"{default_env_var}={default_raw_value!r} sets the backend.",
    )
    return resolved


def _parse_backend_env_var(
    env_var: str, raw_value: str, parser: Callable[[str], BackendT]
) -> BackendT:
    """Parse a raw environment variable string, adding context to parse errors."""
    try:
        return parser(raw_value)
    except ValueError as error:
        raise ValueError(
            f"Invalid value for environment variable {env_var}={raw_value!r}: {error}"
        ) from error


def _log_env_var_usage_once(
    logger: logging.Logger | None, env_var: str, raw_value: str, message: str
) -> None:
    """Log `message` via `logger` at INFO level, at most once per `(env_var, value)`."""
    if logger is None:
        return
    key = (env_var, raw_value)
    if key in _logged_env_vars:
        return
    _logged_env_vars.add(key)
    logger.info(message)
