from __future__ import annotations

import logging
import os
from pathlib import Path
import sys

from ai_emp.infra.paths import results_root


LOGGER_NAMESPACE = "ai_emp"


def runtime_log_path() -> Path:
    configured = os.environ.get("AI_EMP_LOG_PATH", "").strip()
    if configured:
        return Path(configured).expanduser()
    return results_root() / "logs" / "ai_emp.log"


def configure_runtime_logging(*, console: bool = False) -> Path:
    path = runtime_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    namespace_logger = logging.getLogger(LOGGER_NAMESPACE)
    namespace_logger.setLevel(logging.INFO)
    namespace_logger.propagate = False

    target = str(path.resolve())
    has_file_handler = False
    has_console_handler = False
    for handler in namespace_logger.handlers:
        if getattr(handler, "_ai_emp_log_path", None) == target:
            has_file_handler = True
        if getattr(handler, "_ai_emp_console", False):
            has_console_handler = True

    if not has_file_handler:
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
        )
        file_handler._ai_emp_log_path = target  # type: ignore[attr-defined]
        namespace_logger.addHandler(file_handler)

    if console and not has_console_handler:
        console_handler = logging.StreamHandler(sys.stderr)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(
            logging.Formatter("%(levelname)s [%(name)s] %(message)s")
        )
        console_handler._ai_emp_console = True  # type: ignore[attr-defined]
        namespace_logger.addHandler(console_handler)

    return path
