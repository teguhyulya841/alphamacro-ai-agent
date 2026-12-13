"""Process entry point: ``alphamacro-api``."""

from __future__ import annotations

import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from alphamacro.config import ApiSettings, Settings, StateSettings
from alphamacro.exceptions import ConfigurationError
from alphamacro.infra.state import StateBundle, build_state
from alphamacro.infra.sync_bridge import LoopThread
from alphamacro.logging_config import configure_logging


def _close_state_sync(state_bundle: StateBundle) -> None:
    """Close async state resources synchronously when ASGI lifespan did not run."""
    bridge = LoopThread(name="alphamacro-state-close")
    try:
        bridge.run(state_bundle.aclose(), timeout=5.0)
    finally:
        bridge.close()


def main() -> int:
    try:
        settings = Settings.from_env()
        api_settings = ApiSettings.from_env()
        state_settings = StateSettings.from_env()
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    try:
        import uvicorn  # noqa: PLC0415
        from fastapi import FastAPI  # noqa: PLC0415
    except ImportError:
        print('The API needs extra packages: pip install -e ".[api]"', file=sys.stderr)
        return 2

    from alphamacro.api.app import create_app  # noqa: PLC0415
    from alphamacro.engine import AlphaMacroEngine  # noqa: PLC0415

    configure_logging(
        settings.log_level,
        secrets=(*settings.secrets(), *state_settings.secrets()),
        json_logs=settings.log_format == "json",
    )
    try:
        state_bundle = build_state(state_settings)
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    engine = AlphaMacroEngine(settings, state_bundle=state_bundle)
    lifespan_closed = False

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        nonlocal lifespan_closed
        try:
            yield
        finally:
            try:
                await engine.aclose()
            finally:
                await state_bundle.aclose()
                lifespan_closed = True

    try:
        app = create_app(engine, api_settings, state_bundle=state_bundle)
        app.router.lifespan_context = lifespan
        logging.getLogger("alphamacro.api").info(
            "API listening on %s:%s (%d key(s) configured)",
            api_settings.host,
            api_settings.port,
            len(api_settings.api_key_hashes),
        )
        uvicorn.run(
            app, host=api_settings.host, port=api_settings.port, log_config=None
        )
    finally:
        try:
            engine.close()
        finally:
            if not lifespan_closed:
                _close_state_sync(state_bundle)
    return 0


if __name__ == "__main__":
    sys.exit(main())
