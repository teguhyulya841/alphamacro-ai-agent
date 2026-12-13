from __future__ import annotations

from fastapi import FastAPI

from alphamacro.api.app import create_app
from alphamacro.config import ApiSettings
from alphamacro.engine import AlphaMacroEngine, Settings


def get_app() -> FastAPI:
    app_settings = Settings()
    api_settings = ApiSettings()
    engine = AlphaMacroEngine(app_settings)
    return create_app(engine=engine, settings=api_settings)
