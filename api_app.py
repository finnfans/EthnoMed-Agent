# -*- coding: utf-8 -*-
"""启动：uvicorn api_app:app --host 127.0.0.1 --port 8000"""
from app.api.server import create_app

app = create_app()
