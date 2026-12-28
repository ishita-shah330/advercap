"""WSGI entrypoint for Gunicorn production servers."""

from __future__ import annotations

import os

from app import create_app

pretrained = os.environ.get("ADVERCAP_PRETRAINED", "true").lower() in ("1", "true", "yes")
app = create_app(pretrained=pretrained)
