#!/usr/bin/env python
"""Fast route/static smoke test for the optional Flask Studio; loads no models."""
from __future__ import annotations

import json
from pathlib import Path

from app import DIAGNOSTIC, app


def main() -> int:
    client = app.test_client()
    checks = {}
    page = client.get("/")
    checks["page"] = page.status_code == 200 and b"Lite Video" in page.data
    checks["css"] = client.get("/static/css/app.css").status_code == 200
    checks["javascript"] = client.get("/static/js/app.js").status_code == 200
    status = client.get("/api/status")
    checks["status_api"] = status.status_code == 200 and status.get_json().get("status") == "idle"
    empty_prompt = client.post("/api/run", json={"prompt": "", "steps": 2})
    checks["empty_prompt_rejected"] = empty_prompt.status_code == 400
    invalid_steps = client.post("/api/run", json={"prompt": "test", "steps": 9})
    checks["invalid_steps_rejected"] = invalid_steps.status_code == 400
    checks["diagnostic_exists"] = DIAGNOSTIC.is_file()
    result = {"status": "ok" if all(checks.values()) else "error",
              "test": "flask_studio_routes",
              "checks": checks,
              "model_loaded": False}
    print(json.dumps(result, separators=(",", ":")))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
