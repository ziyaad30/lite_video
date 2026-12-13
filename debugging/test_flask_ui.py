#!/usr/bin/env python
"""Fast route/static checks; does not load model weights or start generation."""
from __future__ import annotations
from app import app

def main() -> int:
    client = app.test_client()
    page = client.get("/")
    status = client.get("/api/status").get_json()
    checks = {
        "studio_page": page.status_code == 200 and b"Video preview" in page.data,
        "prompt_and_dimensions_only": all(x in page.data for x in (b'id="prompt"', b'id="width"', b'id="height"')),
        "no_log_console": b"log-console" not in page.data.lower() and b"diagnostic" not in page.data.lower(),
        "production_engine_present": status.get("ready") is True,
        "empty_prompt_rejected": client.post("/api/run", json={"prompt": ""}).status_code == 400,
        "invalid_dimensions_rejected": client.post("/api/run", json={"prompt": "test", "width": 500, "height": 288}).status_code == 400,
        "zero_steps_rejected": client.post("/api/run", json={"prompt": "test", "width": 512, "height": 288, "steps": 0}).status_code == 400,
    }
    import json
    result = {"status": "ok" if all(checks.values()) else "error", "test": "flask_studio_routes", "checks": checks}
    print(json.dumps(result, separators=(",", ":")))
    return 0 if result["status"] == "ok" else 1

if __name__ == "__main__":
    raise SystemExit(main())
