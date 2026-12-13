# Lite Video

Standalone low-VRAM LTX-2.3 development project.

## Local Flask Studio

Install the optional UI dependency and start the local interface:

```powershell
python -m pip install -r requirements-ui.txt
python debugging\\test_flask_ui.py
python app.py
```

Open http://127.0.0.1:7860. The current interface launches the real-input, real-conditioned sampler diagnostic. Choose a prompt and 2–8 diagnostic steps; progress is reported while paired transformer blocks execute. This development build currently verifies final video/audio latents only. Video VAE/audio VAE decoding and playable media export are not yet connected.

Model paths are configured in `management/settings.py`. The Flask server binds to localhost only.
