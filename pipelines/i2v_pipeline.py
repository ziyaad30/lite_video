"""Callable LTX-2.3 image-to-video pipeline API."""
from __future__ import annotations
import contextlib, io, json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
import engine.i2v_pipeline as _engine
from management.settings import LTX_GGUF, GEMMA_GGUF, CONNECTOR_PROJECTION, VIDEO_VAE, AUDIO_VAE
from engine.t2v_pipeline import DEFAULT_BLOCKS

@dataclass
class I2VPipelineConfig:
    transformer: Path = LTX_GGUF
    gemma: Path = GEMMA_GGUF
    connector: Path = CONNECTOR_PROJECTION
    video_vae: Path = VIDEO_VAE
    audio_vae: Path = AUDIO_VAE
    width: int = 512
    height: int = 288
    num_frames: int = 73
    frame_rate: float = 24.0
    num_inference_steps: int = 8
    seed: int = 1234
    gpu_layers: int = 15
    safety_free_mib: int = 512
    blocks: str = DEFAULT_BLOCKS
    output_dir: Path = Path("outputs/generated")

class _ProgressCapture(io.StringIO):
    def __init__(self, callback):
        super().__init__(); self.callback=callback; self.pending=""
    def write(self, value):
        self.pending += value
        while "\n" in self.pending:
            line,self.pending=self.pending.split("\n",1)
            try:
                event=json.loads(line)
                if self.callback and isinstance(event,dict): self.callback(event)
            except (ValueError,TypeError): pass
        return len(value)

class I2VPipeline:
    def __init__(self, config: I2VPipelineConfig | None = None, **overrides):
        self.config=config or I2VPipelineConfig()
        for key,value in overrides.items():
            if not hasattr(self.config,key): raise TypeError(f"Unknown pipeline option: {key}")
            setattr(self.config,key,value)

    def __call__(self, prompt: str, image, *, width=None, height=None, num_frames=None,
                 frame_rate=None, num_inference_steps=None, seed=None,
                 output_path=None, return_dict=True, progress_callback=None):
        c=self.config
        if isinstance(image, Image.Image):
            import tempfile
            temp=tempfile.NamedTemporaryFile(suffix=".png",delete=False)
            try: image.convert("RGB").save(temp.name); image_path=Path(temp.name)
            finally: temp.close()
        else: image_path=Path(image)
        values=dict(width=c.width if width is None else width,height=c.height if height is None else height,
                    frames=c.num_frames if num_frames is None else num_frames,
                    fps=c.frame_rate if frame_rate is None else frame_rate,
                    steps=c.num_inference_steps if num_inference_steps is None else num_inference_steps,
                    seed=c.seed if seed is None else seed)
        if values["steps"] <= 0: raise ValueError("num_inference_steps_must_be_positive")
        output=Path(output_path) if output_path else Path(c.output_dir)/"i2v.mp4"
        args=SimpleNamespace(image=image_path,prompt=prompt,width=values["width"],
            height=values["height"],frames=values["frames"],fps=values["fps"],
            steps=values["steps"],blocks=c.blocks,seed=values["seed"],
            gpu_layers=c.gpu_layers,safety_free_mib=c.safety_free_mib,
            gguf=Path(c.transformer),gemma=Path(c.gemma),projection=Path(c.connector),
            vae=Path(c.video_vae),audio_vae=Path(c.audio_vae),output=output)
        stdout=io.StringIO(); capture=_ProgressCapture(progress_callback)
        try:
            with contextlib.redirect_stderr(capture), contextlib.redirect_stdout(stdout):
                status=_engine.run(args)
            lines=[line for line in stdout.getvalue().splitlines() if line.strip()]
            result=json.loads(lines[-1]) if lines else {"status":"error","error":"pipeline_returned_no_result"}
            if status != 0 or result.get("status") != "ok":
                raise RuntimeError(result.get("error","I2V generation failed"))
            return result if return_dict else (str(output),result.get("media"))
        finally:
            if isinstance(image,Image.Image):
                try: image_path.unlink(missing_ok=True)
                except OSError: pass
