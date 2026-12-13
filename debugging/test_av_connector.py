#!/usr/bin/env python
"""Execute one real LTX-2.3 AV connector with one-block-at-a-time loading."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import LTX_GGUF


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", default=str(LTX_GGUF))
    parser.add_argument("--modality", choices=("video", "audio"), default="video")
    parser.add_argument("--tokens", type=int, default=13)
    args = parser.parse_args()
    started = time.perf_counter()
    reader = connector = sample = output = None
    try:
        import torch
        from gguf import GGUFReader
        from conditioning import conditioning_v23, embeddings_connector

        if not Path(args.gguf).is_file():
            raise FileNotFoundError(f"ltx_gguf_not_found:{args.gguf}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; CPU fallback is disabled")
        if args.tokens <= 0:
            raise ValueError("tokens_must_be_positive")

        cfg = conditioning_v23.MODALITIES[args.modality]
        reader = GGUFReader(str(Path(args.gguf).expanduser()), mode="r")
        tensor_map = conditioning_v23._connector_tensor_map(reader)
        connector = embeddings_connector.StandaloneEmbeddings1DConnector(
            attention_head_dim=cfg["head_dim"],
            num_attention_heads=cfg["heads"],
            num_layers=0,
            positional_embedding_max_pos=(4096,),
            num_learnable_registers=128,
            apply_gated_attention=True,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        conditioning_v23._load_connector_registers(
            reader, tensor_map, connector, cfg
        )
        sample = torch.randn(
            (1, args.tokens, cfg["width"]),
            device="cuda",
            dtype=torch.float32,
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        def block_loader(block_index):
            print(json.dumps({
                "event": "connector_block",
                "modality": args.modality,
                "block": block_index,
                "blocks_total": 8,
            }, separators=(",", ":")), file=sys.stderr, flush=True)
            return conditioning_v23._load_connector_block(
                reader, tensor_map, embeddings_connector, cfg, block_index
            )

        def after_block(block_index):
            trimmed = conditioning_v23._trim_connector_block(block_index)
            if trimmed:
                print(json.dumps({
                    "event": "working_set_trim",
                    "modality": args.modality,
                    "block": block_index,
                    "working_set_trimmed": True,
                }, separators=(",", ":")), file=sys.stderr, flush=True)

        with torch.inference_mode():
            output, mask = connector.forward_streaming(
                sample,
                block_loader,
                None,
                execution_device=torch.device("cuda"),
                num_layers=8,
                after_block=after_block,
            )
        torch.cuda.synchronize()
        expected_tokens = ((max(1024, args.tokens) + 127) // 128) * 128
        if mask is not None or tuple(output.shape) != (1, expected_tokens, cfg["width"]):
            raise RuntimeError(f"connector_output_shape_or_mask_invalid:{tuple(output.shape)}")
        if output.device.type != "cuda" or not bool(torch.isfinite(output).all().item()):
            raise RuntimeError("connector_output_not_finite_cuda")

        print(json.dumps({
            "status": "ok",
            "test": "av_connector_streamed",
            "modality": args.modality,
            "real_gguf_weights": True,
            "blocks_executed": 8,
            "block_loading": "one_at_a_time",
            "full_connector_resident": False,
            "registers": 128,
            "input_shape": list(sample.shape),
            "output_shape": list(output.shape),
            "dtype": str(output.dtype),
            "device": str(output.device),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "finite": True,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }, separators=(",", ":")))
        return 0
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "test": "av_connector_streamed",
            "error": type(exc).__name__,
            "detail": str(exc)[:350],
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }, separators=(",", ":")))
        return 1
    finally:
        del output, sample, connector, reader
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
