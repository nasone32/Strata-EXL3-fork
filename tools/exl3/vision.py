#!/usr/bin/env python3
"""Resident Qwen EXL3 image encoder: safetensors in, Strata SVE1 image rows out."""
import argparse
import json
import math
import os
from pathlib import Path
import struct
import sys
import time


def image_size(width, height, factor, min_tokens, max_tokens):
    if max(width, height) > 200 * min(width, height):
        raise ValueError("image aspect ratio exceeds 200:1")
    nx, ny = max(1, round(width / factor)), max(1, round(height / factor))
    if nx * ny > max_tokens:
        scale = math.sqrt(max_tokens / (width * height))
        nx = max(1, min(max_tokens, math.floor(width * scale)))
        ny = max(1, min(max_tokens // nx, math.floor(height * scale)))
    elif nx * ny < min_tokens:
        scale = math.sqrt(min_tokens / (width * height))
        nx, ny = max(1, math.ceil(width * scale)), max(1, math.ceil(height * scale))
        if nx * ny > max_tokens:
            nx = min(nx, max_tokens)
            ny = min(ny, max_tokens // nx)
    return nx * factor, ny * factor


def warmup_image_size(factor, max_tokens):
    """A near-square grid with enough cells for any image under the configured cap."""
    nx = math.isqrt(max_tokens - 1) + 1
    ny = (max_tokens + nx - 1) // nx
    return nx * factor, ny * factor


class QwenVision:
    def __init__(self, model, device, max_tokens, min_tokens):
        import torch
        from vision_weights import load_vision_weights, vision_sources

        self.torch = torch
        self.ops = torch.nn.functional
        self.device = device
        source = vision_sources(model)
        patch_dtype, _ = source.tensor("patch_embed.proj.weight")
        self.dtype = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[patch_dtype]
        self.weight_format = {"BF16": "BF16", "F16": "FP16", "F32": "FP32"}[patch_dtype]
        if source.exl3:
            widths = "/".join(str(bits) for bits in sorted({source.bits(base) for base in source.exl3}))
            self.weight_format = f"EXL3 {widths}-bit packed"
            self.dtype = torch.float16
        if device == "cpu":
            conversion = "unpacked" if source.exl3 else "loaded"
            self.weight_format = f"{self.weight_format.removesuffix(' packed')} {conversion} as FP32"
            self.dtype = torch.float32
            source = load_vision_weights(model, source=source)
        config = json.loads((model / "config.json").read_text(encoding="utf-8"))["vision_config"]
        processor = json.loads((model / "preprocessor_config.json").read_text(encoding="utf-8"))
        self.patch = config["patch_size"]
        self.temporal = config["temporal_patch_size"]
        self.merge = config["spatial_merge_size"]
        self.heads = config["num_heads"]
        self.hidden = config["hidden_size"]
        self.depth = config["depth"]
        self.width = config["out_hidden_size"]
        self.position_side = math.isqrt(config["num_position_embeddings"])
        if (config.get("deepstack_visual_indexes") or config["in_channels"] != 3 or
                self.position_side ** 2 != config["num_position_embeddings"] or self.hidden % (4 * self.heads)):
            raise ValueError("unsupported Qwen EXL3 vision geometry")
        self.mean = torch.tensor(processor["image_mean"], device=device).view(3, 1, 1)
        self.std = torch.tensor(processor["image_std"], device=device).view(3, 1, 1)
        self.resample = processor.get("resample", 3)
        factor = self.patch * self.merge
        self.max_tokens = max_tokens
        self.min_tokens = min_tokens or min(max_tokens, processor["size"]["shortest_edge"] // factor ** 2)

        self.weights = {}
        self.packed = {}
        self.packed_ops = None
        self._norm_weights = {}
        self.add_layer(source, "patch_embed.proj", (self.hidden, 3, self.temporal, self.patch, self.patch))
        self.add_layer(source, "pos_embed", (self.position_side ** 2, self.hidden), bias=False)
        intermediate = config["intermediate_size"]
        for i in range(self.depth):
            block = f"blocks.{i}"
            for name in ("norm1", "norm2"):
                self.add_layer(source, f"{block}.{name}", (self.hidden,))
            attention = f"{block}.attn"
            if device != "cpu" and f"{attention}.q_proj" in source.exl3:
                for projection in ("q_proj", "k_proj", "v_proj"):
                    self.add_layer(source, f"{attention}.{projection}", (self.hidden, self.hidden))
            else:
                self.add_layer(source, f"{attention}.qkv", (3 * self.hidden, self.hidden))
            self.add_layer(source, f"{attention}.proj", (self.hidden, self.hidden))
            self.add_layer(source, f"{block}.mlp.linear_fc1", (intermediate, self.hidden))
            self.add_layer(source, f"{block}.mlp.linear_fc2", (self.hidden, intermediate))
        merged = self.hidden * self.merge ** 2
        self.add_layer(source, "merger.norm", (self.hidden,))
        self.add_layer(source, "merger.linear_fc1", (merged, merged))
        self.add_layer(source, "merger.linear_fc2", (self.width, merged))
        if self.packed and any(value.dtype == torch.bfloat16 for value in self.weights.values()):
            self.weight_format += " with BF16 tensors"

    def add_layer(self, source, name, shape, bias=True):
        if self.device != "cpu" and name in source.exl3:
            if self.packed_ops is None:
                from vision_gpu import PackedVisionOps
                self.packed_ops = PackedVisionOps(self.device)
            trellis = self.gpu_tensor(source, name + ".trellis")
            suh = self.gpu_tensor(source, name + ".suh")
            svh = self.gpu_tensor(source, name + ".svh")
            expected = list(shape)
            if name + ".weight" in source.padded:
                axis = source.padded[name + ".weight"]
                expected[axis] = math.ceil(shape[axis] / 128) * 128
            if (trellis.ndim != 3 or (suh.numel(), svh.numel()) != tuple(reversed(expected)) or
                    (trellis.shape[0] * 16, trellis.shape[1] * 16) != (suh.numel(), svh.numel())):
                raise ValueError(f"{name}: packed shape does not match {shape}")
            self.packed[name] = (trellis, suh, svh, source.codebook(name), shape[0])
            value = self.gpu_tensor(source, name + ".bias")
            if value.shape != (expected[0],):
                raise ValueError(f"{name}: packed bias does not match {expected[0]} outputs")
            self.weights[name + ".bias"] = value[:shape[0]]
            return
        parameters = {"weight": shape}
        if bias:
            parameters["bias"] = (shape[0],)
        for kind, dims in parameters.items():
            key = f"{name}.{kind}"
            value = (self.torch.tensor(source.pop(key), dtype=self.dtype)
                     if self.device == "cpu" else self.gpu_tensor(source, key))
            if value.shape != dims:
                raise ValueError(f"{key}: expected {dims}, got {value.shape}")
            self.weights[key] = value

    def gpu_tensor(self, source, key):
        stored, value = source.tensor(key)
        tensor = self.torch.from_numpy(value.copy())
        if stored == "BF16":
            tensor = tensor.view(self.torch.bfloat16)
        return tensor.to(self.device)

    def weight_bytes(self):
        tensors = list(self.weights.values())
        for trellis, suh, svh, _, _ in self.packed.values():
            tensors.extend((trellis, suh, svh))
        return sum(tensor.untyped_storage().nbytes() for tensor in tensors)

    def linear(self, x, name):
        bias = self.weights[name + ".bias"]
        if name in self.packed:
            return self.packed_ops.linear(x, *self.packed[name], bias=bias)
        weight = self.weights[name + ".weight"]
        return self.ops.linear(x.to(weight.dtype), weight, bias.to(weight.dtype)).to(x.dtype)

    def norm(self, x, name):
        # the cast weights are cached: the same two tensors, in the same dtype, 55 times per encode
        key = (name, x.dtype)
        pair = self._norm_weights.get(key)
        if pair is None:
            pair = self._norm_weights[key] = (self.weights[name + ".weight"].to(x.dtype),
                                              self.weights[name + ".bias"].to(x.dtype))
        return self.ops.layer_norm(x, (self.hidden,), pair[0], pair[1], 1e-6)

    def merge_order(self, x, height, width):
        m = self.merge
        return x.reshape(height // m, m, width // m, m, -1).transpose(1, 2).reshape(height * width, -1)

    def encode(self, image, *, warmup=False):
        import numpy as np

        torch, ops = self.torch, self.ops
        if self.packed_ops is not None:
            self.packed_ops.set_stream()
        factor = self.patch * self.merge
        if warmup:
            width, height = image.size
        else:
            width, height = image_size(*image.size, factor, self.min_tokens, self.max_tokens)
        image = image.convert("RGB").resize((width, height), self.resample)
        with torch.inference_mode():
            pixels = torch.from_numpy(np.array(image)).to(device=self.device, dtype=torch.float32)
            pixels = (pixels.permute(2, 0, 1) / 255.0 - self.mean) / self.std
            # For a still image the processor repeats the frame for the temporal patch.
            kernel = self.weights["patch_embed.proj.weight"].sum(dim=2, dtype=torch.float32).to(self.dtype)
            x = ops.conv2d(pixels.to(self.dtype)[None], kernel, self.weights["patch_embed.proj.bias"].to(self.dtype),
                           stride=self.patch)[0].permute(1, 2, 0)
            h, w = height // self.patch, width // self.patch
            side = self.position_side
            position = self.weights["pos_embed.weight"].view(side, side, self.hidden).permute(2, 0, 1)
            position = ops.interpolate(position.float()[None], (h, w), mode="bilinear",
                                       align_corners=True)[0].permute(1, 2, 0)
            x = self.merge_order(x + position.to(self.dtype), h, w)
            coords = torch.stack(torch.meshgrid(torch.arange(h, device=self.device),
                                                torch.arange(w, device=self.device), indexing="ij"), dim=-1)
            head_dim = self.hidden // self.heads
            freq = 10000 ** (-torch.arange(0, head_dim // 2, 2, device=self.device, dtype=torch.float32) /
                             (head_dim // 2))
            phase = (self.merge_order(coords, h, w)[..., None] * freq).flatten(1)
            phase = torch.cat((phase, phase), dim=-1)[:, None, :]
            cos, sin = phase.cos(), phase.sin()

            def rotate(tensor):
                tensor = tensor.float()
                left, right = tensor.chunk(2, dim=-1)
                return (tensor * cos + torch.cat((-right, left), dim=-1) * sin).to(self.dtype)

            for i in range(self.depth):
                block = f"blocks.{i}"
                norm = self.norm(x, f"{block}.norm1")
                if f"{block}.attn.q_proj" in self.packed:
                    q, k, v = (self.linear(norm, f"{block}.attn.{name}").view(h * w, self.heads, head_dim)
                               for name in ("q_proj", "k_proj", "v_proj"))
                else:
                    q, k, v = self.linear(norm, f"{block}.attn.qkv").view(
                        h * w, 3, self.heads, head_dim).unbind(dim=1)
                attention = ops.scaled_dot_product_attention(rotate(q).transpose(0, 1)[None],
                                                            rotate(k).transpose(0, 1)[None],
                                                            v.transpose(0, 1)[None])
                x = x + self.linear(attention[0].transpose(0, 1).reshape(h * w, self.hidden),
                                    f"{block}.attn.proj")
                norm = self.norm(x, f"{block}.norm2")
                mlp = self.linear(norm, f"{block}.mlp.linear_fc1")
                x = x + self.linear(ops.gelu(mlp, approximate="tanh"), f"{block}.mlp.linear_fc2")

            x = self.norm(x, "merger.norm").view(-1, self.hidden * self.merge ** 2)
            x = self.linear(ops.gelu(self.linear(x, "merger.linear_fc1")), "merger.linear_fc2")
            return x.float().cpu().contiguous().numpy(), width // factor, height // factor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--min-tokens", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()
    try:
        import torch
        from PIL import Image, ImageOps

        if args.threads < 1 or not 0 <= args.min_tokens <= args.max_tokens or args.max_tokens < 1:
            raise ValueError("invalid image token or thread limit")
        torch.set_num_threads(args.threads)
        if args.gpu and (not torch.version.hip or not torch.cuda.is_available()):
            raise RuntimeError("the GPU image encoder needs ROCm PyTorch and a visible GPU")
        device = "cuda:0" if args.gpu else "cpu"
        encoder = QwenVision(args.model, device, args.max_tokens, args.min_tokens)
        if args.gpu:
            # Cover the full token cap before the text engine sizes its expert cache from free VRAM.
            size = warmup_image_size(encoder.patch * encoder.merge, args.max_tokens)
            encoder.encode(Image.new("RGB", size), warmup=True)
            reserved = torch.cuda.memory_reserved(device) / (1024 ** 2)
            free, _ = torch.cuda.mem_get_info(device)
            card = os.environ.get("HIP_VISIBLE_DEVICES", "0").split(",")[0]
            location = f"HIP GPU {card} ({torch.cuda.get_device_name(device)}, {reserved:.0f} MiB in PyTorch)"
        else:
            location = f"CPU ({args.threads} threads)"
        summary = f"{encoder.weight_format} on {location}; {encoder.weight_bytes() / (1024 ** 2):.1f} MiB in weights"
        if args.gpu:
            summary += f"; {free >> 20} MiB free before text engine sizing"
    except ImportError as exc:
        print(f"ERR {exc}. Use --vision-python with an environment containing PyTorch, NumPy and Pillow.",
              flush=True)
        return 1
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print("ERR " + " ".join(str(exc).splitlines()), flush=True)
        return 1
    print(f"READY {encoder.width} {summary}", flush=True)
    for line in sys.stdin:
        line = line.rstrip("\r\n")
        if line == "QUIT":
            break
        try:
            if not line.startswith("ENC "):
                raise ValueError("expected: ENC <image> <output>")
            name, output = line[4:].rsplit(" ", 1)
            start = time.monotonic()
            with Image.open(name) as image:
                rows, nx, ny = encoder.encode(ImageOps.exif_transpose(image))
            if not encoder.torch.from_numpy(rows).isfinite().all():
                raise ValueError("the image encoder produced non-finite rows")
            with open(output, "wb") as file:
                file.write(struct.pack("<5i", 0x31455653, nx * ny, nx, ny, encoder.width))
                file.write(rows.astype("<f4", copy=False).tobytes())
            print(f"OK {nx * ny} {nx} {ny} {(time.monotonic() - start) * 1000:.0f}", flush=True)
        except (OSError, RuntimeError, ValueError, Image.DecompressionBombError) as exc:
            print("ERR " + " ".join(str(exc).splitlines()), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
