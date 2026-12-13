#!/usr/bin/env python3
"""OpenAI- and Anthropic-compatible Strata HTTP/Web server for Tencent Hy4 Flash EXL3."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

from jinja2 import StrictUndefined
from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

from gguf_reader import GGUFFile  # noqa: E402
import run_hy4  # noqa: E402
from serve import server as srv  # noqa: E402
from serve.frontend import TemplateRequestError  # noqa: E402


def _cache_slots(value: str) -> str:
    if value == "auto":
        return value
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("expected a non-negative integer or 'auto'")
    return str(n)


def _spec_block(value: str) -> str:
    if value == "auto":
        return value
    n = int(value)
    if not (2 <= n <= 8):
        raise argparse.ArgumentTypeError("expected 2..8 or 'auto'")
    return str(n)


class Hy4ServeTokenizer:
    """Adapts `run_hy4`'s audited Hy4Split BPE tokenizer to `serve.server`'s Detokenizer contract."""

    def __init__(self, tk, eos_id: int):
        self._tk = tk
        self.eos_id = eos_id
        self.tokens = tk.tokens
        self.special_tokens = tk.special_tokens
        self._special_ids = set(tk.special_tokens.values())
        self._think_open_ids = {
            tid for tok_str, tid in tk.special_tokens.items()
            if "think" in tok_str and not tok_str.lstrip("<").startswith("/")
        }
        self._think_close_ids = {
            tid for tok_str, tid in tk.special_tokens.items()
            if "think" in tok_str and tok_str.lstrip("<").startswith("/")
        }

    def encode(self, text: str, parse_special: bool = False, plain=None) -> list[int]:
        if plain is not None:
            try:
                return self._tk.encode(text, parse_special=parse_special, plain=plain)
            except TypeError:
                pass
        return self._tk.encode(text, parse_special=parse_special)

    def token_bytes(self, token_id: int) -> bytes:
        if token_id == self.eos_id:
            return b""
        if token_id in self._think_open_ids:
            return b"<think>"
        if token_id in self._think_close_ids:
            return b"</think>"
        if token_id in self._special_ids:
            return self.tokens[token_id].encode("utf-8")
        return self._tk.token_bytes(token_id)

    def decode(self, ids: list[int], errors: str = "replace") -> str:
        return b"".join(self.token_bytes(int(i)) for i in ids).decode("utf-8", errors=errors)


class Hy4ChatTemplate:
    """Renders Hy4 Flash's Jinja chat template while normalizing OpenAI/Strata reasoning_effort levels."""

    def __init__(self, source: str, default_effort: str = "high"):
        def raise_exception(message):
            raise TemplateRequestError(message)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent,
                              separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(
            undefined=StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=["jinja2.ext.loopcontrols"],
        )
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self.source = source
        self.template = env.from_string(source)
        self.default_effort = default_effort
        self.caps = {
            "supports_tools": "tools" in source,
            "supports_tool_calls": "tool_calls" in source,
            "supports_system_role": True,
            "supports_parallel_tool_calls": False,
            "supports_preserve_reasoning": "reasoning_content" in source,
        }

    def map_effort(self, kwargs: dict) -> tuple[str, bool]:
        if kwargs.get("enable_thinking") is False:
            return "no_think", False
        raw = kwargs.get("reasoning_effort")
        if raw in ("none", "no_think", "off"):
            return "no_think", False
        if raw in ("xhigh", "max"):
            return "max", True
        if raw in ("low", "medium", "high"):
            return ("no_think", False) if self.default_effort == "no_think" and raw == "low" else ("high", True)
        return self.default_effort, (self.default_effort != "no_think")

    def render(self, messages: list[dict], tools: list[dict] | None = None,
               add_generation_prompt: bool = True, **kwargs) -> str:
        hy4_effort, thinking_on = self.map_effort(kwargs)
        kwargs["enable_thinking"] = thinking_on
        clean_msgs = []
        for m in messages:
            if not isinstance(m, dict):
                continue
            mc = dict(m)
            if mc.get("content") is None:
                mc["content"] = ""
            if mc.get("tool_calls"):
                # Some stored histories omit call IDs. The template uses an empty ID
                # to fall back to the given order when it cannot match a result.
                mc["tool_calls"] = [{"tool_call_id": "", **call} for call in mc["tool_calls"]]
            clean_msgs.append(mc)
        return self.template.render(
            messages=clean_msgs,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            reasoning_effort=hy4_effort,
        )


def _tail_log_to_stderr(log_path: Path, stop_evt: threading.Event) -> None:
    pos = 0
    while True:
        stopping = stop_evt.is_set()
        try:
            if log_path.exists():
                with log_path.open("r", encoding="utf-8", errors="replace") as fh:
                    fh.seek(pos)
                    chunk = fh.read()
                    pos = fh.tell()
                if chunk:
                    sys.stderr.write(chunk)
                    sys.stderr.flush()
        except OSError:
            pass
        if stopping:
            break
        stop_evt.wait(0.25)


def _default_hy4_engine() -> Path:
    env = os.environ.get("STRATA_HY4_ENGINE") or os.environ.get("HY4_ENGINE")
    if env:
        return Path(env)
    suffix = ".exe" if os.name == "nt" else ""
    for rel in ("build-hy4-exl3-hip/strata-hy4", "build-hy4-exl3-peer/strata-hy4",
                "build-hip-exl3/strata-hy4", "build/strata-hy4"):
        cand = ROOT / (rel + suffix)
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return ROOT / ("build-hy4-exl3-hip/strata-hy4" + suffix)


def _host_mem_available_mib() -> int | None:
    try:
        with open("/proc/meminfo", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _has_bundled_dfly2(model_dir: Path) -> bool:
    idx = model_dir / "model.safetensors.index.json"
    if not idx.is_file():
        return False
    try:
        wm = json.loads(idx.read_text(encoding="utf-8")).get("weight_map") or {}
        return any(k.startswith("model.dfly_layers.") for k in wm)
    except (OSError, json.JSONDecodeError):
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", nargs="?", type=Path, default=None,
                    help="Hy4 Flash EXL3 checkpoint directory (or GGUF shard)")
    ap.add_argument("--model-dir", dest="model_opt", type=Path,
                    default=os.environ.get("STRATA_HY4_MODEL") or os.environ.get("STRATA_EXL3_MODEL"),
                    help="Hy4 Flash EXL3 directory (alternative to positional argument)")
    ap.add_argument("--engine-bin", type=Path, default=_default_hy4_engine(),
                    help="path to compiled strata-hy4 binary")
    ap.add_argument("--host", default="127.0.0.1", help="listen address (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8085, help="listen port (default: 8085)")
    ap.add_argument("--api-key", default=os.environ.get("STRATA_API_KEY", ""),
                    help="API key required on /v1/* (mandatory when --host is non-loopback)")
    ap.add_argument("--model-name", default="hy4-flash-exl3", help="OpenAI/Anthropic model ID")
    ap.add_argument("--max-context", type=int, default=32768,
                    help="pre-allocated sparse KV context capacity in tokens (default: 32768)")
    ap.add_argument("--prefill-batch", type=int, default=2048,
                    help="Stage 5 WMMA prefill chunk size (1..2048, default: 2048)")
    ap.add_argument("--kv", choices=("fp16", "q8_0"), default="fp16",
                    help="GPU EXL3 KV storage: fp16 (default) or rotated Q8_0 with FP16 RoPE")
    ap.add_argument("--threads", type=int, default=min(16, max(2, (os.cpu_count() or 8) // 2)),
                    help="CPU threads for arena staging & cold tail")
    ap.add_argument("--gpu", type=int, default=0, help="main GPU device ordinal (default: 0)")
    ap.add_argument("--peer", "--peer-device", dest="peer", type=int, default=None,
                    help="optional peer GPU device ordinal (e.g. 1)")
    ap.add_argument("--peer-p2p", choices=("off", "auto", "on"), default=None,
                    help="PCIe BAR1 peer-to-peer decode mode (default: engine auto probe)")
    ap.add_argument("--enable-p2p", dest="peer_p2p", action="store_const", const="auto",
                    help="alias for --peer-p2p auto")
    ap.add_argument("--expert-cache", type=_cache_slots, default="auto",
                    help="experts per MoE layer on main GPU, or 'auto' (default: auto)")
    ap.add_argument("--peer-cache", type=_cache_slots, default=None,
                    help="experts per MoE layer on peer GPU, or 'auto'")
    ap.add_argument("--vram-reserve-mib", "--reserve", dest="vram_reserve_mib", type=int, default=512,
                    help="free VRAM reserve on main GPU in MiB (default: 512)")
    ap.add_argument("--peer-reserve-mib", "--peer-reserve", dest="peer_reserve_mib", type=int, default=1700,
                    help="free VRAM reserve on peer GPU in MiB (default: 1700 for display GPU, use 512 if headless)")
    ap.add_argument("--expert-arena", action="store_true", default=None,
                    help="stage all 20,992 routed experts (52 GiB) into Band-8 system RAM (default: on)")
    ap.add_argument("--no-expert-arena", dest="expert_arena", action="store_false",
                    help="keep routed experts file-backed on SSD instead of allocating the 52 GiB RAM arena")
    ap.add_argument("--expert-arena-keep-pages", action="store_true",
                    help="retain OS file page cache alongside the 52 GiB RAM arena")
    ap.add_argument("--expert-adapt", action="store_true", default=None,
                    help="enable dynamic online expert cache replacement from the RAM arena (default: auto on with --expert-arena)")
    ap.add_argument("--no-expert-adapt", dest="expert_adapt", action="store_false",
                    help="keep the initial GPU expert cache placement static without runtime adaptation")
    ap.add_argument("--expert-profile", type=Path, default=None,
                    help="calibration route profile file for initial GPU cache placement (auto-uses data/hy4-expert-profile.txt)")
    ap.add_argument("--no-expert-profile", action="store_true",
                    help="disable initial route-profile placement")
    ap.add_argument("--draft", type=Path, default=None,
                    help="bundled EXL3 directory or BF16 sidecar for GPU DFly2 speculative decoding (auto-detected)")
    ap.add_argument("--no-draft", action="store_true",
                    help="disable DFly2 speculative decoding")
    ap.add_argument("--spec-block", type=_spec_block, default="auto",
                    help="DFly2 speculative window width 2..8 or 'auto' (default: auto = 3 on 1 GPU, 2..6 on 2 GPUs)")
    ap.add_argument("--reasoning-effort", choices=["no_think", "high", "max"], default="high",
                    help="default Hy4 reasoning mode when a request omits reasoning_effort (default: high)")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="default sampling temperature when a request omits it (default: 0.0)")
    ap.add_argument("--fit-max-tokens", action="store_true", default=True,
                    help="clamp max_tokens to remaining context instead of returning HTTP 400 (default: on)")
    ap.add_argument("--open", action="store_true", help="open browser UI when ready")
    ap.add_argument("--dry-run", action="store_true", help="print resolved engine command/env JSON and exit")
    ap.add_argument("--log", type=Path, default=None, help="engine log file (default: temp log echoed to stderr)")
    a = ap.parse_args()

    model_path = a.model or a.model_opt
    if model_path is None:
        ap.error("provide the Hy4 EXL3 model directory (positional PATH, --model-dir PATH, or STRATA_HY4_MODEL)")
    a.model = Path(model_path).expanduser()
    if not a.model.exists():
        ap.error(f"model path does not exist: {a.model}")
    if a.kv == "q8_0" and not a.model.is_dir():
        ap.error("--kv q8_0 requires a Hy4 EXL3 model directory")

    if a.host not in ("127.0.0.1", "localhost", "::1") and not a.api_key.strip():
        ap.error("refusing to expose server beyond 127.0.0.1 without --api-key (or STRATA_API_KEY)")

    # Resolve Band-8 RAM arena (enabled by default; user opts out explicitly via --no-expert-arena),
    # bundled route profile, online --expert-adapt, and bundled EXL3 DFly2 drafter
    use_arena = a.expert_arena
    if use_arena is None:
        use_arena = bool(a.model.is_dir())

    profile_path = a.expert_profile
    if profile_path is None and not a.no_expert_profile and a.model.is_dir():
        bundled = ROOT / "data/hy4-expert-profile.txt"
        if bundled.is_file():
            profile_path = bundled

    has_gpu_cache = (a.gpu is not None and a.expert_cache != "0") or (a.peer is not None and a.peer_cache != "0")
    use_adapt = a.expert_adapt
    if use_adapt is None:
        use_adapt = bool(use_arena and has_gpu_cache and a.model.is_dir())

    draft_path = None if a.no_draft else a.draft
    if draft_path is None and not a.no_draft and a.model.is_dir():
        if _has_bundled_dfly2(a.model):
            draft_path = a.model

    if not a.dry_run:
        if not a.engine_bin.is_file():
            ap.error(f"engine binary not found: {a.engine_bin} (build target strata-hy4 first)")
        # Verify port availability up front before staging 52 GiB!
        try:
            srv.Server((a.host, a.port), srv.BaseHTTPRequestHandler).server_close()
        except OSError as e:
            ap.error(srv.listen_problem(a.host, a.port, e))

    meta = run_hy4.exl3_metadata(a.model) if a.model.is_dir() else GGUFFile(a.model).metadata
    raw_tk = run_hy4.load_tokenizer(meta)
    eos_id = int(meta["tokenizer.ggml.eos_token_id"])
    tok = Hy4ServeTokenizer(raw_tk, eos_id)

    chat_tpl_src = meta.get("tokenizer.chat_template")
    if not chat_tpl_src:
        ap.error(f"{a.model} has no chat_template")
    tpl = Hy4ChatTemplate(chat_tpl_src, default_effort=a.reasoning_effort)

    # Configure global EOS IDs in `serve.server` for this process
    srv.EOS_IDS = {eos_id}

    eng_args = [
        str(a.model.resolve()),
        "--max-context", str(a.max_context),
        "--prefill-batch", str(a.prefill_batch),
        "--threads", str(a.threads),
        "--eos-ids", str(eos_id),
    ]
    if a.kv != "fp16":
        eng_args += ["--kv", a.kv]
    if a.gpu is not None:
        eng_args += ["--gpu", str(a.gpu)]
        if a.expert_cache is not None:
            eng_args += ["--expert-cache", str(a.expert_cache)]
        eng_args += ["--vram-reserve-mib", str(a.vram_reserve_mib)]
    if a.peer is not None:
        eng_args += ["--peer", str(a.peer)]
        pc = a.peer_cache if a.peer_cache is not None else "auto"
        eng_args += ["--peer-cache", str(pc), "--peer-reserve-mib", str(a.peer_reserve_mib)]
        if a.peer_p2p is not None:
            eng_args += ["--peer-p2p", a.peer_p2p]
    if use_arena:
        eng_args.append("--expert-arena")
    elif a.expert_arena is False:
        eng_args.append("--no-expert-arena")
    if a.expert_arena_keep_pages:
        eng_args.append("--expert-arena-keep-pages")
    if use_adapt:
        eng_args.append("--expert-adapt")
    elif a.expert_adapt is False:
        eng_args.append("--no-expert-adapt")
    if profile_path is not None:
        eng_args += ["--expert-profile", str(profile_path.expanduser().resolve())]
    if draft_path is not None:
        eng_args += ["--draft", str(draft_path.expanduser().resolve()), "--spec-block", str(a.spec_block)]

    env = os.environ.copy()
    env.setdefault("OMP_PROC_BIND", "close")
    env.setdefault("OMP_PLACES", "cores")
    if os.name == "nt":
        from run_exl3 import _default_rocm_lib_dirs
        lib_dirs = _default_rocm_lib_dirs()
        if lib_dirs:
            env["PATH"] = os.pathsep.join(lib_dirs + [env.get("PATH", "")])
    else:
        rocm_lib = os.environ.get("STRATA_ROCM_LIB", "/opt/rocm/lib")
        if os.path.isdir(rocm_lib):
            cur_ld = env.get("LD_LIBRARY_PATH", "")
            if rocm_lib not in cur_ld.split(":"):
                env["LD_LIBRARY_PATH"] = f"{rocm_lib}:{cur_ld}" if cur_ld else rocm_lib

    if a.dry_run:
        out = {
            "engine": str(a.engine_bin.expanduser().resolve()),
            "args": ["--serve", *eng_args],
            "host": a.host,
            "port": a.port,
            "env": {k: env[k] for k in sorted(env) if k.startswith(("HY4_", "HIP_", "OMP_")) or k == "LD_LIBRARY_PATH"},
        }
        print(json.dumps(out, indent=2))
        return 0

    log_path = a.log or Path(tempfile.gettempdir()) / f"strata-hy4-{a.port}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")

    stop_tail = threading.Event()
    tail_thread = threading.Thread(target=_tail_log_to_stderr, args=(log_path, stop_tail), daemon=True)
    tail_thread.start()

    print(f"[hy4-serve] starting {a.engine_bin.name} (context={a.max_context}, prefill_batch={a.prefill_batch}, "
          f"draft={'on (' + str(a.spec_block) + ')' if draft_path else 'off'}, "
          f"expert_adapt={'on' if use_adapt else 'off'}) ...", flush=True)
    srv.ENGINE_READY_S = 300.0
    engine = srv.StrataEngine(str(a.engine_bin.resolve()), eng_args, cwd=str(ROOT), log=str(log_path), env=env)
    engine.silence_s = 300.0

    sampling_defaults = {"temperature": float(a.temperature)}
    svc = srv.Service(
        engine,
        tok,
        tpl,
        model_name=a.model_name,
        vision=None,
        sampling_defaults=sampling_defaults,
        fit_max_tokens=a.fit_max_tokens,
    )
    svc.stop_ids = {eos_id}
    svc.hy4_tools = True
    svc.set_aliases(["hy4", "hy4-flash", "hunyuan-hy4-flash", "qwen3.8-flash-next"])
    svc.backend = "hip"
    svc.gpu_indices = [a.gpu] + ([a.peer] if a.peer is not None else [])
    svc.gpu_index = a.gpu if a.gpu is not None else 0
    svc.api_monitor = True
    if a.api_key.strip():
        svc.api_key = srv.api_key_of(a.api_key)

    orig_encode = svc.encode_prompt

    def _hy4_encode_prompt(messages, tools, kwargs):
        _, thinking_on = tpl.map_effort(kwargs)
        kwargs["enable_thinking"] = thinking_on
        return orig_encode(messages, tools, kwargs)

    svc.encode_prompt = _hy4_encode_prompt

    httpd = srv.serve(svc, host=a.host, port=a.port)
    here = "127.0.0.1" if a.host in ("0.0.0.0", "", "::") else a.host
    print(f"\n[hy4-serve] READY on http://{here}:{a.port}/", flush=True)
    print(f"  - Web Chat & Monitor UI : http://{here}:{a.port}/", flush=True)
    print(f"  - OpenAI Chat API       : http://{here}:{a.port}/v1/chat/completions  (model: {a.model_name})", flush=True)
    print(f"  - Anthropic Messages API: http://{here}:{a.port}/v1/messages", flush=True)
    print(f"  - Engine Log            : {log_path}\n", flush=True)
    if a.open:
        import webbrowser
        webbrowser.open(f"http://{here}:{a.port}/")

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[hy4-serve] shutting down ...", flush=True)
    finally:
        httpd.shutdown()
        engine.close()
        stop_tail.set()
        tail_thread.join(timeout=1.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
