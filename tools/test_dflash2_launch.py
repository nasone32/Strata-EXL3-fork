#!/usr/bin/env python3
"""tools/test_dflash2_launch.py - run_exl3.py's DFlash2 argument contract, checked without a GPU.

Covers draft_args (the exact engine flags), validate_dflash2 (the refusals) and make_config end to
end against tiny local fixture directories built under a tempdir: a minimal Qwen EXL3 model dir
(safetensors index + tokenizer) so the real family detection runs, a matching DFlash2 drafter dir,
and the refusal arms (missing drafter, MiMo family, peer device, spec out of range, inherited
--mtp-dir never reaching the engine args).  Run as
    python tools/test_dflash2_launch.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_exl3  # noqa: E402
from strata_experts import Refused  # noqa: E402

def check(name, ok):
    print(f"{'ok' if ok else 'FAIL':4} {name}")
    return ok

def base_args(**over):
    a = dict(draft="dflash2", dflash2_dir="/tmp/df2", spec=4, family="qwen", model_dir="/tmp/m",
             tokenizer="/tmp/tok", engine_bin="/tmp/e", gpu="0", peer_device=None, host="127.0.0.1",
             api_key=None, resident="all", cpu="off", cpu_threads=None, max_context=None, prefill=None,
             expert_cache="auto", peer_slots=None, expert_profile=None, no_expert_profile=True,
             mtp_dir=None, drafter=None, port=8085, open=False, reserve=2048, peer_reserve=4096,
             expert_vram=None, aux_cpus=None, dry_run=False, repack_in_memory=False,
             experts=None, ple_file=None)
    a.update(over)
    return SimpleNamespace(**a)

def make_fixture_qwen(root: Path):
    """A minimal Qwen EXL3 model dir: a safetensors index whose tensors name the Qwen grid, a
    config.json that is not mimo_v2, and a tokenizer directory with vocab.json/merges/token_type."""
    model = root / "model"
    model.mkdir(parents=True)
    wm = {"model.language_model.layers.0.mlp.experts.0.down_proj.trellis": "model-00001-of-00001.safetensors",
          "token_embd.weight": "model-00001-of-00001.safetensors",
          "output.weight": "model-00001-of-00001.safetensors"}
    (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    (model / "config.json").write_text(json.dumps({"model_type": "qwen4exp"}))
    (model / "ngram_embedding.safetensors").write_bytes(b"")   # the Qwen PLE table's presence check
    tok = root / "tokenizer"
    tok.mkdir()
    (tok / "vocab.json").write_text(json.dumps({"a": 0, "b": 1}))
    (tok / "merges.txt").write_text("\n")
    (tok / "token_type.json").write_text(json.dumps([1, 1]))
    drafter = root / "drafter"
    drafter.mkdir()
    (drafter / "config.json").write_text("{}")
    (drafter / "model.safetensors").write_bytes(b"")
    return model, tok, drafter

def main():
    ok = True
    # ---- draft_args: the exact engine flags, nothing else
    args = run_exl3.draft_args(base_args())
    ok &= check("draft_args: --draft dflash2 --draft-model --spec, nothing else",
                args == ["--draft", "dflash2", "--draft-model", "/tmp/df2", "--spec", "4"])
    ok &= check("draft_args: no --mtp / --spec-min-p / vocab flag leaks",
                not any(x in args for x in ("--mtp", "--spec-min-p", "--draft-vocab")))
    ok &= check("draft_args: --spec follows --spec",
                run_exl3.draft_args(base_args(spec=8)) == ["--draft", "dflash2", "--draft-model", "/tmp/df2", "--spec", "8"])

    p = run_exl3.parser()
    known = {action.dest for action in p._actions}
    ok &= check("parser: draft + dflash2_dir + spec registered", {"draft", "dflash2_dir", "spec"} <= known)

    # ---- validate_dflash2: the refusals
    def refuses(name, **over):
        try:
            run_exl3.validate_dflash2(base_args(**over))
            return check(name, False)
        except Refused:
            return check(name, True)
    ok &= refuses("refused: --family mimo (MiMo keeps its own drafter)", family="mimo")
    ok &= refuses("refused: no drafter directory", dflash2_dir="")
    ok &= refuses("refused: the drafter directory has no model.safetensors",
                  dflash2_dir="/nonexistent-xyz")
    ok &= refuses("refused: spec 1", spec=1)
    ok &= refuses("refused: spec 9", spec=9)
    with tempfile.TemporaryDirectory(prefix="dflash2-peer-ok-") as td:   # a real drafter dir for the accept case
        d = Path(td) / "drafter"
        d.mkdir()
        (d / "config.json").write_text("{}")
        (d / "model.safetensors").write_bytes(b"")
        try:
            run_exl3.validate_dflash2(base_args(peer_device=1, dflash2_dir=str(d)))
            ok &= check("accepted: --peer-device 1 (the Qwen expert tier)", True)
        except Refused as e:
            ok &= check(f"accepted: --peer-device 1 ({e})", False)

    # ---- make_config end to end against the fixture model
    with tempfile.TemporaryDirectory(prefix="dflash2-launch-test-") as td:
        model, tok, drafter = make_fixture_qwen(Path(td))
        cfg = run_exl3.make_config(base_args(model_dir=str(model), tokenizer=str(tok),
                                             dflash2_dir=str(drafter)))
        cargs = cfg["args"]
        ok &= check("make_config: the engine args carry the dflash2 flags",
                    "--draft" in cargs and cargs[cargs.index("--draft") + 1] == "dflash2" and
                    cargs[cargs.index("--draft-model") + 1] == str(drafter))
        ok &= check("make_config: no --mtp reached the engine", "--mtp" not in cargs)
        ok &= check("make_config: no --spec-min-p reached the engine", "--spec-min-p" not in cargs)
        # an inherited --mtp-dir must not reach the engine args either
        cfg2 = run_exl3.make_config(base_args(model_dir=str(model), tokenizer=str(tok),
                                             dflash2_dir=str(drafter), mtp_dir=str(model)))
        ok &= check("make_config: an inherited --mtp-dir is not forwarded", "--mtp" not in cfg2["args"])
        # a broken drafter dir is refused through make_config as well
        try:
            run_exl3.make_config(base_args(model_dir=str(model), tokenizer=str(tok),
                                           dflash2_dir=str(model / "nope")))
            ok &= check("make_config: a bad drafter dir is refused", False)
        except Refused:
            ok &= check("make_config: a bad drafter dir is refused", True)
        # a missing model directory is still refused first when no draft is asked for
        try:
            run_exl3.make_config(base_args(draft="mtp", model_dir=str(Path(td) / "missing")))
            ok &= check("make_config: a missing model dir is refused", False)
        except Refused:
            ok &= check("make_config: a missing model dir is refused", True)

    # the CLI wiring: a nonexistent model is refused before anything starts
    r = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "run_exl3.py"),
                        "--draft", "dflash2", "--model-dir", "/nonexistent-xyz"],
                       capture_output=True, text=True)
    ok &= check("cli: a bad model directory is refused", r.returncode != 0)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
