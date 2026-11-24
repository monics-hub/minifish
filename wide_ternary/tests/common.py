"""Shared helpers of the Bot A test scripts (standard library only)."""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.dirname(HERE)
ROOT = os.path.dirname(WT)


def runtime():
    for rt in (os.environ.get("CONTAINER_RT"), "podman", "docker"):
        if rt and shutil.which(rt):
            return rt
    sys.exit("podman or docker is needed")


def build(src, out, net=None, env=None, mode="submission"):
    """Run build_engine.sh in the container; returns sizes.json content."""
    os.makedirs(out, exist_ok=True)
    cmd = [runtime(), "run", "--rm", "-v", f"{ROOT}:/work", "-v", f"{os.path.abspath(out)}:/out",
           "-w", "/work"]
    for k, v in (env or {}).items():
        cmd += ["-e", f"{k}={v}"]
    extra = []
    if net == "empty":
        extra = ["empty"]
    elif net:
        rel = os.path.relpath(os.path.abspath(net), ROOT)
        if rel.startswith(".."):                      # net outside minifish/: copy it into out/
            shutil.copy(net, os.path.join(out, "net.wtn"))
            extra = ["/out/net.wtn"]
        else:
            extra = [rel]
    cmd += [os.environ.get("BUILD_IMAGE", "minifish-dev-trixie"), "bash", "wide_ternary/scripts/build_engine.sh",
            os.path.relpath(src, ROOT), "/out", mode] + extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"build failed ({src}, {net}):\n{r.stdout}\n{r.stderr}")
    if mode != "submission":
        return os.path.join(out, f"stockfish-{mode}")
    with open(os.path.join(out, "sizes.json")) as f:
        return json.load(f)


