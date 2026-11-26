#!/usr/bin/env python3
"""
Upload training outputs to a private Hugging Face repo while the droplet trains.

    hf_sync.py --repo USER/minifish-results --root /root/Chess --prefix run-20261124-0930 \
        --watch minifish/xnor/results minifish/wide_ternary/results minifish/wide_binary/results \
        --watch-abs /root/minifish-logs [--every 300] [--once]

Every --every seconds it looks for files that are new or changed (size or mtime) under the
watched folders and uploads them in ONE commit, at <prefix>/<path relative to --root>
(files under --watch-abs folders go to <prefix>/logs/...). That uploads each run's latest.pt,
train_log.jsonl, stage*-final.pt / final.pt, exported networks and the console logs.
A superbatch takes seconds on an H100, so uploading after every one would hit the Hub's commit
rate limit; one commit every few minutes means at most that much training is ever lost.

A file is uploaded only if it did not change while it was being read (no half-written
checkpoints). Failed uploads are retried at the next pass. --once does a single pass and exits
non-zero if anything failed (used for the final upload). --put LOCAL=PATH_IN_REPO uploads single
files to an exact place (e.g. an alarm file to <prefix>/STOP.md). Needs huggingface_hub and HF_TOKEN.
"""
import argparse
import os
import sys
import time

SKIP_SUFFIXES = (".tmp", ".partial", ".lock")
MAX_BYTES = 4 << 30          # never read anything larger than 4 GiB into memory


def log(msg):
    print(time.strftime("%H:%M:%S"), "[hf_sync]", msg, flush=True)


def scan(folders, puts=()):
    """{local path: (size, mtime_ns, path in repo)} for every file under the watched folders."""
    out = {}
    for local, path_in_repo in puts:
        try:
            st = os.stat(local)
            out[local] = (st.st_size, st.st_mtime_ns, path_in_repo)
        except FileNotFoundError:
            pass
    for local_root, repo_root in folders:
        if not os.path.isdir(local_root):
            continue
        for d, _, names in os.walk(local_root):
            for n in names:
                if n.endswith(SKIP_SUFFIXES) or n.startswith("."):
                    continue
                p = os.path.join(d, n)
                try:
                    st = os.stat(p)
                except FileNotFoundError:
                    continue
                if st.st_size > MAX_BYTES:
                    continue
                rel = os.path.relpath(p, local_root).replace(os.sep, "/")
                out[p] = (st.st_size, st.st_mtime_ns, f"{repo_root}/{rel}")
    return out


def read_stable(path, size, mtime_ns):
    """The file's bytes, or None if it changed (or vanished) while it was read."""
    try:
        with open(path, "rb") as f:
            data = f.read()
        st = os.stat(path)
    except OSError:
        return None
    if (st.st_size, st.st_mtime_ns) != (size, mtime_ns) or len(data) != size:
        return None
    return data


def one_pass(api, repo, folders, sent, puts=()):
    from huggingface_hub import CommitOperationAdd
    now = scan(folders, puts)
    changed = {p: v for p, v in now.items() if sent.get(p) != v[:2]}
    if not changed:
        return True
    ops, batch = [], {}
    for p, (size, mtime, path_in_repo) in sorted(changed.items()):
        data = read_stable(p, size, mtime)
        if data is None:            # being written right now: next pass
            continue
        ops.append(CommitOperationAdd(path_in_repo=path_in_repo, path_or_fileobj=data))
        batch[p] = (size, mtime)
    if not ops:
        return True
    try:
        api.create_commit(repo_id=repo, repo_type="model", operations=ops,
                          commit_message=f"sync {len(ops)} file(s)")
    except Exception as e:          # network, rate limit, ...: retried at the next pass
        log(f"upload of {len(ops)} file(s) failed: {type(e).__name__}: {str(e)[:300]}")
        return False
    sent.update(batch)
    total = sum(v[0] for v in batch.values())
    log(f"uploaded {len(ops)} file(s), {total / 1e6:.1f} MB: "
        + ", ".join(sorted(os.path.basename(p) for p in batch)[:8]) + (" ..." if len(batch) > 8 else ""))
    return len(batch) == len(changed)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--root", required=True, help="paths in the repo are relative to this folder")
    ap.add_argument("--prefix", required=True, help="top folder in the repo for this droplet run")
    ap.add_argument("--watch", nargs="*", default=[], help="folders relative to --root")
    ap.add_argument("--watch-abs", nargs="*", default=[], help="folders uploaded under <prefix>/logs/<name>")
    ap.add_argument("--put", nargs="*", default=[], metavar="LOCAL=PATH_IN_REPO",
                    help="single files uploaded to exactly PATH_IN_REPO")
    ap.add_argument("--every", type=int, default=300)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import HfApi
    api = HfApi()   # reads HF_TOKEN
    api.create_repo(args.repo, repo_type="model", private=True, exist_ok=True)

    folders = [(os.path.join(args.root, w), f"{args.prefix}/{w.strip('/')}") for w in args.watch]
    folders += [(w, f"{args.prefix}/logs/{os.path.basename(w.rstrip('/'))}") for w in args.watch_abs]
    puts = [tuple(x.split("=", 1)) for x in args.put]
    sent = {}
    if args.once:
        ok = one_pass(api, args.repo, folders, sent, puts)
        if ok:                      # a file that was being written: one more try
            ok = one_pass(api, args.repo, folders, sent, puts)
        sys.exit(0 if ok else 1)
    log(f"watching {len(folders)} folder(s), every {args.every} s -> {args.repo}/{args.prefix}")
    while True:
        one_pass(api, args.repo, folders, sent, puts)
        time.sleep(args.every)


if __name__ == "__main__":
    main()
