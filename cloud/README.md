# H100 droplet: one command from boot to trained networks

> **Bot A only, with a training-bug alarm:** see [`bota/README.md`](bota/README.md)
> (`cloud/bota/launch.sh <ip>`). This page describes the first pipeline (xnor, Bot A, Bot D).

The droplet trains **xnor → Bot A → Bot D** unattended. Bots B and C are not trained.

Two computers, two roles:
- **SSH computer** (one fixed IP): holds the settings file, starts and watches the droplet.
- **Web computer**: only the DigitalOcean and Hugging Face websites in a browser. It checks the
  results and destroys the droplet. It needs no SSH key, no settings file and no repo.

Everything is started by one line on the SSH computer:

```bash
~/Documentos/Chess/minifish/cloud/launch.sh <droplet-ip>
```

| file | runs on | what it does |
|---|---|---|
| `launch.sh` | SSH computer | copies the secrets and `droplet.sh` over SSH, starts it in a `tmux` session; also `logs`, `step`, `status`, `attach` |
| `droplet.sh` | droplet | packages, scratch disk, clone, parallel downloads + image builds, uploads, training, final upload |
| `hf_sync.py` | droplet | uploads new/changed files in `results/` and the logs to a private Hugging Face repo every 5 min |
| `upload_extras.sh` | SSH computer, once | uploads the git-ignored files training needs to a private Hugging Face dataset |
| `droplet.env.example` | SSH computer | template for the secrets and settings file |

## Where everything lives

| what | where it comes from |
|---|---|
| code | GitHub `monics-hub/minifish` + `monics-hub/xnorchess` (private), read-only token |
| linrock's data, ~350 GB | Hugging Face `linrock/bullet-training-data` (public), 8 files at a time, to the 5 TB scratch disk |
| git-ignored files: `xnorchess/data/ccrl/*` (617 MB), linrock's `*.rearranged.8-bit.nnue` (49 KB) | your private HF dataset `HF_EXTRAS_REPO` |
| checkpoints, logs, exported networks | uploaded to your private HF model repo `HF_RESULTS_REPO`, under `run-<date>/` |

Why Hugging Face for the results instead of copying them to a computer: the droplet pushes them
even when both computers are off or asleep, the web computer can check them in a browser, and
they survive the droplet being destroyed.

## One-time preparation (before creating the droplet)

1. **Push the code.** The droplet clones from GitHub, so everything has to be pushed,
   including this `cloud/` folder, the new `get_data.sh` and `xnorchess`'s unpushed commit.
2. **GitHub token:** github.com → Settings → Developer settings → Fine-grained tokens. Grant access
   to only `minifish` and `xnorchess`, with *Contents: Read-only*, and a short expiry date.
3. **Hugging Face token:** huggingface.co/settings/tokens → *Fine-grained*. Give it read and write
   access to only `YOUR_USER/minifish-extras` and `YOUR_USER/minifish-results`. (Create both repos
   as private first, or give the token permission to create repos.)
4. **Claude Code: no token needed.** Only if something breaks, sign in on the droplet itself
   (see "If something fails" below). That login lives only on the droplet and disappears when it
   is destroyed. `claude setup-token` would also work: put its output in
   `CLAUDE_CODE_OAUTH_TOKEN`. But that token belongs to your Claude account, lasts one year, and the
   docs give no way to revoke it or make it shorter, so it is left empty by default.
5. **Settings file, on the SSH computer only:**
   ```bash
   mkdir -p ~/.config/minifish && cp ~/Documentos/Chess/minifish/cloud/droplet.env.example ~/.config/minifish/droplet.env && chmod 600 ~/.config/minifish/droplet.env
   ```
   Fill it in. It is never committed: `launch.sh` sends it over SSH into `/root/.minifish.env`
   (mode 600).
6. **Upload the git-ignored files (from the computer that has them):**
   ```bash
   python3 -m venv ~/.hfvenv && ~/.hfvenv/bin/pip install -U "huggingface_hub[hf_xet]"
   ```
   ```bash
   HF=~/.hfvenv/bin/hf ~/Documentos/Chess/minifish/cloud/upload_extras.sh
   ```
7. **SSH key, SSH computer only:** add its public key in DigitalOcean (Settings → Security →
   SSH keys). Create one with `ssh-keygen -t ed25519` if it has none; the public key is
   `~/.ssh/id_ed25519.pub`.
8. **Firewall (optional):** Networking → Firewalls → inbound SSH (22) only from the SSH
   computer's public IP (`curl -4 ifconfig.me` on it). Without a firewall it is still safe:
   with an SSH key, password login is off.
9. **Web computer:** sign in to DigitalOcean and Hugging Face in its browser once and check you
   can see the project and the private repos. Nothing else to install.

## The day

1. Create the GPU Droplet (either computer): H100 × 1, on-demand, NVIDIA AI/ML-ready image, the
   SSH computer's key, no backups, no extra volume.
2. On the SSH computer, as soon as it shows an IP:
   ```bash
   ~/Documentos/Chess/minifish/cloud/launch.sh <droplet-ip>
   ```
3. Watch it from the SSH computer:
   ```bash
   ~/Documentos/Chess/minifish/cloud/launch.sh <droplet-ip> status
   ```
   `logs` follows the overview and `step` follows the step running now.
   Or from the web computer: see below.
4. When `STATUS.txt` says `ALL DONE` and `final upload OK`, destroy the droplet from either
   computer (or set `AUTO_DESTROY=1` + `DO_TOKEN` so it destroys itself, see below).

### From the web computer

- **Progress:** open `https://huggingface.co/YOUR_USER/minifish-results`, the newest `run-…`
  folder, then `logs/minifish-logs/STATUS.txt`. It is updated every 5 minutes. `current.log`
  shows the step running now.
- **Destroy (stops the billing):** DigitalOcean → the droplet → **Destroy**. Powering it off
  does not stop the billing. Destroy only after `STATUS.txt` says `final upload OK`; otherwise
  check that the last checkpoints are on Hugging Face first.
- **Emergency terminal without SSH:** droplet page → **Access → Launch Droplet Console** opens a
  root terminal in the browser. From there: `tmux attach -t minifish`, `cat
  /root/minifish-logs/STATUS.txt`, or `claude`. The console itself connects over SSH (port 22)
  from DigitalOcean addresses that are not published, so **if the firewall only allows the SSH
  computer, open it first**: Networking → Firewalls → your firewall → Inbound rules → SSH → set
  Sources to *All IPv4* and *All IPv6* → Save. The change applies to the running droplet;
  training continues. Put the SSH computer's IP back afterwards. Never edit the *outbound*
  rules: training needs them to download and upload. Check once, while the droplet runs, that
  the console works on GPU Droplets with the AI/ML image (not verified).
- **Plain SSH from the web computer** also needs its key on the droplet: adding a key in
  DigitalOcean's settings later does not reach a droplet that already exists. In the Droplet
  Console, append the web computer's public key (`~/.ssh/id_ed25519.pub` on it) to
  `/root/.ssh/authorized_keys`, and allow its IP in the firewall.

What runs, in order (each step logs to `/root/minifish-logs/<step>.log`):

| step | what | rough H100 time (estimates; not measured) |
|---|---|---|
| `system`, `code` | apt, Docker + NVIDIA toolkit if missing, scratch disk, clone | minutes |
| `data` ∥ `extras` ∥ `images` ∥ `claude` | in parallel | download speed decides: ~30–90 min |
| `gpu-check` | CUDA visible inside the training container | seconds |
| `xnor-joint`, `xnor-detached` | `xnor/pipeline.sh train joint|detached` | 2–4 h |
| `bota-pilot` | 3 short runs + size report → largest HL that fits 64 KiB | part of Bot A |
| `bota-train-hl<HL>` | 3 seeds at that HL | 2–4 h with the pilot |
| `botd-hessian`, `botd-mother`, `botd-split`, `botd-train`, `botd-control` | Bot D chain (mother = HL 144, seed 1) | 2–4 h |

The first minutes of each step's log show the real speed. If a step fails, its log says why;
the next experiment starts anyway.

## Uploads during training

`hf_sync.py` uploads every new or changed file under `results/` (`latest.pt`, `train_log.jsonl`,
`stage*-final.pt`, `final.pt`, exported networks) and all logs, every `UPLOAD_EVERY` seconds
(300 by default). It does not upload after every superbatch: on an H100 a superbatch takes only
seconds, and one commit per superbatch would hit the Hub's commit rate limit. If the droplet
dies, you lose at most the last five minutes. Half-written files are skipped until the next pass.

Get the results on the SSH computer:
```bash
~/.hfvenv/bin/hf download YOUR_USER/minifish-results --local-dir ~/Documentos/Chess/droplet-results
```

## If something fails while the droplet is running

- Fix the code on the SSH computer, push it, then run `launch.sh <ip>` again. It pulls the new commits,
  skips finished steps (`/root/minifish-state/*.done`) and resumes training from `latest.pt`. To
  redo a step, delete its `.done` file.
- Or fix it on the droplet with Claude Code, already installed by `droplet.sh`:
  ```bash
  ssh root@<droplet-ip>
  ```
  ```bash
  cd /root/Chess/minifish && claude
  ```
  The first time, `claude` shows a login URL (press `c` to copy it). Open it in a browser on
  any computer, sign in, and paste the code it shows back into the terminal. If pasting does
  nothing, run `claude auth login` instead. Before destroying the droplet you can run `/logout`;
  destroying it deletes the login anyway. Claude Code refuses
  `--dangerously-skip-permissions` as root, so use it in normal mode.
  Then `bash /root/droplet.sh` (inside `tmux attach -t minifish`) continues.

## Settings (in `droplet.env`)

| variable | default | |
|---|---|---|
| `XNOR_VARIANTS` | `joint detached` | |
| `BOTA_SEEDS` | `1 2 3` | |
| `BOTA_HL` | empty | set it to skip the pilot |
| `BOTA_HL_FALLBACK` | `192` | used only if the size report fails |
| `BOTD_MOTHER_SEEDS` | `1 2 3` | `1` saves about a third of Bot D's time; the split uses seed 1 |
| `UPLOAD_EVERY` | `300` | seconds |
| `DOWNLOAD_JOBS` | `8` | files downloaded at once |
| `AUTO_DESTROY`, `DO_TOKEN` | `0`, empty | destroys the droplet 10 min after a fully successful, fully uploaded run (cancel: `touch /root/KEEP`). Never after a failure |

A powered-off droplet is still billed, so destroying it is the only way to stop paying.
