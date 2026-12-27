# GPU Mode Panel (NOBARA-PC / RX 9070)

Web control panel (`:8899`) that switches one GPU between three mutually
exclusive modes: **Game** (gamescope + Sunshine), **strata LLM** (`:8081`),
and **ComfyUI** (`:8188`).

## Strata model switching

The strata card has a **model selector**. Switching models **ejects the old
model first** — all strata services are stopped, leftover `serve.server` /
engine processes are killed and waited on until gone (VRAM/RAM released) —
then the selected model's service is started and the panel waits for
`/health` `loaded:true` before reporting ready.

Models are registered in `MODELS` in `server.py`. Each entry has a systemd
user service and a list of files that must exist; models with missing files
are shown **disabled** in the UI and rejected by `POST /switch`.

| id | Model | Service | Notes |
| --- | --- | --- | --- |
| `qwen4-35b-mxfp4` | Qwen4-35B-A3B MXFP4 | `strata-qwen4-35b.service` | prod v0.8.0, MTP + vision, 262k |
| `jamesrogers-mxfp4` | Qwen3.8 Flash Next MXFP4 (jamesrogers) | `strata-jamesrogers.service` | ngramQ8-NextN gguf, no-MTP |
| `nemochonk-nano-95b` | NemoChonk-Nano-95B-A7B (Mistral 5) | `strata-nemochonk.service` | Ultra `.strata` pack, DMTP5 + vision, 262k; first prefill is slow while experts stream in |
| `tsaipifong-mxfp4` | Qwen3.8 Flash Next MXFP4 (tsaipifong) | `strata-mxfp4.service` | currently unavailable: `packs/tsaipifong-mxfp4` missing on .67 |

## Files

- `server.py` — the panel (HTTP API: `GET /`, `GET /status`, `POST /switch`
  with `{mode, model}`).
- `strata-on.sh` — installed as `~/.local/bin/strata-on.sh`; takes an
  optional model id argument, ejects all strata services, starts the target
  service and waits for it to load.
- `strata-nemochonk.service` — systemd user unit for the NemoChonk model.
- `strata-nemochonk-ultra-panel.json` — example panel run config for
  NemoChonk-Nano-95B-A7B (Ultra pack); adjust paths for your host.

## NemoChonk: preload all experts into pinned RAM

The ncx engine splits experts into a VRAM hot pool, a pinned-RAM tier
(populated at load by `pread` in hotness order), and the rest stay in the
mapped pack file and are read from NVMe on demand (`fetch_expert` SSD
staging path). The auto pinned budget is `MemAvailable - 2 GiB`, which on
NOBARA-PC (62 GiB RAM) left the coldest experts on NVMe and made the first
prefill very slow.

To pin **every** expert, pass a hand-written `--ram-gib` in the run config's
**`user_args`** (not `args` — serve strips/recomputes `--ram-gib` in `args`
every start; a flag in `user_args` is kept):

```json
"user_args": ["--ram-gib", "44"]
```

With the Ultra pack (expert section 42.213 GiB) this loads
`pinned RAM 42.21 GiB` — all 14,336 slabs — so `fetch_expert` never takes
the SSD path. Cost: ~42 GiB of RAM pinned for as long as the model runs, so
switch away (eject) before starting another large model.

## Deployment (.67)

```sh
# panel
systemctl --user enable --now gpu-mode-panel.service   # serves :8899
# strata model services are started on demand by strata-on.sh (not enabled)
systemctl --user daemon-reload
```

Paths in `MODELS` checks and the systemd units are absolute
(`/home/nobara-user/...`); adjust them when deploying to another host.
