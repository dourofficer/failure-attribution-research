# Current state

Read this first. Update it in the same step whenever a campaign opens or closes, a run starts or ends, or something starts waiting on [RESEARCHER]. Rewrite "Next step" at the end of every session.

## Active campaigns
<!-- one line each: folder · node id · what it waits on -->
- none

## Live runs
<!-- one line each: experiment · cards · tmux session · output folder · started YYYY-MM-DD -->
- none

## Waiting on [RESEARCHER]
- C004, C005 and C006: closed and not committed; a commit awaits [RESEARCHER]'s word.
- C003: a rebuild of `notes/workpackages/wp1.pdf` (no `pdflatex` on the `ccdsAAI` login node; `wp1.tex` was revised on 2026-11-29 and has not been compiled); a line in `CLAUDE.md`'s compute rules pointing to `~/slurm.md`.
- `sudo apt install python3.12-dev` (safe now: `cp_step_embeddings` finished 2026-11-28). `flash-linear-attention` is installed (2026-11-28) but its Triton kernels cannot compile without `Python.h`, so Qwen3.5-9B still runs its linear-attention layers on the slow PyTorch fallback. Do not install it while an embedding run is live or half-finished: the fast kernel differs from the fallback by about 0.1–0.5% and the two must not be mixed in one cache.

## Next step
<!-- what the next session should pick up, in a few lines -->
- C006 closed 2026-12-02 (D006, worked): the current set-size losses give at most 0.008 smaller sets than early-stopped cross-entropy on PRM800K. [RESEARCHER] will refine the set-size method. Discussed, none agreed: the full 576-run set-size grid at 300 epochs (the report `notes/reports/2026-12-01-conformal-training-prm800k/report.tex` describes that grid, its numbers come from 288 runs at 150 epochs with the 24 selected runs retrained for 300); a prefix-label formulation (0 before the first error, 1 from it onwards), which would be a new campaign; more seeds, weights above 2, a position-only baseline. Compute: node06, `sbatch -p PH100q -w node06 --gres=gpu:<n>`; 4 of its 8 H100 belong to another user; no holder allocation. C005 superseded outputs are in `/export/home3/thanhdo/scratch/c005_superseded/`.
- C004 closed 2026-11-30 (D004, failed), not committed yet; its x labels in `plots/summary.png` (`src/utils/cp_alpha_report.py`) are crowded.
- C003 closed 2026-11-29 (D003, worked) and is committed on `main` as `dab4e31`, not pushed.
- `/tmp` is node-local on the cluster: anything a Slurm job reads must sit under the shared home.
- Compute is now the `ccdsAAI` Slurm cluster: no GPU on the login node, so smoke runs need `srun -p RTXA6Kq --gres=gpu:1 -c 4`; full runs use `sbatch -p RTXA6Kq --gres=gpu:4 -c 16`. Models are under `/export/home3/thanhdo/hub/Qwen/`; `model/qwen3_5_9b_frozen_v1` still names `/home/thanhdo/hub/`, so Qwen3.5-9B is used from its C002 cache only.
- The example campaign, node `D001`, example setups and `probe_layer_sweep` are template references; they can be deleted on [RESEARCHER]'s word.
- `notes/far-survey/scripts/` lacks the survey's build helpers (see its README), so `notes/far-survey/build.sh` cannot run until they are restored.
