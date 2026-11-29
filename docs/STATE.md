# Current state

Read this first. Update it in the same step whenever a campaign opens or closes, a run starts or ends, or something starts waiting on [RESEARCHER]. Rewrite "Next step" at the end of every session.

## Active campaigns
<!-- one line each: folder · node id · what it waits on -->

## Live runs
<!-- one line each: experiment · cards · tmux session · output folder · started YYYY-MM-DD -->

## Waiting on [RESEARCHER]
- C003: a rebuild of `notes/workpackages/wp1.pdf` (no `pdflatex` on the `ccdsAAI` login node; `wp1.tex` was revised on 2026-11-29 and has not been compiled); a line in `CLAUDE.md`'s compute rules pointing to `~/slurm.md`.
- A commit of campaign D002 (code, setups, docs); everything is still uncommitted.
- `sudo apt install python3.12-dev` (safe now: `cp_step_embeddings` finished 2026-11-28). `flash-linear-attention` is installed (2026-11-28) but its Triton kernels cannot compile without `Python.h`, so Qwen3.5-9B still runs its linear-attention layers on the slow PyTorch fallback. Do not install it while an embedding run is live or half-finished: the fast kernel differs from the fallback by about 0.1–0.5% and the two must not be mixed in one cache.

## Next step
<!-- what the next session should pick up, in a few lines -->
- C003 closed 2026-11-29 (D003, worked): no set-size gain from conformal training as implemented, on two backbones; the set-size loss on `1 − π` does not track set size and must be revised before Work Package 1 goes to the synthetic corpus. No campaign is active. The natural next discussion, not yet agreed: a campaign that computes the set-size loss on log-probabilities (D003 "Left open"), possibly with training at α = 0.2. The C003 lines below predate the closing.
- C003 (node D003, parent D002): `cp_step_embeddings_qwen3_emb8b` and `cp_pca_inputs` are built and smoked (2026-11-29, 1 card on `node16`); new setups `model/qwen3_embedding_8b_frozen_v1` and `dataset/actprm_first_error_16to60_v2` are written. Both were launched on "go" (2026-11-29) as Slurm jobs 1130273 (rerun 1130275) and 1130276; the cards take one process each, so every later script must use one process per card; when they end, append the results to their worklogs and set the rows to done. `cp_ce_select` is built and smoked (1 card, 1 minute) and waits for "go"; submit it with `sbatch -p RTXA6Kq --gres=gpu:4 -c 16` once `cp_pca_inputs` has its `.done`. Still to build: `cp_dpsm_8to2` and `cp_inbatch_quantile`; both use `src/utils/cp_runs.py` with one arm that inherits depth, input and width from `assets/experiments/c003_conformal_training_reduced_scorer/cp_ce_select/transformer/best.json`, and `cp_train` already has the `dpsm` and `inbatch` modes with step logging. Their set-size weights come from `cp_ce_select/grad_ratio.json`; the rule for turning the ratio into three weights is to be settled with [RESEARCHER] when that file exists (the ratio differs by temperature and over training).
- `/tmp` is node-local on the cluster: anything a Slurm job reads must sit under the shared home.
- Compute is now the `ccdsAAI` Slurm cluster: no GPU on the login node, so smoke runs need `srun -p RTXA6Kq --gres=gpu:1 -c 4`; full runs use `sbatch -p RTXA6Kq --gres=gpu:4 -c 16`. Models are under `/export/home3/thanhdo/hub/Qwen/`; `model/qwen3_5_9b_frozen_v1` still names `/home/thanhdo/hub/`, so Qwen3.5-9B is used from its C002 cache only.
- Campaign C002 (node D002) is closed and still uncommitted.
- The example campaign, node `D001`, example setups and `probe_layer_sweep` are template references; they can be deleted on [RESEARCHER]'s word.
- `notes/far-survey/scripts/` lacks the survey's build helpers (see its README), so `notes/far-survey/build.sh` cannot run until they are restored.
