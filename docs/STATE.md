# Current state

Read this first. Update it in the same step whenever a campaign opens or closes, a run starts or ends, or something starts waiting on [RESEARCHER]. Rewrite "Next step" at the end of every session.

## Active campaigns
<!-- one line each: folder · node id · what it waits on -->
- `docs/campaigns/2026-11-29-C003_conformal_training_reduced_scorer` · D003 · nothing built yet; first build is `cp_step_embeddings_qwen3_emb8b`

## Live runs
<!-- one line each: experiment · cards · tmux session · output folder · started YYYY-MM-DD -->
- none

## Waiting on [RESEARCHER]
- C003: a rebuild of `notes/workpackages/wp1.pdf` (no `pdflatex` on the `ccdsAAI` login node; `wp1.tex` was revised on 2026-11-29 and has not been compiled); a line in `CLAUDE.md`'s compute rules pointing to `~/slurm.md`.
- A commit of campaign D002 (code, setups, docs); everything is still uncommitted.
- `sudo apt install python3.12-dev` (safe now: `cp_step_embeddings` finished 2026-11-28). `flash-linear-attention` is installed (2026-11-28) but its Triton kernels cannot compile without `Python.h`, so Qwen3.5-9B still runs its linear-attention layers on the slow PyTorch fallback. Do not install it while an embedding run is live or half-finished: the fast kernel differs from the fallback by about 0.1–0.5% and the two must not be mixed in one cache.

## Next step
<!-- what the next session should pick up, in a few lines -->
- C003 (node D003, parent D002) opened 2026-11-29: the D002 question again with whitened PCA inputs, a smaller scorer, an 8,000 / 2,000 split, an in-batch quantile arm and two backbones. Nothing is built. Build and smoke `cp_step_embeddings_qwen3_emb8b` first (new setups `model/qwen3_embedding_8b_frozen_v1` and `dataset/actprm_first_error_16to60_v2`), then `cp_pca_inputs`, then `cp_ce_select`; hand run cards before each launch (`Launch: ask`).
- Compute is now the `ccdsAAI` Slurm cluster: no GPU on the login node, so smoke runs need `srun -p RTXA6Kq --gres=gpu:1 -c 4`; full runs use `sbatch -p RTXA6Kq --gres=gpu:4 -c 16`. Models are under `/export/home3/thanhdo/hub/Qwen/`; `model/qwen3_5_9b_frozen_v1` still names `/home/thanhdo/hub/`, so Qwen3.5-9B is used from its C002 cache only.
- Campaign C002 (node D002) is closed and still uncommitted.
- The example campaign, node `D001`, example setups and `probe_layer_sweep` are template references; they can be deleted on [RESEARCHER]'s word.
- `notes/far-survey/scripts/` lacks the survey's build helpers (see its README), so `notes/far-survey/build.sh` cannot run until they are restored.
