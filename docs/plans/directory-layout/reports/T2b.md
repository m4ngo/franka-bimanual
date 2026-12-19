# T2b report: policy, containers, docs (finishing T2)

## Changed
- `Dockerfile`: COPY sources now `policy/cluster/{train,train_multigpu,train_diffusion_multigpu}.sh`, destinations and `chmod` under `/workspace/policy/cluster/`. (T2 had pointed `train.sh` at `policy/training/train.sh`, which is a different file; the root `train.sh` it replaces is the ACT cluster script now at `policy/cluster/train.sh`.)
- `policy/cluster/train_act_4gpu.slurm`: runs `/workspace/policy/cluster/train_multigpu.sh`.
- `docker_instruct.md`: lines 50 and 69 name `policy/cluster/train_multigpu.sh`.
- `policy/dp_bridge/policy_server.py:14`: `residual_wrapper` is now `rollouts/residual/policy_wrapper.py`.
- `policy/tillicum/eval_libero.slurm:16`: `sysid/multi-fast/docs/...`.

## Read through, no change needed
`submit_diffusion_train.sh`, `submit_libero_{train,eval}.sh`, `send_datasets.sh`, `fetch_policies.sh`, `progress.sh`, `train_libero.slurm`, `eval_libero.slurm`, `dp_server.sh`, `Dockerfile*`: module names (`rollouts.libero_sim.*`, `policy.sail_bridge.*`), venv paths and doc references all name existing files.
`sync.sh` and `submit_diffusion_train.sh` agree per S3: sync stages policy/rollouts files at repo-relative paths, the flat `lerobot_robot_bimanual_franka/` stub (4 files + `__init__`), `franka_config/`, and `config/*.yaml`; submit checks exactly those (recipe, `diffusion_recipe.py`, bspline `ema_model.py`, stub `ee_state.py`, `franka_config/__init__.py`, `config/control.yaml`). Sources in sync.sh all exist (ema_model.py only inside the uninitialised submodule here). `sync.sh multifast` reads `sysid/multi-fast/` and writes the remote `$DEST/multi-fast/`; the remote layout is left as it was (nothing in the brief or S3 moves it; consumers on the cluster use it).

## Findings kept (checker false positives / non-layout)
- `rollouts/baselines/...` flagged as old `baselines/`: README.md, bspline_bridge/train.py, sail_bridge/{train,policy_server}.py, tillicum/sync.sh:43. New path, correct.
- Upstream-internal `robomimic/scripts/train.py`, `scripts/train.py:235`: SAIL.md 44/83/141/195/253, sail_bridge/train.py 11/23/58. Kept.
- `bspline_policy/.../scripts/policy_local_bspline.py` in BSPLINE_POLICY.md:71: upstream-internal, kept.
- sync.sh 108/110/112 `scripts/cluster/*_tillicum.slurm`: multi-fast-internal paths (relative to `sysid/multi-fast/`), kept. sync.sh 109/112/117 `$DEST/multi-fast/`: remote layout, kept (see above).
- `policy/pipelines/example.yaml` / `pickup-bowl.yaml` (README.md:147-148, train_pipeline.py:40,127, libero-90-9.yaml:3): never existed in git at the baseline (`git ls-tree -r d5321e9` lists only `libero-90-9.yaml`). Not a layout regression; left.

## Validation
- `python3 tests/check_layout.py`, findings in my files: only the kept items above remain.
- V2: `python3 -m compileall -q -x 'policy/(sail|bspline_policy)/' policy` ok.
- V3: `bash -n` on every `policy/**/*.sh`, `policy/cluster/train_act_4gpu.slurm`, `policy/tillicum/*.slurm`: no failures. `.slurm` also read by eye.
- Every non-`--from` COPY source in `Dockerfile`, `policy/tillicum/Dockerfile{,.eval,.dp}` is tracked (`sysid/__init__.py`, `sysid/multifast.py`, `requirements.txt`, `policy/...`) except the `sysid/multi-fast/*` submodule contents, which are empty in this worktree (submodule not initialised).

## Choices
- Dockerfile: cluster scripts land at `/workspace/policy/cluster/` (mirrors the repo path) rather than keeping `/workspace/scripts/`; `train_act_4gpu.slurm` and docker_instruct.md follow.
- sync.sh remote `$DEST/multi-fast/` kept unchanged.
- Dangling `pipelines/example.yaml` references left as is.
