# Training on Tillicum with a container

Scope: this containerizes only the training step (`lerobot-train` on an ACT or
diffusion policy against a HuggingFace dataset repo id). None of the hardware code
(GELLO, SpaceMouse, Franka control, cameras) is in the image. No robot is attached
to a cluster node, and some of those dependencies (libfranka, USB and serial access)
will not build in a generic container.

The SAIL, B-Spline and ZAP jobs on Tillicum are a different path:
[`../tillicum/`](../tillicum/) and [`../../docs/TRAIN_AND_EVAL.md`](../../docs/TRAIN_AND_EVAL.md).

## What is here

| File | What it does |
|---|---|
| `../../Dockerfile` | CUDA 12.2 / Ubuntu 22.04 image: Python 3.12 venv, static ffmpeg, the pinned `requirements.txt`, `lerobot[training]` at tag v0.5.1, wandb, and the three scripts below under `/workspace/policy/cluster/` |
| `train.sh` | One GPU: `lerobot-train` with `--policy.type=act` |
| `train_multigpu.sh` | Several GPUs with `accelerate launch`: ACT |
| `train_diffusion_multigpu.sh` | Same, for the diffusion policy |
| `train_act_4gpu.slurm` | The `sbatch` file; runs `train_multigpu.sh` inside the image with `apptainer exec` |

The three `.sh` scripts take the same arguments: dataset repo id, policy repo id, batch size,
steps, resume (`true` or `false`). The `.slurm` file takes none: its values are set inside it
(see Before submitting).

## Build and push

Build from the repo root, because the Dockerfile copies `requirements.txt` and
`policy/cluster/*.sh` from there:

```bash
docker build --platform linux/amd64 -t <dockerhub-user>/lerobot-act-train:v0.5.1 .
docker push <dockerhub-user>/lerobot-act-train:v0.5.1
```

The image only decodes video, never encodes it, so it does not need `libsvtav1`. The
static ffmpeg build the Dockerfile installs includes `libdav1d` for AV1 decoding.
The Dockerfile comment explains this.

## Pull on Tillicum

Never on the login node: ask for a debug node first.

```bash
ssh <UWNetID>@tillicum.hyak.uw.edu
salloc --qos=debug --gres=gpu:1 --cpus-per-task=8 --mem=200G --time=00:30:00
cd /gpfs/projects/<your-group>/
apptainer pull lerobot-train.sif docker://<dockerhub-user>/lerobot-act-train:v0.5.1
exit   # release the debug allocation
```

## Before submitting

Edit these in `train_act_4gpu.slurm`:

- `HYAK_PROJECT`: the project folder under `/gpfs/projects/`. `train_multigpu.sh` fails
  if `HYAK_PROJECT` is not set; it writes under
  `/gpfs/projects/$HYAK_PROJECT/franka_data/policy/train/`.
- The `#SBATCH --output=` path. Slurm reads the `#SBATCH` lines before the script runs,
  so this line cannot use `$HYAK_PROJECT`: write the group name into it.
- `DATASET_REPO_ID`, `POLICY_REPO_ID`, `PER_GPU_BATCH_SIZE`, `STEPS`, `RESUME`.
- `#SBATCH --gres=gpu:1`. The file is named `4gpu` but asks for one GPU as written; change
  it to the number of GPUs you want.

Set `HF_TOKEN` and `WANDB_API_KEY` as environment variables in your Tillicum shell (a
dotfile in your project space, not a public dotfile and not the repo) before `sbatch`.
`hf login` and `wandb login` need a terminal and will not work in a batch job.
Apptainer passes host environment variables into the container unless `--cleanenv` is used.

## Batch size across GPUs

`accelerate` uses an effective batch size of `per_gpu_batch_size * num_gpus`. The third
argument is the per-GPU size. To keep the effective size you used on one GPU, divide it by
the GPU count. LeRobot does not rescale the learning rate for you; see the comments at the
top of `train_multigpu.sh`.

## Submit

```bash
sbatch train_act_4gpu.slurm
squeue -u $USER
```

The scripts are already in the image. Copy a changed script to the cluster only if you want
to iterate without rebuilding, and then point the `.slurm` file at that copy.
