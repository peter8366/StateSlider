# StateSlider

**StateSlider: Spatial State Maps for Synchronized Continuous Group Editing**

StateSlider applies a text-directed edit to three photographs of the same object. Spatial state maps control where and when each part changes as the slider moves. The v6 model jointly denoises the views using FLUX.2 [klein] Base 9B, rank-32 LoRA, and two state-conditioning networks.

This repository includes the paper's step-3000 checkpoint, parsed edit instructions, a held-out object list, and code for training, inference, and evaluation.

## Setup

Use Linux, Bash, Python 3.11, Git LFS, and a CUDA GPU with bf16 support. The reference environment used PyTorch 2.5.1 with CUDA 12.1. Run commands from the repository root.

```bash
git lfs install
git lfs pull
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Obtain access to [FLUX.2 [klein] Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B), then download the Diffusers-format model.

```bash
hf auth login
hf download black-forest-labs/FLUX.2-klein-base-9B --local-dir models/FLUX.2-klein-base-9B
```

Set `STATESLIDER_FLUX_MODEL` to use an existing local model directory with `transformer/`, `vae/`, `scheduler/`, `tokenizer/`, and `text_encoder/`. The trained adapter and state networks are in `runs/student_v6/ckpt_3000.pt`. See the [checkpoint attribution](runs/student_v6/NOTICE.txt) and [FLUX Non-Commercial License](runs/student_v6/FLUX-LICENSE.md).

## Inference

Arrange three 512 × 512 RGB images and their aligned grayscale object masks in a group directory. The parent directory needs a `meta.json` catalog. For example:

```text
data/example/
  meta.json
  object01/
    v0.png  v1.png  v2.png
    m0.png  m1.png  m2.png
```

```json
[
  {
    "id": "object01",
    "noun": "object",
    "edits": {"moss": "Cover the object with green moss."}
  }
]
```

The 3D process mode uses [VGGT](https://github.com/facebookresearch/vggt) to estimate a shared frame. Install VGGT in a separate environment following its upstream instructions. Use that environment's Python for the first command. `--points` generates the per-token world points and normals required by the process maps.

```bash
CUDA_VISIBLE_DEVICES=0 "$VGGT_PYTHON" eval/vggt_points.py data/example --points
CUDA_VISIBLE_DEVICES=0 python synth/eval_student_gso.py \
  --ckpt runs/student_v6/ckpt_3000.pt --gbench data/example --out runs/example \
  --groups object01 --edits moss --meta_prompts --onset_field process --stage_text --modes auto
```

Set `VGGT_PYTHON` to the path of the Python executable in the VGGT environment. To use a local VGGT checkout or model, pass `--vggt-repo` or `--model` to `eval/vggt_points.py`.

The output contains `<mode>_v{0,1,2}_u{0,1,2,3,4}.png` per edit and group, for slider values 0, .25, .5, .75, and 1. Auto mode selects composite-then-refine (`onset_cib`) for a nonuniform process with a sharp front and starts from noise (`onset`) for other processes. If needed, `--offload` moves text encoding and transformer weights to CPU while the transformer blocks run on CUDA.

The included `data/process_specs.json` contains the paper's parsed instructions. For a new instruction, make a JSON array of prompts and parse it with `synth/process_parser.py --prompts prompts.json --out specs.json`. Pass `--specs specs.json` to inference and use the exact prompt text in the group catalog.

## Paper experiments

The repository includes code and configuration. Source photos, masks, benchmark metadata and renders, prepared teacher/renderer cases, and external baseline weights are separate inputs.

| Inputs | Expected path or override |
|---|---|
| Held-out GSO groups, masks, metadata, and VGGT points | `data/gs2_test/` or `GSO_GROUPS` |
| GroupSlide-3D ground-truth RGB renders, masks, state maps, and position maps | `data/groupslide3d/bench/` or `GSO_RENDERS` for the main launcher |
| Real-photo groups, metadata, masks, and VGGT points | `data/bench/`. Use `prepare_data.py` with the CustomConcept101 and DreamBooth source datasets. |
| Prepared teacher and synthetic training cases | `TEACHER_DATA` and `RENDER_CASES`, each a comma-separated list of directories |
| External repositories and weights | `STATESLIDER_BASELINES` (default `third_party/`) and `STATESLIDER_MODELS` (default `models/`) |

The [Blender pipeline](synth/render/README.md) describes the ground-truth render layout. The held-out split is in `data/gso_bench/heldout32.txt`. `STATESLIDER_DATA` overrides the default root for external datasets such as training cases, source photos, and renders.

```bash
python -m pip install -r requirements-eval.txt

# Main GSO inference and metrics over the 32 held-out objects.
GPU=0 bash runs/v6_own192.sh

# Real-photo inference and metrics.
GPU=0 bash runs/real_eval_v6.sh
GPU=0 bash runs/endpoint_v6.sh

# Re-train v6 from prepared cases. Checkpoints go to runs/student_v6_repro.
GPU=0 NAME=v6_repro PSTAGE=0.5 bash runs/train_v6.sh
```

For the direction benchmark, `runs/dir_bench_v6.sh` compares directional variants with an existing default `onset` moss run. Set `BASELINE` to that run's directory. For external comparisons, see [the baseline runners](ext_group/README.md). Running those comparisons requires the corresponding upstream code, models, and baseline environments.

| Stage | Entry points |
|---|---|
| Model and sampling | `synth/student.py`, `gs/`, `synth/eval_student_gso.py` |
| Real-photo training cases | `synth/prepare_train.py`, `synth/gen_teacher.py`, `synth/filter_teacher.py`, `synth/regen_binary.py`, `synth/prep_matches.py` |
| Synthetic training cases | `synth/render/`, `synth/render_cases.py`, `synth/prep_render_matches.py` |
| Synchronization, stage, and endpoint metrics | `eval/sync_metrics.py`, `eval/multistage_metrics.py`, `eval/endpoint_gt.py`, `evaluate.py`, `paper/compute_common_metrics_v2.py` |

`MANIFEST.json` records SHA-256 hashes and byte sizes for the packaged files, including the materialized LFS checkpoint. The training config is a record of the paper run and includes its resume path. The launcher starts a fresh run by default.
