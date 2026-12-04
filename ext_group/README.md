# ext_group: group-editing SOTA baselines, full edit (u=1) only

Three runners apply published group-editing methods to the GroupSlider benchmark (`data/bench`, default `--split dev` =
5 groups x {aged, gold, blue, moss} = 20 cases). Each one writes only the full-edit endpoint.

```
<out>/<group>/<edit>/<M>_v{0,1,2}_u4.png   edited view (512x512 RGB)
<out>/<group>/<edit>/<M>_v{0,1,2}_u0.png   copy of the source view (bench v{i}.png)
<out>/<group>/<edit>/done_<M>.json         {seconds, settings, prompts, peak GPU memory, ...}  (written last)
<out>/<group>/<edit>/_aux_<M>/             extras (Edicho 2nd anchor, GroupEditing padded frame, MaF captions.json)
<out>/_cache_<M>/                          DIFT features / RoMa matches / VGGT+flow geometry (reused across edits)
<out>/<group>/<edit>/FAILED_<M>.txt        traceback if a case crashed (the run stops; nothing is marked done)
```

`M` is `edicho`, `maf` or `groupedit` (you can change it with `--method-name`). The default `--out` is `runs/ext_group`,
and relative paths resolve under the repository root. A case is skipped when `done_<M>.json` and all
six PNGs already exist, so re-running the same command resumes. All three runners share these options: `--groups`,
`--edits`, `--split`, `--limit N`, `--dry-run` (CPU only), and `--seed`.

Each runner expects `CUDA_VISIBLE_DEVICES` to identify one GPU by index or UUID and uses PCI bus ordering.

Target descriptions are the ones used in the rest of the project (`a photo of a bright blue {noun}`, etc.). Each method
gets them in the prompt format it expects, as listed below.

## Launch commands

```bash
# From the StateSlider repository root. Set each variable to its upstream environment's Python.
CUDA_VISIBLE_DEVICES=0 "$EDICHO_PYTHON" ext_group/run_edicho_bench.py --out runs/ext_group
CUDA_VISIBLE_DEVICES=0 "$MAF_PYTHON" ext_group/run_maf_bench.py --out runs/ext_group
CUDA_VISIBLE_DEVICES=0 "$GROUPEDITING_PYTHON" ext_group/run_groupediting_bench.py --out runs/ext_group
```

Check case resolution with `--dry-run` and run one case with `--limit 1`.
Set `STATESLIDER_BASELINES` to the parent of the `edicho`, `match-and-fuse`,
and `GroupEditing` checkouts. Use `STATESLIDER_MODELS` for FLUX/Match-and-Fuse
weights and `STATESLIDER_EDICHO_WEIGHTS` for the Edicho weight tree. The
GroupEditing runner expects its model tree under `GroupEditing/models`.

Where the numbers come from (none were measured with these scripts):
- Edicho: the 2026-10-19 run of the same official code on an A6000 shared with other jobs. A pair took 50.6 s. PyTorch
  allocated up to 9.8 GiB, and the process reached up to 14.9 GiB.
- MaF: the earlier wrapper took 208-212 s for a 3-view set (same sampler, 25 steps). Its memory was never logged. The
  estimate is the FLUX-dev bf16 DiT (23.8 GB) + 2 ControlNets (3 GB) + Depth-Anything-L + activations.
- GroupEditing: an earlier 4-frame 512² run at 50 steps took 431-587 s with `peak_allocated` 33.1 GB. Loading took about
  880 s.

## Edicho: `run_edicho_bench.py`

* **Official code, unchanged:** the upstream `infer.py` `process()` and `setup_pipeline()` from ant-research/edicho
  @0c0fe20. This is BrushNet seg-mask inpainting on RealisticVision V2, with DIFT (SD1.5) correspondence, Edicho
  attention control and correspondence-synced CFG, followed by a Gaussian-feathered paste-back. The upstream CLI defaults
  are used: 50 UniPC steps, **seed 42**, attention control on steps 4-40 from layer 8, sync-latent on steps 4-39 with
  scale 0.6, fp16, and `enable_model_cpu_offload`.
* **Prompt:** `DESC[edit] + ", high quality"` (the upstream default `prompt_add`), e.g.
  `a photo of a bright blue backpack, high quality`. The previous project's wrapper used seed 11 with no suffix. This
  runner follows the upstream CLI defaults instead.
* **Mask:** the benchmark object mask `m{i}.png`, undilated. Edicho edits only inside it.
* **3-view adaptation (pairwise star):** Edicho is hard-coded for 2 images. The runner runs pair (v0→v1) and pair (v0→v2)
  with the official function. The outputs are v0 = the anchor from pair (0,1), v1 = the target of pair (0,1), and
  v2 = the target of pair (0,2). The anchor from pair (0,2) is saved as `_aux_edicho/anchor_v0_from_pair02.png`. It is
  never averaged or selected. `done_edicho.json` records its MAE against the anchor that was used. **v1 and v2 are each
  tied only to v0, not to each other.**
* **Glue changes only:**
  - The global DIFT extractor that `infer.py` builds at import time would download SD1.5. That line is removed with AST
    and replaced by the same class pointed at the local SD1.5 copy, with its cache in `<out>/_cache_edicho`.
  - DIFT feature extraction runs under a forked RNG with seed 17, so cached and fresh runs use the same randomness.
  - A non-finite VAE decode raises an error instead of being saved as a black image.
* **Risks:**
  - The backbone is SD1.5, which is weaker than FLUX. Results are mask-bounded, so the background is preserved by
    construction, which favours BG metrics.
  - Mask-based inpainting can change the object's shape or identity inside the mask.
  - The v0 anchor never receives information from v1 or v2.

## Match-and-Fuse: `run_maf_bench.py`

* **Natively N-view.** The 3 views are processed together as one set with the complete pair graph. No 3-view adaptation
  is needed.
* **Mode:** official `--flowedit`, which edits the given images without inversion. The default non-FlowEdit mode
  regenerates the images from noise under depth/HED control, so it is not an editor.
* **Upstream objects, called unchanged:** `MatchAndFusePipeline`, `main._resolve_matches`, `main._build_prompts` and
  `compute_matches` (RoMa-indoor, occurrence matching, conf 0.05). Hyperparameters come from the defaults in `main.py`
  and `constants.py`:
  - seed 2, 25 steps, FlowEdit window 1-15, guidance 5.5 (target) and 1.5 (source)
  - MFF on double blocks for 5 steps
  - depth + HED v3 ControlNets at 0.5/0.5, annealed from 0.5 to 0
  - negative prompt `bad photo`, 512x512 (which is what upstream auto-selects for square inputs)
  - feature guidance: requested, but the FlowEdit code path turns it off, as upstream does.
* **Deviations:**
  1. **Captions.** The paper's benchmark used GPT-4o captions with per-image pose and background descriptions. This
     runner uses no VLM. `captions.json` has only the shared fields (`src = "A backpack."`,
     `edit = "A bright blue backpack."`), and upstream supports this case by falling back to one shared prompt. The
     prompt sent to the model is `Stacked image grid with nearby views of a bright blue backpack. Best quality,
     hyperrealistic, extremely detailed.`
  2. **Local weights instead of HF downloads.** FLUX.1-dev comes in through the upstream `FLUX_DEV`/`AE` env hooks. The
     T5-XXL and CLIP-L encoders and tokenizers are loaded from the local FLUX.1-dev folder instead of
     `xlabs-ai/xflux_text_encoders` and `openai/clip-vit-large-patch14`. These should be the same models, but I did not
     check that the bytes match. ControlNets, Depth-Anything, HED, RoMa and DINOv2 come from
     `models/maf_prerequisites`.
  3. **optimum.** `util.py` imports `optimum.quanto` (used only for fp8 checkpoints), which is not installed. The file is
     executed with that one import removed.
  4. **Offload.** `--offload` (upstream flag) is on by default. In addition, T5/CLIP are created on the CPU and the DiT
     is parked on the CPU after ControlNet setup, because upstream's offload still puts everything on the GPU at init.
     Use `--no-offload` if about 45 GB is free.
* **Risks:**
  - FlowEdit edits the whole image, so the background can change (the method has no mask).
  - Shared-only captions are weaker than the paper's VLM captions.
  - The memory figure is an estimate.
  - This is a different setup from the earlier `maf_local_official` wrapper (that one used reviewed correspondences,
    seed 11 and VLM-free per-view captions), so do not mix results from the two.

## GroupEditing: `run_groupediting_bench.py`

* **Pipeline:** the 5-stage official pipeline (mayuelala/GroupEditing @f38f8d1), re-expressed for PNGs:
  1. Masks: the benchmark `m{i}.png`, instead of GroundingDINO+SAM.
  2. Inputs: the mask is dilated by 5 px (11x11 ellipse) and the masked area is filled with gray 127, as in
     `process-mask2input.py`.
  3. VGGT-1B aggregator tokens on the object over a white background (`infer-out-from-video-4frame.py`, pad mode, bf16).
  4. Contour/TPS flow between consecutive masks (`2delta-batch-gpu-multi-frame.py`).
  5. Wan2.1-VACE-14B + `epoch-9` LoRA (`infer-test.py`), with:
     - prompt `same {object} in four scenes.`, e.g. `same bright blue backpack in four scenes.`
     - the upstream negative prompt, taken verbatim from `infer-test.py` by AST
     - seed 0, 4 frames, tiled
     - pipeline defaults: 50 steps, cfg 5.0, shift 5.0.
* **3-view adaptation:** the released model and scripts are fixed at 4-frame pseudo-videos. The frames are
  `[v0, v1, v2, v0]`, so view 0 is repeated as frame 3. The output for frame 3 goes to `_aux_groupedit/` and is not used.
* **Resolution:** 512² by default, the benchmark's native size; upstream also uses the input size. The bundled official
  sample is 1024². `--size 1024` runs at 1024 and resizes the outputs to 512. That is untested, roughly 4x slower and
  uses more memory.
* **Glue/env:**
  - Weights are loaded with `offload_device='cpu'` and `enable_vram_management(vram_limit)`. The default limit is
    min(40, free VRAM at start − 8) GB, and `--vram-limit-gb` overrides it. Upstream uses a limit equal to total VRAM,
    which does not fit on a shared card.
  - The umt5 tokenizer is loaded from local files.
  - Stages 2-4 run once per group, are cached in `_cache_groupedit/geometry_s<size>/`, and can be run alone with
    `--geometry-only` (VGGT needs about 5 GB).
* **Known issues (`black_output_repair_status_2026_10_10.md`, `gpu3_recovery_2026_10_10.md`):**
  - Black/NaN outputs earlier were caused by GPU0's faulty VRAM. The GPU guard refuses GPU0.
  - The checkout has **uncommitted local edits**, which are used as they are:
    - a fix in `wan_video_vae.py`: tiled encode used to multiply the tile size again for every frame
    - a NaN guard in `diffsynth/utils/__init__.py`
  - Earlier outputs changed logos, textures and decorations inside the mask, and once lost a lid knob. The method
    regenerates the whole masked object from gray, so identity is not preserved.
  - There is no paste-back, so pixels outside the dilated mask are re-synthesised as well.

## What was tested (CPU only, no GPU used)

* `--dry-run` works for all three runners: all 20 dev cases resolve, the inputs are 512x512, all weight files exist, and
  the prompts are printed.
  - Edicho: the official modules import, and `infer.py` executes with the DIFT line removed (`process` signature checked).
  - MaF: the upstream modules import with the patched `util.py`, and `_build_prompts` produces the prompts shown above.
  - GroupEditing: `auto_fix_vace_keys` and the negative prompt are extracted from `infer-test.py`.
* Output layout, resume detection (`is_done`) and `done_<M>.json` writing were tested with dummy images in a scratch
  directory.
* The GPU guard refuses `0`, `2`, their UUIDs, multiple GPUs, unset `CUDA_VISIBLE_DEVICES`, and a non-PCI device order.
* GroupEditing stages 2-4 were run end to end **on the CPU** for `db_backpack` in a scratch directory. The VGGT tokens
  came out as `[1,4,1374,2048]` and the flow as `[3,2,512,512]`, the same layout as the official sample (which is 1024²).
  The GPU run uses bf16 autocast instead.
* MaF CPU check:
  - The keys in `flux1-dev.safetensors`, both ControlNet v3 files and `ae.safetensors` match the upstream model
    definitions exactly (0 missing, 0 unexpected). This matters because upstream loads them with `strict=False`, which
    would hide a mismatch.
  - The local CLIP-L encoder gives a `[1,768]` output and the local T5-XXL encoder a finite `[1,512,4096]` output.
  - RoMa matching on the CPU was too slow to finish (fp16 autocast), so RoMa matching and match loading are
    **unverified**. RoMa runs on the GPU in the real run.

**Not tested:** any GPU inference. That means no images, real peak memory, timings, the `enable_model_cpu_offload` path
(Edicho), the FLUX/ControlNet forward (MaF), Wan loading, LoRA merge or VRAM management (GroupEditing). Run `--limit 1`
first.

## Note on evaluate.py

`evaluate.py` currently reads all five `u0..u4` and only looks at case directories that contain a `done.json`. These
endpoint-only baselines write `u0`, `u4` and `done_<M>.json`. Scoring them needs an endpoint-only evaluation path, for
example metrics at u=1 such as CLIP-T, CLIP-dir, MatchSim(1), BG-LPIPS(1), MUSIQ(1) and CPS at the endpoint.
