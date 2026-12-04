# GroupSlide-3D render pipeline (Blender 4.2.1 LTS, Cycles **CPU only**)

One *group* = one Google-Scanned-Objects (GSO) model seen from 3 viewpoints under one HDRI. For every edit
(gold, blue, aged/rust, moss) and strength s ∈ {0, .25, .5, .75, 1} the same 3 views are rendered, together with a
per-pixel **edit-state map** (local edit progress in [0,1]) and an **object mask**.
A fifth family, **paint** (glossy white paint splatter that grows with s), is a **held-out TEST family**: it is never
in the default `--edits` (so never in training renders) and is added to already rendered benchmark groups without
touching their outputs (see *Edits ▸ paint* and *Paint on bench*).
Three **multi-stage families** have a CONTINUOUS per-point state t(x) ∈ [0, 1] = position along a physical appearance
trajectory whose mid-stage look is not a mix of the s = 0 and s = 1 looks: **burn** and **frost** (training families,
rendered for the 200 train groups) and **patina** (held-out TEST family, 40 bench groups only). They are added to the
rendered groups like paint (`meta_ms.json`; see *Edits ▸ multi-stage* and *Multi-stage families*).

## Files
| file | what |
|---|---|
| `render_group.py` | Blender script: one group (import, normalise, geometry features, field equalisation, materials, cameras, HDRI, compositor outputs, render loop, `meta.json`); `--edits paint --meta_name meta_paint.json --keep_views 1` adds the held-out paint family to a rendered group, `--edits burn,frost[,patina] --meta_name meta_ms.json --keep_views 1` the multi-stage families |
| `run_pilot.py` + `pilot_config.json` | driver: groups run sequentially, one Blender at a time (`--jobs 2`: two groups at a time, one Blender each), resumable; then contact sheets + checks. `--edits/--first/--meta_name/--keep_views/--nice` add an edit to already rendered groups (resume key = `meta_<tag>.json`, logs `<obj>_<tag>.log`) |
| `bench_ms_config.json` | the first 40 groups of `data/gso_bench/meta.json` order (entries copied from `bench_config.json`) = the bench groups that get burn / frost / patina |
| `contact_sheet.py` | per (object, edit) JPEG: rows = view k RGB / view k state, columns = strengths (`--meta meta_paint.json` for added edits) |
| `check_pilot.py` | mask stability, s=0 identity, gold/blue state = s, monotonicity, cross-view consistency (object-space matching), timing, CPU/GPU monitor summary → `checks.json`; added-edit mode (`--edits gold,paint --metas meta.json,meta_paint.json --config … --first N --out checks_paint.json`) also checks scene/pos identity with the existing renders and prints a cross-group summary |
| `cpumon.py` | read-only CPU% / thread / nvidia-smi monitor attached to each Blender PID |
| `fetch_hdri.py` | downloads 12 CC0 Poly Haven HDRIs (1k .hdr, 6 indoor + 6 outdoor) + `hdri_meta.json` |
| `test_field_consistency.py` | unit test: Cycles-baked field U(p) == Geometry-Nodes/numpy U(p) used for equalisation (`--edits paint` adds the paint field, `--edits burn,frost,patina` the multi-stage fields) |
| `check_nonlinear.py` | non-linearity of the trajectory: ΔE (Lab) between the s = .5 render and the per-pixel linear mix (1−t)·rgb(0) + t·rgb(1) at pixels with true state t ∈ [.4, .6] (+ CIEDE2000, linear-light mix, best-blend residual) for any edit → `nonlinear*.json`; `--sheet <edit>` writes the per-family overview contact sheet (RGB + state rows, blend counterfactual, ΔE map) |

From the repository root, run `python synth/get_gso.py` to obtain GSO assets and `python synth/render/fetch_hdri.py` to fetch the HDRIs. The examples below run Blender 4.2.1 with Cycles on CPU. Set `BLENDER` if the Blender executable is outside your PATH.
```bash
python -I synth/render/run_pilot.py                      # venv python with PIL/cv2/scipy/matplotlib
# single group by hand:
CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= nice -n 10 blender -b --factory-startup -t 16 \
  --python synth/render/render_group.py -- --obj "$GSO_OBJECT" --hdri "$HDRI" --out data/example_render --seed 1
# held-out paint family for the first 30 bench groups (adds <obj>/paint/ + <obj>/meta_paint.json only; Blender at nice 10):
nice -n 10 python -I synth/render/run_pilot.py --config synth/render/bench_config.json --first 30 --out data/groupslide3d/bench \
  --edits paint --meta_name meta_paint.json --keep_views 1 --nice 10
# multi-stage families (adds <obj>/{burn,frost[,patina]}/ + <obj>/meta_ms.json; two Blender processes at a time):
nice -n 10 python -I synth/render/run_pilot.py --config synth/render/bench_ms_config.json --out data/groupslide3d/bench \
  --edits burn,frost,patina --meta_name meta_ms.json --keep_views 1 --nice 10 --jobs 2
nice -n 10 python -I synth/render/run_pilot.py --config synth/render/train_config.json --out data/groupslide3d/train \
  --edits burn,frost --meta_name meta_ms.json --keep_views 1 --nice 10 --jobs 2
python -I synth/render/check_nonlinear.py data/groupslide3d/bench --config synth/render/bench_ms_config.json \
  --edits gold,blue,aged,moss,paint,burn,frost,patina --out data/groupslide3d/bench/nonlinear_ms.json
```
GPU safety: GPUs are hidden (`CUDA_VISIBLE_DEVICES=''`, `HIP_VISIBLE_DEVICES=''`), `--factory-startup` ignores user
prefs, `cycles.device='CPU'`, compute device type `NONE`, `cycles.denoising_use_gpu=False` (Blender ≥4.1 OIDN could
otherwise pick a GPU even for CPU renders), `render.compositor_device='CPU'`. Threads: `-t 16` +
`render.threads_mode='FIXED', threads=16` (measured: exactly 16 busy threads, ≤1600 % CPU; the other ~37 OS threads
are idle pools).

## Outputs (`<out>/<obj>/`)
* `<edit>/v<k>_s<SSS>_rgb.png` – 8-bit sRGB after AgX (look *Punchy*), SSS = round(100 s)
* `<edit>/v<k>_s<SSS>_state.png` – **16-bit** grey, edit state in [0,1] (value/65535). Written by a shader AOV at the
  camera-ray hit, then un-premultiplied by the coverage AOV (state/max(mask,1e-4)) in the compositor; 0 off-object.
* `<edit>/v<k>_s<SSS>_mask.png` – 16-bit grey, anti-aliased object coverage (AOV = 1 on the object material).
* `views/v<k>_pos.png` – 16-bit RGB, object-space position of the visible surface point, stored as (p+1)/2
  (un-premultiplied) → dense cross-view correspondences. PIL cannot read 16-bit RGB: use
  `cv2.imread(p, cv2.IMREAD_UNCHANGED)[..., ::-1] / 65535 * 2 - 1`.
* `meta.json` – object normalisation, geometry stats, HDRI + rotation + irradiance stats + exposure, DOF, per-view
  camera (azimuth, elevation, distance, lens, shift, location, camera→world rotation, projected bbox), field
  offsets / means / stds / CDF knots, predicted surface coverage per s, per-render wall time.
* `meta_ms.json` (with `burn/`, `frost/` [, `patina/`]) – same as `meta_paint.json` for the multi-stage families; extra keys
  `ms_field_noise`, `ms_rng_tags` and (burn) `geometry_burn`.
* `meta_paint.json` (with `paint/`) – written *instead of* `meta.json` when an edit is added to a rendered group
  (`--meta_name`): same content for the added edit (scene parameters are re-derived from the same seed and are
  checked identical to `meta.json`), paint field offsets / means / stds / knots, and `pos_check_maxabs` = max |Δ| of the
  re-rendered pos maps vs the existing `views/` (`--keep_views 1` never overwrites them).

## Scene parameters
* **Object**: OBJ imported Z-up (GSO is Z-up, metres); mesh scaled so the largest bbox side = 1, centred in x/y,
  resting on z = 0; smooth shading with the scan's normals; scanned albedo texture (sRGB) → Principled BSDF,
  base roughness per object (pilot: shoe .5, toy .3, mug .12, figure .35, box .45; default random .35–.6),
  specular .5.
* **Views** (per group, seeded): azimuth θ0 ~ U(0,360), consecutive gaps ~ U(60°,140°); elevation ~ U(5°,35°);
  lens ~ U(35,55) mm (36 mm sensor, square); camera looks at the bbox centre; distance solved so that the projected
  object bbox's longer side = *fill* ~ U(0.42,0.66) of the frame (an **extent**, not area: area coverage is ~10–25 %);
  lens shift re-centres the bbox, ±3.5 % jitter.
* **Depth of field**: physically equivalent to photographing a real object of size U(0.15,0.45) m at f/U(2.8,5.6)
  (scene f-stop = f × size since 1 scene unit = size metres); focus at the object centre. Gives the soft background of
  a real product photo and hides the 1k-HDRI resolution.
* **Lighting / background**: HDRI (Poly Haven 1k, CC0) as world, random z-rotation, world MIS; same HDRI/rotation
  for all views and strengths of a group. Exposure = "spot metering" on the object:
  EV = log2(π / E), E = ½(E_up + E_side) (irradiance of an up-facing and an azimuth-averaged vertical surface, from the
  HDRI), ± U(0.3) EV jitter → an albedo-0.18 surface renders as scene-linear 0.18.
* **Ground**: 60×60 shadow-catcher plane at z = −5e-4 (Cycles composites the contact shadow onto the HDRI without
  transparent film).
* **Cycles**: CPU, 512², 64 spp fixed (no adaptive), fixed seed per group (identical noise pattern across
  strengths → differences are the edit), OIDN (CPU, albedo+normal, prefilter accurate), bounces 8/4/4/4, caustics off,
  indirect clamp 10, filter-glossy 0.5, persistent data. View transform AgX, look *AgX - Punchy*, sRGB display.

## Edits (all functions of s in OBJECT space)
Shading inputs that depend on position use `Texture Coordinate ▸ Object` (identity object transform) or per-vertex
attributes computed once from the mesh, so a surface point has the same edit state in every view.

* **gold** – albedo: perceptual mix ((1−s)·base^{1/2.2} + s·gold^{1/2.2})^{2.2} with F0 gold = (0.95, 0.58, 0.15)
  (linear; measured gold (1, .77, .34) looks pale ivory on a lone object under AgX because the interreflections that
  saturate real gold are missing); metallic and roughness follow e(s) = 1−(1−s)² (metallic 0→1, roughness
  r0→0.2, F82 edge tint white→(1,.85,.55)): with a linear schedule a small diffuse residue kills the metal look and
  everything happens in s>0.9. **state = s** on the object.
* **blue** – target albedo keeps the texture's relative luminance r = L/L̄ (L̄ = area-mean luminance of the object,
  from surface samples): HSV(h=0.642, S=0.98·min(1,(0.85 r^0.8)^−0.7), V=min(1, 0.85 r^0.8)) – i.e. bright blue,
  dark texture detail → navy, light detail → light blue (saturation falls off instead of clipping). Albedo =
  perceptual mix base→target with s. **state = s**.
* **aged / rust** – susceptibility F = z(N₁) + 0.6 z(N₂) + 2·max(edge, 0.7·cavity), N₁/N₂ = FBM noise at scales 2.2 /
  12 (object units), z = standardised over the surface, edge/cavity from mesh convexity (below).
  **Area equalisation**: F is evaluated at ~200k area-uniform surface samples with the *same* noise nodes in Geometry
  Nodes; a 24-knot piecewise-linear CDF maps F → U ∈ [0,1] (uniform over surface area), rebuilt in the shader as a sum
  of clamped Map-Range ramps. Smooth state: st(p,s) = smoothstep(t−w, t+w, U(p)), t(s) = 1 + w − s(c + 2w), w = 0.10,
  c = 1 (⇒ st(p,0) = 0, st(p,1) = 1 everywhere, area coverage ≈ s: no dead zone, no early saturation).
  **Frontier dithering**: the visible mask a = smoothstep(d−δ, d+δ, st) with a fine object-space noise
  d ∈ [δ, 1−δ] (scale 45, δ = .12) turns the partially-advanced band into spots that merge as s grows (a semi-transparent
  overlay looks fake). **state = a**, the exact blend mask at that surface point — monotone in s at every point
  (composition of non-decreasing maps), 0 at s=0, 1 at s=1. Inside: rust albedo (dark/mid/orange FBM mixes),
  gravity streaks of grime (noise of (x, y, 0.22 z)) and cavity grime, layer opacity 0.6–1.0, roughness → 0.9, bump
  (FBM 120 + Voronoi pits, 3.5e-3 units). Plus global (not in the state map) desaturation 0.35 s and darkening 0.12 s.
* **moss** – F = 2·up + 0.9 z(M₁) + 0.5 z(M₂) + 0.8·cavity; up = smoothstep(−0.3, 0.9, n_z) of the smooth vertex
  normal (vertical walls 0.16, tops 1) → grows from tops/crevices outward. Gate g = smoothstep(−0.65, −0.35, n_z)
  (strongly downward-facing surfaces never get moss); CDF equalised over the gated area (weights g), same
  threshold law (w = .10, c = 1), st = st_eq·g, frontier dithering (scale 40, δ = .14) ⇒ **state = a**.
  Inside: dark/light/yellow-tip green mixes (large + fine FBM), darker in crevices, roughness 1, sheen 0.5 (green tint),
  bump (FBM 300 fuzz + 45 clumps, 6e-3 units).
* **paint** (held-out TEST family; `EDIT_PARAMS['paint']`) – glossy white paint splatter whose spots appear, grow and
  merge. Splat field F = max(−z(V₁), 0.7·(−z(V₂)) − 0.9) + 0.2·z(N₁) + 0.25·z(N₂):
  V₁ = 3D Euclidean Voronoi F1 distance at scale 7 (randomness 1) = distance to the nearest *splat centre* — a point in
  3D, so a splat appears on the surface when the sphere growing around a centre first touches it (centres at different
  depths ⇒ splats appear at different s), then grows as a disc and merges with its neighbours; V₂ = F1 distance at
  scale 22 = small droplets (appear later, stay smaller); N₁ = FBM (scale 1.5, detail 2) = where paint lands first;
  N₂ = FBM (scale 45, detail 3) = ragged edges and satellite droplets; z = standardised over the surface.
  No geometry term and no gate (splatter ignores convexity/orientation; every surface point is painted at s = 1).
  Same **area equalisation** (24-knot CDF over the ~200k GN samples, weights 1) and threshold law as aged, but a
  **crisp edge**: st = smoothstep(t−w, t+w, U), t(s) = 1 + w − s(c + 2w), **w = 0.02**, c = 1 (≈ 1–2 px edge at
  s = .5), **no frontier dithering** ⇒ **state = st** = paint coverage (0 outside, 1 inside, 0 at s = 0, 1 everywhere at
  s = 1, monotone in s at every point; area coverage ≈ s). Inside: albedo = mix(base, white, state) with white =
  (0.85, 0.85, 0.84)…(0.90, 0.90, 0.89) by a low-frequency FBM (scale 3), roughness 0.22–0.28 (same FBM), specular .5;
  **bump** (distance 2e-3 units) of a thickness profile h(e), e = U − t(s): 0 outside, rises across e ∈ [−w, w + .03]
  to a raised **rim** (+50 %) that settles to the plateau by e = w + .09, plus faint orange peel inside (FBM 120, 10 %);
  h ≡ 0 at s = 0. The paint components get their noise offsets from a **separate rng stream**
  (`default_rng([seed, 7])`), so the group's camera / HDRI / exposure / DOF draws are unchanged and paint can be added
  to an already rendered group (s = 0 paint == s = 0 gold up to noise). Cost ≈ an aged/moss render (7.4 s vs
  7.2–7.4 s measured side by side; two Voronoi + four FBM, evaluated 3× by the bump node).

* **multi-stage: burn, frost (training) and patina (held-out TEST family)** (`EDIT_PARAMS['burn'|'frost'|'patina']`,
  never in the default `--edits`) – the state is a CONTINUOUS position along a physical appearance trajectory, not a
  coverage mask (moss / aged / paint) and not a blend weight (gold / blue).
  **State law**: t(x, s) = clip((s(1+w) − τ(x)) / w, 0, 1) with a wide front **w = 0.5** and τ = 1 − U(x) = area-equalised
  susceptibility rank (same GN-sample + 24-knot CDF machinery as aged / moss: τ uniform over the surface area, 0 = most
  susceptible) ⇒ t = 0 everywhere at s = 0, t = 1 everywhere at s = 1, non-decreasing in s at every point. At s = .5 the
  half of the surface with τ ∈ [.25, .75] is mid-stage (t uniform in (0, 1)); area-mean state 0.14 / 0.50 / 0.86 / 1 at
  s = .25 / .5 / .75 / 1 (at s = .25 the most susceptible points are at t = .75, at s = .75 every point is at t ≥ .25).
  **state AOV = t** (no smoothstep, no dithering), object space ⇒ identical at corresponding points in every view.
  **Susceptibility** F = z(N₁) + n₂·z(N₂) + geometry (N = FBM, z = standardised over the surface, no gate):
  burn N₁/N₂ scale 2 / 9, n₂ = .5, + 1.6·edge + 1.4·low + 0.8·down, with two burn-only per-vertex attributes `gs_low` =
  1 − z/z_max (the bottom of the resting object = 1) and `gs_down` = smoothstep(.2, .8, −n_z) (downward-facing);
  frost scale 3 / 14, n₂ = .6, + 1.6·edge + 1.4·up (`gs_up` as for moss); patina scale 2.5 / 16, n₂ = .6, + 2.2·cavity.
  **Appearance** = multi-stop ramps over t of every input of the object's one Principled BSDF (albedo, roughness,
  specular level, metallic, bump amplitude; frost also sheen and clear-coat glints): `ramp_c` takes colour stops that are
  *functions of the base albedo* and interpolates each segment in gamma-2.2 space, `ramp_f` scalar stops (linear). The
  t = 0 stop of every ramp is the original material, so s = 0 renders equal the base material. Stops (t):
  * **burn** .35 / .5 / .75 / 1 – scorch = desat(base, .35) ⊙ (.66, .40, .18) (warm brown multiply, texture visible) →
    browned = (.07, .035, .014) + .10·scorch (dark brown) → charring = (.022, .013, .008) + .02·scorch (blackish brown) →
    char = (.03, .028, .026) × FBM(14) ∈ [.7, 1.3] × .25 in the cracks: matte black char blocks separated by a crack
    network (Voronoi distance-to-edge, scale 22, domain-warped, crack width .06). Roughness r₀ → .6 → .75 → .85 → .9,
    specular .5 → .45 → .4 → .35 → .3, bump (distance 4e-3) amplitude 0 / 0 / .3 / 1 of (.35·FBM(90) − crack).
  * **frost** .3 / .65 / 1 – haze = mix(desat(base, .5), (.60, .72, .88), .3) (thin translucent bluish-white veil,
    original visible) → crystalline = mix(base, (.92, .93, .94), .9) (opaque, the brightest and most neutral stage, max
    sparkle) → dense frost = (.58, .72, .93) × FBM(60) ∈ [.88, 1.04] (white-blue). Roughness r₀ → .5 → .75 → .85,
    specular .5 → .45 → .35 → .3, white sheen 0 → .05 → .25 → .4, bump (1.5e-3) amplitude .15 / .6 / 1 of crystal grains
    (Voronoi F1 mounds, scale 110, + FBM 320). Sparkle: 6 % of object-space cells (Voronoi, scale 90) are mirror facets =
    clear-coat lobe (IOR 3, roughness .08) whose normal is tilted by a per-cell random vector (±.5); weight .2 / 1 / .7.
  * **patina** .35 / .68 / 1 – bronze tarnish = mix(.6·desat(base, .5), (.40, .25, .12), .65) with metallic .65, roughness
    .33 (darker, more metallic) → dark tarnish = (.07, .042, .027) × FBM(9) ∈ [.7, 1.3], metallic .55, roughness .45 →
    blue-green verdigris crust that forms in object-space patches over the tarnish during t ∈ [.68, 1] (crust cover
    c = smoothstep(d − .15, d + .15, (t − .68)/.32), d ∈ [.15, .85] from an FBM of scale 12 ⇒ c = 0 for t ≤ .68, 1 at
    t = 1, non-decreasing in t): teal mix((.08, .30, .24), (.27, .53, .44)) by a large-scale FBM (6; mix range .2–.8)
    × fine FBM (40; .75–1.2) × (1 − .45·cavity); metallic → 0, roughness → .9, specular → .35, bump (2.5e-3) =
    c·(.5 + .5·FBM(55)) (+ .1·FBM at the dark-tarnish stop).
  **rng**: each family's noise offsets come from its own stream `default_rng([seed, 11 | 12 | 13])` (burn / frost / patina),
  so the group's camera / HDRI / exposure / DOF draws and the other families are untouched, and a family's field does
  not depend on which other edits are rendered in the same process (burn on train == burn on bench for the same seed).
  Pattern noises inside the ramps (crackle, grains, sparkle cells, verdigris mottling) use fixed object-space offsets,
  like the texture noises of aged / moss.

**Geometry features (instead of Cycles *pointiness* / AO)**: pointiness does work on CPU in Cycles, but it is only
available inside Cycles, so the equalisation (Geometry Nodes + numpy) could not see it, and its scale is fixed to the
1-ring of the (scan) triangulation. The AO node is ray-traced per shading sample (noisy, sample-dependent state). Instead a deterministic per-vertex convexity is
computed in numpy (mean of −n_i·(v_j−v_i)/|v_j−v_i| over 1-ring edges, Laplacian-smoothed to ~1.5 % of object size,
normalised by its 97th percentile): edge = smoothstep(.2,.8,k), cavity = smoothstep(.2,.8,−k), stored as mesh
attributes (`gs_edge`, `gs_cav`, `gs_up`, `gs_gate`) read by both the shader and Geometry Nodes.

## Known limitations
* HDRIs are 1k (as requested): backgrounds are low-resolution; DOF blur hides most of it. 2k would be sharper (~6 MB each).
* Object/background scale: the HDRI is at infinity; the shadow catcher only adds a contact shadow (no reflections of
  the object in the floor, no floor texture under the object at the right scale).
* Procedural rust/moss are recognisable as procedural on close inspection (noise-shaped patches; moss has no real
  fibre geometry). Gold on flat faces under diffuse indoor light reads as orange-gold paint (blurry reflections).
* "Aged" on non-metal objects (shoe, cardboard) is rust+grime, i.e. semantically "weathered" rather than physically
  plausible rust.
* The global aged desaturation is not part of the state map (state = local mask; s is known per render).
* `fill` is the bbox extent, not area.
* paint: on white / very light objects (bench: `Poppin_File_Sorter_White`, `Room_Essentials_Dish_Drainer_Collapsible_White`,
  the light ink-cartridge box) the paint is visible only through its gloss and edge rim (the state map is still exact).
  At s = 1 the whole object is uniformly white (texture gone, by design: "fully painted"). Splats are round-ish blobs
  of a 3D Voronoi field with noise-ragged edges — no directional splash streaks or gravity drips, no fluid simulation.

* Multi-stage families: **burn** ends in near-black char, so on dark or brown objects its mid-stage (dark brown) is close
  to a plain darkening and the non-linearity is smaller (see the per-object numbers); no melting / deformation, embers,
  soot deposits or ash; the crack network is one Voronoi pattern (alligator char) on every material. **frost** differs
  from a blend mostly by timing (the layer turns opaque early) plus the brighter neutral-white crystalline stage, the
  crystal bump and sparkle, so its best-blend residual is small; sparkle needs bright localised light and is subtle under
  the 1k HDRIs / DOF / denoiser; frost is weak on white objects (only the blue tint at t → 1); no real crystal geometry.
  **patina**'s bronze / brown tarnish stage resembles rust (aged) in colour (it is darker and metallic); the verdigris
  crust is a noise-shaped coating (no runs or drips). With w = .5 the surface-mean state is S-shaped in s (0.14 / 0.5 /
  0.86 at s = .25 / .5 / .75), and the visible mean state depends on the view (burn starts at the bottom / downward
  faces, frost on tops and edges). The pattern noises (crackle, grains, sparkle cells, verdigris mottling) have fixed
  object-space offsets, as the aged / moss textures.

## Pilot (2026-10-30) — `data/groupslide3d/pilot/`
5 groups × 4 edits × 5 strengths × 3 views = **300 renders** (`pilot_config.json`):
shoe `Mens_ASV_Billfish_Boat_Shoe_in_Tan_Leather_wmUJ5PbwANc` (autumn_park), toy `Vtech_Roll_Learn_Turtle`
(canary_wharf), mug `ACE_Coffee_Mug_Kristen_16_oz_cup` (hotel_room), figure `Breyer_Horse_Of_The_Year_2015` (cannon),
box `Crayola_Crayons_24_count` (comfy_cafe). Contact sheets: `pilot/contact/<obj>__<edit>.jpg`; checks: `pilot/checks.json`;
logs + CPU monitors: `pilot/logs/`.

* **Time** (64 spp, 512², 16 threads, shared 64-core box with ~16 cores busy from other users): per render mean 5.73 s
  (median 5.68, p10 4.35, p90 7.08, min 3.95, max 9.57); setup ≈ 1 s/group; 326–390 s per group; **28.8 min total**.
  ⇒ a 1,000-object × 4-edit × 5-strength × 3-view set would take ≈ 4 days on 16 threads.
* **Resources**: CPU max 1603 % (exactly 16 busy threads), 0 hits in 174 `nvidia-smi` checks, 104 MB outputs + 19 MB HDRIs.
* **Checks** (`check_pilot.py`): masks bit-identical across the 20 renders of a view; state = 0 everywhere at s = 0 and the
  four s = 0 RGB images identical (≤ 2/255); gold/blue state = s to 7.6e-6 (16-bit quantisation); aged/moss state never
  decreases with s (0 of 4.5 M object-pixel steps, aged + moss). Cross-view (pixels matched in object space via `pos`, τ = 0.004):
  MAE ≤ 0.001 on patch-interior pixels (exact), 0.02–0.13 on growth-frontier pixels (a sharp edge is pixel-integrated
  over different footprints / obliquity / DOF in each view), vs typically 0.2–0.5 for shuffled correspondences (lower
  only where almost all matched pixels are already fully edited, e.g. s = .75).
  Coverage: mean visible state (15 views) aged 0.21 / 0.51 / 0.80 and moss 0.21 / 0.53 / 0.81 / 0.98 at s = .25 / .5 / .75 / 1.
* **Field unit test** (`test_field_consistency.py`): Cycles-baked U(p) vs GN+numpy U(p) at all vertices: mean |Δ| ≈ 1e-3,
  p99 ≈ 5e-3, max 0.18 at a few steep-gradient vertices (the bake evaluates within 2.5e-5 units of the vertex, so the
  residual is most likely float32 evaluation differences at the large noise offsets, amplified by the z-scoring; two
  independent noise implementations would differ by ~0.1–0.3 everywhere) ⇒ the equalisation is valid; the state
  maps themselves are always what Cycles computes, so this never affects GT correctness.

## Paint on bench (2026-10-31) — held-out test family, `data/groupslide3d/bench/`
First 30 groups of `bench_config.json` × paint × 5 strengths × 3 views = **450 renders**, added next to the existing
gold/blue/aged/moss renders with the same camera / HDRI / rotation / exposure / DOF / roughness / seed (command in *Run*).
Outputs: `<obj>/paint/`, `<obj>/meta_paint.json`; contact sheets `contact/<obj>__paint.jpg` and the overview
`contact/paint_overview_3obj.jpg` (TERREX_FAST_R, Schleich_Allosaurus, Asus_Sabertooth_Z97 box: v0 at every s, v1/v2 at
s = .5, moss / aged references); checks `checks_paint.json` (+ `logs/checks_paint_stdout.txt`); per-object visibility
`paint_visibility.json`; logs `logs/<obj>_paint.log`, `logs/<obj>_paint_cpumon.json`, `logs/driver_paint_*.json`.
Nothing that existed before was modified (no file outside the paint outputs has a newer mtime).

* **Time** (64 spp, 512², 16 threads, nice 10; the train render ran concurrently on the same box): per render mean
  7.41 s (median 7.28, p10 5.77, p90 8.99, min 4.49, max 12.24); setup 2.5 s/group; 92–156 s per group (mean 114);
  **57.4 min total** for 30 groups. Renders of the concurrent train job in the same time window: gold 6.02 s,
  blue 5.77 s, aged 7.43 s, moss 7.19 s ⇒ paint costs the same as aged/moss.
* **Resources**: CPU max 1603 % (16 busy threads), 0 hits in 354 `nvidia-smi` checks; 153 MB of new files.
* **Checks** (`check_pilot.py`, added-edit mode, against the existing gold renders): in 30/30 groups the scene parameters
  of `meta_paint.json` equal `meta.json` and the re-rendered pos maps equal `views/` (max |Δ| = 0); paint masks are
  bit-identical to the gold masks; state = 0 everywhere at s = 0; s = 0 paint RGB vs the existing s = 0 gold RGB:
  max 1/255 in 89 of 90 views, 3/255 at one pixel of one view, 0.028 % of pixels differ at all; state never decreases
  with s (0 of 10.8 M object-pixel steps). Coverage (mean visible state over 90 views): 0.247 / 0.508 / 0.765 / 1.000 at
  s = .25 / .5 / .75 / 1. Cross-view (object-space matching via `pos`, τ = 0.004, 86 view pairs): MAE 0.0000 on stable
  pixels (exact), 0.06–0.08 on frontier pixels; overall 0.045 / 0.068 / 0.060 vs 0.35 / 0.47 / 0.34 for shuffled
  correspondences at s = .25 / .5 / .75. Because of the many small droplets and ragged edges, only 15–29 % of matched
  pixels are "stable" (flat over 5×5 in both views).
* **Visibility** (`paint_visibility.json`: mean |ΔRGB| on interior object pixels, 8-bit, mean of 3 views): median 28 at
  s = .5 and 57 at s = 1 (moss .5: 36, aged .5: 30). Strongly anti-correlated with object brightness (r = −0.96);
  white-on-white objects barely change: `Progressive_Rubber_Spatulas_3_count` 3.5, `Poppin_File_Sorter_White` 4.2,
  `Perricone_MD_The_Power_Treatments` 6.9, `Office_Depot_HP_61Tricolor_Ink_Cartridge` 7.4,
  `Room_Essentials_Dish_Drainer_Collapsible_White` 13.4 ⇒ consider flagging / excluding these 5 for paint.
* **Field unit test** (`test_field_consistency.py --edits paint`, 3 objects): Cycles-baked vs GN+numpy U at all
  vertices: paint mean |Δ| 4.3–4.7e-4, p99 ≤ 2.4e-3, max ≤ 7.9e-3 (Voronoi evaluates identically in GN and Cycles;
  aged/moss on the same objects: max 1.9e-2–6.3e-2).
* **Regression of the default path** after the extension: a bench group re-rendered with the new `render_group.py`
  (gold/blue/aged/moss, v0, s = 0 / .5) is bit-identical to its existing renders (RGB, state, mask, pos: max |Δ| = 0)
  and its `meta.json` has the same keys and values apart from timings; train groups rendered after the install have
  the same `meta.json` structure as before; `check_pilot.py` and `contact_sheet.py` default outputs are byte-identical to the
  previous versions (kept in `_orig_20261031/`).

## Multi-stage families (2026-10-31 / 11-01) — burn, frost (bench + train), patina (bench, held-out)
Bench: the 40 groups of `bench_ms_config.json` × {burn, frost, patina} × 5 strengths × 3 views = **1,800 renders**; train:
`train_config.json` × {burn, frost} = **6,000 renders**; same camera / HDRI / rotation / exposure / DOF / roughness / seed as
the existing renders (commands in *Run*). Outputs `<obj>/{burn,frost,patina}/`, `<obj>/meta_ms.json`; per-object sheets
`contact/<obj>__<family>.jpg`; per-family overview `bench/contact/{burn,frost,patina}_overview.jpg` (Asus box, Pepsi box,
TERREX shoe, Allosaurus, Melissa & Doug puzzle: v0 at every s, the per-pixel blend counterfactual and its ΔE map at
s = .5, v1 / v2 at s = .5; state row below); checks `checks_ms.json`; non-linearity `bench/nonlinear_ms.json`
(validation subset `nonlinear_ms_val2.json`); logs `logs/<obj>_ms.log`, `logs/<obj>_ms_cpumon.json`, driver stdout
`bench/logs/driver_ms_stdout.txt`, `train/logs/driver_ms_restart.txt`.
**Status 2026-11-01 14:50: train 197 / 200 groups.** The multi-stage outputs of `Perricone_MD_Skin_Total_Body_Supplements`,
`JarroSil_Activated_Silicon_5exdZHIeLAp` and `TOP_TEN_HI_60KlbRbdoJA` were deleted by a cleanup of an aborted run after the
restarted run had completed them; re-running the train command (resumable) renders exactly these 3 groups (~4 min).

* **Time** (64 spp, 512², 16 threads, nice 10, two Blender processes at a time): bench per render mean 7.15 s (median
  7.09, p10 5.67, p90 8.80, max 11.5; burn 7.48, frost 7.15, patina 6.82), 324 s per group, **1 h 48 min** wall for 40
  groups; train per render mean 7.17 s (burn 7.31, frost 7.02), 217 s per group, ≈ 6 h wall for 200 groups.
* **Resources**: CPU max 1603 % per process (16 busy threads), 0 hits in 1,309 (bench) + 4,347 (train) `nvidia-smi`
  checks; new files 0.62 GB (bench) + 2.03 GB (train, 197 groups).
* **Checks** (`check_pilot.py`, added-edit mode vs the existing gold renders; bench 40 + train 200 groups): scene parameters
  of `meta_ms.json` == `meta.json` and re-rendered pos maps == `views/` (max |Δ| = 0) in every group; masks bit-identical to
  the gold masks; state = 0 everywhere at s = 0; s = 0 RGB vs the existing s = 0 gold RGB: max 1/255 in 357 of 360 bench
  views, 3/255 in 3 (0.028 % of pixels differ), train max 3/255; state never decreases with s (0 of 16.1 M bench and
  81.3 M train object-pixel steps per family). Mean visible state (bench) at s = .25 / .5 / .75: burn .09 / .41 / .82,
  frost .16 / .55 / .89, patina .13 / .49 / .86 (surface mean .14 / .50 / .86; burn starts on the bottom and
  downward-facing parts, which the cameras see less). Cross-view (object-space matching, 112 bench view pairs): stable
  pixels MAE ≤ 1e-4; mid-state pixels (.05 < t < .95) 0.036–0.074 vs 0.26–0.38 for shuffled correspondences. Binned by
  the local 5×5 state range (validation objects) the mid-state MAE is 0.002–0.005 where t is locally smooth and 0.04–0.06
  where t changes by > .2 within 5 px (resampling of steep gradients; 81–92 % of mid-state pixels, because τ contains the
  FBM detail octaves) ⇒ the state maps are consistent across views.
* **Field unit test** (`test_field_consistency.py --edits burn,frost,patina`, 3 objects): Cycles-baked vs GN+numpy U at all
  vertices: mean |Δ| 3.2–9.8e-4, p99 ≤ 8e-3, max ≤ 6.1e-2 (aged / moss on the same objects: 4–9e-4, max ≤ 6.3e-2).
* **Non-linearity** (`check_nonlinear.py`, bench 40 groups × 3 views; object pixels with true t ∈ [.4, .6] at s = .5;
  ΔE between the s = .5 render and the per-pixel linear mix (1−t)·rgb(0) + t·rgb(1); pixel-pooled mean, group median in
  brackets). *best blend* = residual of the best blend weight α ∈ [0, 1] per pixel (how far the look is OFF the line
  between the endpoint looks; a mis-timed but on-line path scores ~0):

  | edit | groups | pixels | ΔE76 (median) | CIEDE2000 | ΔE76, mix in linear light | best blend | ΔE(s.5 vs s0) |
  |---|---|---|---|---|---|---|---|
  | gold (state = s) | 40 | 4.03 M | 4.62 (4.37) | 3.15 | 5.96 | 3.13 | 22.4 |
  | blue (state = s) | 40 | 4.03 M | 2.17 (2.04) | 1.37 | 3.59 | 1.04 | 22.0 |
  | aged (coverage) | 40 | 121 k | 3.36 (3.52) | 2.81 | 3.42 | 1.78 | 11.9 |
  | moss (coverage) | 40 | 101 k | 7.51 (7.29) | 6.09 | 4.56 | 3.71 | 15.1 |
  | paint (coverage) | 29 | 107 k | 5.34 (4.93) | 4.65 | 3.38 | 1.83 | 18.6 |
  | **burn** | 40 | 430 k | **15.34 (15.79)** | 12.04 | 20.20 | **11.81** | 30.7 |
  | **frost** | 40 | 413 k | **9.61 (9.37)** | 8.42 | 7.44 | **3.65** | 20.9 |
  | **patina** | 40 | 423 k | **22.57 (22.19)** | 20.95 | 23.18 | **20.01** | 24.7 |

  Coverage / tint families stay within ΔE ≈ 2–7.5 of the blend at their true state (and ≤ 3.7 of the best blend; moss
  and paint frontier pixels are anti-aliased or dithered mixes); burn and patina pass through intermediate materials (dark
  brown char, metallic tarnish) that no blend of the endpoints reproduces. **frost is mostly a timing non-linearity**: its
  layer turns opaque early (ΔE 9.6 at the true t) but the mid-stage stays close to the base → frost line (best-blend
  residual 3.65 ≈ moss), so it supports "state ≠ blend weight" much more weakly than burn and patina. Per object, burn is
  lowest on brown / dark objects (Allosaurus 6.8), frost on light objects (Cream_Tieks flats 4.1), patina ≥ 16 everywhere.
  Validation (TERREX_FAST_R + Schleich_Allosaurus, before the full runs): gold 5.7, blue 2.8, aged 2.8, moss 5.0,
  paint 6.5 | burn 9.3, frost 12.9, patina 19.8 (best blend 4.1 / 1.6 / 1.7 / 2.7 / 1.8 | 6.7 / 3.8 / 15.2).
* **Regression of the default path** after the extension (renders made with the new `render_group.py`): a bench group with
  gold / blue / aged / moss (v0, all s) is bit-identical to its existing renders (60 images + pos map, max |Δ| = 0) with
  identical `meta.json` values apart from timings; paint (v0, all s) is bit-identical too (15 images); `check_pilot.py`
  pilot and paint-mode outputs are byte-identical to the previous version (`_orig_paint_20261031/`); `contact_sheet.py`
  is unchanged.
* **Prompts** (benchmark wording, same style as the other families): burn 'Make the object look burnt and charred.',
  frost 'Cover the object with frost.', patina (held-out, never in training) 'Cover the object with green copper patina.'.
  Training paraphrases that avoid the benchmark substrings ('burnt and charred', 'with frost'): burn 'Scorch the object
  with fire until it chars.', 'Make the object look fire-damaged and blackened.', 'Burn the surface of the object.',
  'Let flames scorch the object.'; frost 'Make the object frosty.', 'Let hoarfrost grow over the object.', 'Coat the object
  in ice crystals.', 'Make the object look frozen and covered in rime.'. (`synth/render_cases.py` EDITS and the `PARA`
  table in `train_student.py` do not yet contain burn / frost.)
