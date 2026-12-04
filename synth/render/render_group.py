"""GroupSlide-3D renderer: one GSO object = one group, N views x edits x strengths, Cycles CPU only.

Run headless (run_pilot.py does this; ALWAYS with CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= and -t 16):
  blender -b --factory-startup -t 16 --python render_group.py -- --obj ACE_Coffee_Mug_Kristen_16_oz_cup \
      --hdri data/hdri/hotel_room_1k.hdr --out data/pilot/ACE_Coffee_Mug_Kristen_16_oz_cup --seed 13

Per render it writes  <out>/<edit>/v<k>_s<SSS>_{rgb,state,mask}.png  (SSS = round(100*s)):
  rgb   8-bit sRGB PNG after AgX view transform (look 'AgX - Punchy')
  state 16-bit PNG, local edit state in [0,1] (un-premultiplied by pixel coverage; 0 outside the object)
  mask  16-bit PNG, anti-aliased object coverage in [0,1]
and once per view <out>/views/v<k>_pos.png (16-bit RGB, object-space surface point (p+1)/2, un-premultiplied),
plus <out>/meta.json (camera, HDRI, exposure, DOF, edit-field parameters, per-render times).

Edits are functions of s evaluated in OBJECT space (texture coords 'Object' + per-vertex attributes), so a surface point
has the same edit state in every view. gold/blue: state = s. aged/moss use an area-equalised susceptibility field
U(p) in [0,1] (computed from ~200k area-uniform surface samples evaluated with the *same* noise nodes in Geometry Nodes):
  st(p,s) = smoothstep(t(s)-w, t(s)+w, U(p)),  t(s) = 1 + w - s(c + 2w)   (moss: times a downward-facing gate)
and the frontier is dithered into object-space spots, a = smoothstep(d(p)-delta, d(p)+delta, st), d in [delta,1-delta].
state = a is the exact blend mask: monotone in s at every point, 0 at s=0, 1 at s=1 (moss: 1 where not gated), and the
area coverage grows ~linearly with s (no dead zone). See README.md.

paint (held-out TEST family, never in the default --edits): glossy white paint splatter. Same equalised threshold law
on a splat field (3D Voronoi distance to splat centres + droplet layer + FBM birth-time / ragged-edge terms),
crisp edge (w = .02, no dithering), state = coverage. Its noise offsets come from a separate rng stream, so adding
paint to an already rendered group reproduces that group's camera / HDRI / exposure / DOF exactly:
  blender ... --python render_group.py -- --obj X --hdri H --out <bench>/X --seed S --roughness R \
      --edits paint --meta_name meta_paint.json --keep_views 1
writes <out>/paint/*, <out>/meta_paint.json and never touches meta.json, views/ or the other edits.

Multi-stage families burn / frost (train) and patina (held-out TEST family), never in the default --edits: the state is a
CONTINUOUS position along a physical appearance trajectory, t(p,s) = clip((s(1+w) - tau(p)) / w, 0, 1) with a wide front
w = .5 and tau = 1 - U (area-equalised susceptibility rank, same machinery as aged/moss); the appearance is a multi-stop
ramp over t (albedo as a function of the base albedo, roughness, metallic, specular, bump, family extras), so the
mid-stage look is not a mix of the s=0 and s=1 looks. Each family has its own rng stream, so it can be added to rendered
groups like paint:
  ... --edits burn,frost,patina --meta_name meta_ms.json --keep_views 1
"""
import argparse, json, math, os, shutil, sys, time
from pathlib import Path
import numpy as np
import bpy
from mathutils import Matrix, Vector

# ----------------------------------------------------------------------------------------------- parameters
EDIT_PARAMS = dict(
    # F0 more saturated than measured gold (1,.77,.34): a lone object lacks the interreflections that make gold look gold
    gold=dict(color=(0.95, 0.58, 0.15), roughness=0.2, edge_tint=(1.0, 0.85, 0.55)),  # linear F0, F82 edge tint
    blue=dict(hue=0.6417, sat=0.98, val=0.85, gamma=0.8, sat_falloff=0.7),  # = linear (0.015,0.14,0.85)
    aged=dict(w=0.10, c=1.0, w_n2=0.6, w_geo=2.0, cav_w=0.7, desat=0.35, darken=0.12, roughness=0.9,
              bump_dist=0.0035, opacity=(0.6, 1.0), dither=(45.0, 0.12, 3.5),
              rust_dark=(0.030, 0.013, 0.007), rust_mid=(0.11, 0.040, 0.014), rust_orange=(0.24, 0.075, 0.020),
              grime=(0.030, 0.027, 0.022)),
    moss=dict(w=0.10, c=1.0, w_up=2.0, w_n1=0.9, w_n2=0.5, w_cav=0.8, roughness=1.0,
              sheen=0.5, bump_dist=0.006, dither=(40.0, 0.14, 3.5),
              moss_dark=(0.010, 0.026, 0.004), moss_light=(0.055, 0.12, 0.014), moss_tip=(0.13, 0.15, 0.03)),
    # held-out test family (README): F = max(-z(v1), v2_w * -z(v2) + v2_o) + n1_w z(n1) + n2_w z(n2)
    #   v1 splat centres: 3D Voronoi distance (scale, smoothness; 0 = F1, >0 = SMOOTH_F1); v2 droplets (scale, smoothness,
    #   weight, offset); n1 where paint lands first, n2 ragged edges / satellites: FBM (scale, detail, roughness, weight)
    paint=dict(w=0.02, c=1.0, v1=(7.0, 0.0), v2=(22.0, 0.0, 0.7, -0.9), n1=(1.5, 2.0, 0.5, 0.2),
               n2=(45.0, 3.0, 0.6, 0.25), albedo=((0.85, 0.85, 0.84), (0.90, 0.90, 0.89)), tone_scale=3.0,
               roughness=(0.22, 0.28), bump_dist=0.002, rim=(0.03, 0.5), peel=(120.0, 0.1)),
    # multi-stage families (README *Multi-stage edits*): t = clip((s(1+w) - tau)/w, 0, 1), tau = 1 - U; stops = t of the
    # intermediate stages (t = 0: original material, t = 1: final stage); per-stop values listed for stops 1, 2, 3 (= t 1)
    # susceptibility F = n1_w z(n1) + n2_w z(n2) + geometry terms; n1/n2 = FBM (scale, detail, roughness, weight)
    burn=dict(w=0.5, n1=(2.0, 3.0, 0.55, 1.0), n2=(9.0, 4.0, 0.6, 0.5), w_edge=1.6, w_low=1.4, w_down=0.8,
              stops=(0.35, 0.5, 0.75),                                  # scorch | browned | charring | (t = 1) char
              scorch_mult=(0.66, 0.40, 0.18), scorch_desat=0.35,        # warm brown multiply of the desaturated base
              browned=(0.07, 0.035, 0.014), browned_keep=0.10,          # dark brown (+ 10 % of the scorched base)
              charring=(0.022, 0.013, 0.008), charring_keep=0.02,       # blackish brown
              char=(0.03, 0.028, 0.026), char_var=(14.0, 0.7, 1.3),     # matte black char blocks, FBM (scale, min, max)
              crackle=(22.0, 0.06, 0.25),                               # crack cells: scale, crack width, crack albedo factor
              rough=(0.6, 0.75, 0.85, 0.9), spec=(0.45, 0.4, 0.35, 0.3), bump=(0.0, 0.0, 0.3, 1.0), bump_dist=0.004),
    frost=dict(w=0.5, n1=(3.0, 3.0, 0.55, 1.0), n2=(14.0, 4.0, 0.6, 0.6), w_edge=1.6, w_up=1.4,
               stops=(0.3, 0.65),                                       # haze | opaque crystalline | (t = 1) white-blue frost
               haze=(0.60, 0.72, 0.88), haze_cover=0.3, haze_desat=0.5,  # translucent bluish-white veil
               crystal=(0.92, 0.93, 0.94), crystal_cover=0.9,           # opaque bright-white crystalline layer (airy)
               frost=(0.58, 0.72, 0.93), grain_var=(60.0, 0.88, 1.04),  # dense white-blue frost, FBM (scale, min, max)
               rough=(0.5, 0.75, 0.85), spec=(0.45, 0.35, 0.3), sheen=(0.05, 0.25, 0.4),
               sparkle=(90.0, 0.06, 0.5, 0.08, 3.0), spark=(0.2, 1.0, 0.7),  # glint facets: cell scale, fraction, normal
               grain=(110.0, 320.0), bump=(0.15, 0.6, 1.0), bump_dist=0.0015),  # tilt, coat roughness / IOR; amount
    patina=dict(w=0.5, n1=(2.5, 3.0, 0.55, 1.0), n2=(16.0, 4.0, 0.6, 0.6), w_cav=2.2,
                stops=(0.35, 0.68),                                     # bronze tarnish | dark tarnish | (t = 1) verdigris
                bronze=(0.40, 0.25, 0.12), bronze_cover=0.65, bronze_keep=0.6,  # metallic bronze over the darkened base
                tarnish=(0.07, 0.042, 0.027), tarnish_var=(9.0, 0.7, 1.3),
                verdigris=((0.08, 0.30, 0.24), (0.27, 0.53, 0.44)), vg_scale=(6.0, 40.0),  # matte teal crust colours
                vg_mix=(0.2, 0.8), vg_fine=(0.75, 1.2), vg_cav=0.45,   # large-scale mix range, fine FBM, cavity darkening
                crust=(12.0, 0.15), metal=(0.65, 0.55, 0.0), rough=(0.33, 0.45, 0.9), spec=(0.5, 0.5, 0.35),
                crust_noise=55.0, bump=(0.0, 0.1, 1.0), bump_dist=0.0025),
    # ---- GroupSlide-3D v2 (11-11). Multi-stage kinds with 'geo' {attribute: weight}: F = n1_w z(n1) + n2_w z(n2) + sum w a
    dust=dict(w=0.35, n1=(2.5, 3.0, 0.55, 1.0), n2=(14.0, 4.0, 0.6, 0.4), geo={'gs_up': 1.8},
              color=(0.50, 0.47, 0.42), var=(18.0, 0.85, 1.1), rough=0.95, spec=0.25, sheen=0.4, bump_dist=0.0015),
    mud=dict(w=0.5, n1=(2.2, 3.0, 0.55, 1.0), n2=(11.0, 4.0, 0.6, 0.6), geo={'gs_low': 2.0}, stops=(0.35, 0.7),
             wet=(0.07, 0.05, 0.035), drying=(0.20, 0.15, 0.10), dry=(0.42, 0.34, 0.25), cracks=(10.0, 0.03, 0.3),
             rough=(0.12, 0.55, 0.92), coat=(0.5, 0.1, 0.0), bump=(0.6, 0.8, 1.0), bump_dist=0.004),
    ivy=dict(w=0.4, n1=(2.0, 3.0, 0.55, 1.0), n2=(9.0, 4.0, 0.6, 0.5), geo={'gs_low': 1.6, 'gs_cav': 0.5},
             cells=13.0, leaf=(0.60, 0.46), green=((0.03, 0.10, 0.025), (0.09, 0.22, 0.05)), rough=0.45, sheen=0.2, bump_dist=0.004),
    mold=dict(w=0.5, n1=(3.0, 3.0, 0.55, 1.0), n2=(16.0, 4.0, 0.6, 0.7), geo={'gs_cav': 1.2}, stops=(0.3, 0.65),
              discolor=(0.78, 0.66, 0.48), rot=(0.07, 0.05, 0.03), mold=((0.62, 0.66, 0.55), (0.25, 0.40, 0.30)),
              rough=(0.7, 0.85, 1.0), sheen=(0.0, 0.2, 0.7), bump=(0.1, 0.3, 1.0), bump_dist=0.002),
    heat=dict(w=0.5, n1=(2.0, 3.0, 0.55, 0.6), n2=(9.0, 4.0, 0.6, 0.3), geo={'gs_low': 1.8, 'gs_edge': 0.5}, stops=(0.3, 0.6),
              oxide=(0.30, 0.20, 0.10), glow_albedo=(0.05, 0.02, 0.015), glow=((1.0, 0.08, 0.01), (1.0, 0.30, 0.03)),
              strength=(0.7, 1.5), metal=(0.4, 0.2, 0.1), rough=(0.4, 0.5, 0.6), bump_dist=0.002),
    choco=dict(w=0.25, n1=(3.0, 3.0, 0.55, 0.6), n2=(12.0, 4.0, 0.6, 0.3), geo={'gs_low': -2.2},
               color=(0.055, 0.028, 0.014), var=(8.0, 0.85, 1.15), base_keep=0.0, rough=0.18, spec=0.6,
               coat=(0.8, 0.05, 1.45), lumps=5.0, bump_dist=0.006),
    polka=dict(w=0.5, n1=(1.5, 2.0, 0.5, 1.0), n2=(6.0, 3.0, 0.55, 0.3), geo={}, cells=12.0, radius=(0.34, 0.30),
               color=(0.65, 0.03, 0.04), rough=0.35, spec=0.55, bump_dist=0.0015),
    salt=dict(w=0.4, n1=(2.5, 3.0, 0.55, 1.0), n2=(14.0, 4.0, 0.6, 0.6), geo={'gs_edge': 1.8, 'gs_cav': 0.6},
              color=(0.86, 0.86, 0.84), cells=60.0, rough=0.55, spec=0.6, bump_dist=0.003),
    snow=dict(w=0.4, n1=(2.5, 3.0, 0.55, 1.0), n2=(12.0, 4.0, 0.6, 0.5), geo={'gs_up': 2.2, 'gs_edge': 0.3}, stops=(0.4,),
              white=(0.90, 0.91, 0.95), rough=(0.85, 0.95), sheen=(0.15, 0.3), bump=(0.3, 1.0), bump_dist=0.005),
    soot=dict(w=0.4, n1=(2.2, 3.0, 0.55, 1.0), n2=(12.0, 4.0, 0.6, 0.5), geo={'gs_low': 1.6, 'gs_edge': 0.8},
              color=(0.025, 0.023, 0.022), var=(25.0, 0.8, 1.25), rough=1.0, spec=0.2, sheen=0.0, bump_dist=0.0015),
    flowers=dict(w=0.4, n1=(2.5, 3.0, 0.55, 1.0), n2=(10.0, 4.0, 0.6, 0.5), geo={'gs_up': 0.8}, cells=14.0,
                 leaf=(0.05, 0.14, 0.035), petals=((0.85, 0.25, 0.45), (0.9, 0.9, 0.85), (0.9, 0.72, 0.08), (0.5, 0.22, 0.65)),
                 center=(0.6, 0.4, 0.05), radius=(0.44, 0.34), rough=0.55, bump_dist=0.004),
    sunbleach=dict(w=0.7, n1=(2.0, 3.0, 0.5, 0.5), n2=(10.0, 3.0, 0.5, 0.2), geo={'gs_face': 2.0}, stops=(0.5,),
                   pale=(0.86, 0.84, 0.79), rough=(0.15, 0.85), bump_dist=0.001),
    graffiti=dict(w=0.45, n1=(1.2, 2.0, 0.5, 1.0), n2=(5.0, 3.0, 0.55, 0.4), geo={}, cells=5.0,
                  palette=((0.8, 0.05, 0.5), (0.0, 0.6, 0.8), (0.95, 0.8, 0.0), (0.95, 0.35, 0.02), (0.35, 0.85, 0.1)),
                  rough=0.35, spec=0.5, bump_dist=0.001),
    honey=dict(w=0.25, n1=(3.0, 3.0, 0.55, 0.6), n2=(12.0, 4.0, 0.6, 0.3), geo={'gs_low': -2.2},
               color=(0.55, 0.28, 0.03), var=(6.0, 0.9, 1.1), base_keep=0.35, rough=0.05, spec=0.6,
               coat=(1.0, 0.02, 1.5), lumps=4.0, bump_dist=0.006),
    # uniform v2 families (state = s): tint like blue, metals like gold, patterned materials, emission
    red=dict(hue=0.0, sat=0.98, val=0.75, gamma=0.8, sat_falloff=0.7),
    chrome=dict(color=(0.90, 0.90, 0.92), roughness=0.06, edge_tint=(1.0, 1.0, 1.0)),
    copper=dict(color=(0.95, 0.62, 0.50), roughness=0.25, edge_tint=(1.0, 0.85, 0.78)),
    wood=dict(dark=(0.20, 0.10, 0.045), light=(0.45, 0.27, 0.12), scale=14.0, distortion=1.5, rough=0.55, bump_dist=0.002),
    marble=dict(white=(0.86, 0.85, 0.83), vein=(0.32, 0.32, 0.34), scale=2.5, rough=0.12, spec=0.6),
    neon=dict(albedo=(0.9, 0.25, 0.6), color=(1.0, 0.12, 0.55), strength=1.0, rough=0.3),
    # held-out test families added 11-10 (same state law, new looks); susceptibility geometry terms in Fields.np_F
    peel=dict(w=0.4, n1=(2.2, 3.0, 0.55, 1.0), n2=(12.0, 4.0, 0.6, 0.5), w_edge=1.8,
              stops=(0.3, 0.65),                                     # hairline cracks | wide cracks, lifting | (t = 1) flaked
              aged=((0.93, 0.88, 0.74), 0.15), dull=((0.85, 0.80, 0.66), 0.35),   # yellowed / dulled paint (mult, desat)
              cells=(16.0, (5.0, -3.0, 2.0)), crack_w=(0.012, 0.045, 0.07), crack=(0.025, 0.022, 0.02),  # flake cells
              lost=(0.12, 0.62), primer=(0.40, 0.37, 0.31), primer_var=(30.0, 0.85, 1.1),  # flaked fraction t2 / t1
              rough=(0.6, 0.7, 0.75), primer_rough=0.85, lift=0.4, bump=(0.3, 0.8, 1.0), bump_dist=0.003),
    wet=dict(w=0.35, n1=(2.0, 3.0, 0.55, 0.7), n2=(10.0, 4.0, 0.6, 0.35), w_low=2.4, w_edge=0.0,
             stops=(0.4, 0.75),                                      # damp | wet film | (t = 1) soaked, beaded drops
             dark=((1.4, 0.86), (1.75, 0.74), (1.9, 0.68)),           # wet darkening: albedo^g * k per stop
             rough=(0.32, 0.12, 0.07), spec=(0.55, 0.65, 0.8), coat=(0.0, 0.45, 1.0), coat_rough=0.03, coat_ior=1.33,
             drops=(30.0, 0.38), bump=(0.0, 0.15, 1.0), bump_dist=0.004),  # bead cells: scale, radius at t = 1
    stone=dict(w=0.5, n1=(2.5, 3.0, 0.55, 1.0), n2=(14.0, 4.0, 0.6, 0.6), w_low=1.5, w_edge=0.5,
               stops=(0.3, 0.65),                                    # chalky mineral crust | sandstone | (t = 1) grey granite
               chalk=(0.62, 0.60, 0.55), chalk_cover=0.6, chalk_desat=0.8,
               sand=(0.33, 0.31, 0.27), sand_keep=0.12, grain=(70.0, 0.75, 1.25),
               granite=(0.17, 0.17, 0.165), speckle=(160.0, 0.55, 1.6), cracks=(9.0, 0.035, 0.35),
               rough=(0.7, 0.85, 0.9), spec=(0.45, 0.4, 0.35), bump=(0.2, 0.6, 1.0), bump_dist=0.003),
)
# noise components that enter the susceptibility fields (FBM, normalised, 3D, object space + random offset)
FIELD_NOISE = {'a_n1': (2.2, 3.0, 0.55), 'a_n2': (12.0, 4.0, 0.60),
               'm_n1': (2.5, 3.0, 0.55), 'm_n2': (10.0, 4.0, 0.60)}
NKNOTS = 24  # piecewise-linear CDF knots for equalisation
BASE_EDITS = ('gold', 'blue', 'aged', 'moss')   # training families (default --edits); 'paint' is the held-out test family
# (burn / frost / patina: multi-stage families below, also never in the default --edits)
PAINT_COMPS = ('p_v1', 'p_v2', 'p_n1', 'p_n2')   # paint field components (see EDIT_PARAMS['paint'])
PAINT_RNG_TAG = 7  # paint offsets ~ default_rng([seed, PAINT_RNG_TAG]): the group's main rng stream is not consumed
MS_EDITS = ('burn', 'frost', 'patina', 'peel', 'wet', 'stone',   # multi-stage families (continuous state)
            # GroupSlide-3D v2 (11-11): training families ...
            'dust', 'mud', 'ivy', 'mold', 'heat', 'choco', 'polka', 'salt',
            # ... and new test families
            'snow', 'soot', 'flowers', 'sunbleach', 'graffiti', 'honey')
GS2_MS = MS_EDITS[6:]
UNI_EDITS = ('red', 'chrome', 'copper', 'wood', 'marble', 'neon')   # v2 uniform families: state = s everywhere (like gold / blue)
# held-out test families: patina, and (11-10) peel = cracking + peeling paint, wet = soaking wet, stone = turning to stone
MS_COMPS = {'burn': ('b_n1', 'b_n2'), 'frost': ('f_n1', 'f_n2'), 'patina': ('pt_n1', 'pt_n2'),
            'peel': ('pl_n1', 'pl_n2'), 'wet': ('wt_n1', 'wt_n2'), 'stone': ('st_n1', 'st_n2')}  # FBM n1, n2 per family
MS_COMPS.update({k: (f'{k}_n1', f'{k}_n2') for k in GS2_MS})
MS_RNG_TAG = {'burn': 11, 'frost': 12, 'patina': 13, 'peel': 14, 'wet': 15, 'stone': 16}  # offsets ~ default_rng([seed, tag])
MS_RNG_TAG.update({k: 17 + i for i, k in enumerate(GS2_MS)})
FACE_DIR = (0.5, -0.4, 0.75)   # sunbleach: the object-space direction of the light (normalised in face_feature)
LOW_EDITS = ('burn', 'wet', 'stone')   # families whose field reads gs_low / gs_down (attributes created only for these)


def parse():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument('--obj', required=True)
    ap.add_argument('--gso_root', default=str(Path(os.environ.get("STATESLIDER_DATA", "data")) / 'gso'))
    ap.add_argument('--hdri', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--edits', default='gold,blue,aged,moss', help='also: paint, burn, frost, patina (added edits)')
    ap.add_argument('--strengths', default='0,0.25,0.5,0.75,1')
    ap.add_argument('--nviews', type=int, default=3)
    ap.add_argument('--only_views', default='', help='comma list of view indices to render (default all)')
    ap.add_argument('--res', type=int, default=512)
    ap.add_argument('--samples', type=int, default=64)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--roughness', type=float, default=-1.0, help='base roughness (<0: random 0.35-0.6)')
    ap.add_argument('--look', default='AgX - Punchy')
    ap.add_argument('--ground', default='catcher', choices=['catcher', 'none'])
    ap.add_argument('--nsamp', type=int, default=200000)
    ap.add_argument('--elev', default='5,35')
    ap.add_argument('--gap', default='60,140')
    ap.add_argument('--fill', default='0.42,0.66')
    ap.add_argument('--lens', default='35,55')
    ap.add_argument('--exp_jitter', type=float, default=0.3)
    ap.add_argument('--boost', type=float, default=1.0, help='exposure: grey card (albedo .18) under the HDRI '
                    'irradiance maps to .18*boost scene-linear')
    ap.add_argument('--override', default='', help='JSON deep-merged into EDIT_PARAMS, e.g. {"gold":{"roughness":0.2}}')
    ap.add_argument('--dof', type=int, default=1)
    ap.add_argument('--phys_size', default='0.15,0.45', help='assumed real object size (m) for DOF equivalence')
    ap.add_argument('--fstop', default='2.8,5.6')
    ap.add_argument('--meta_name', default='meta.json',
                    help='meta file inside --out; e.g. meta_paint.json to ADD an edit to an already rendered group')
    ap.add_argument('--device', default='cpu', choices=['cpu', 'gpu'],
                    help='gpu (11-11): Cycles on the visible GPU (OptiX) incl. OIDN; checked against the CPU renders: mean |diff| '
                         '0.03/255, identical state maps. Default cpu keeps the original behaviour')
    ap.add_argument('--keep_views', type=int, default=0,
                    help='1: never overwrite an existing views/v<k>_pos.png; the re-rendered map is compared with it '
                         '(max |diff| -> meta pos_check_maxabs) and discarded')
    return ap.parse_args(argv)


# ----------------------------------------------------------------------------------------------- node helpers
def L(nt, a, b):
    nt.links.new(a, b)


def sock(coll, ident):
    for s in coll:
        if s.identifier == ident:
            return s
    raise KeyError(ident)


def enabled(coll, name):
    for s in coll:
        if s.name == name and s.enabled:
            return s
    raise KeyError(name)


def setin(nt, socket, x):
    if isinstance(x, (int, float)):
        socket.default_value = x
    elif isinstance(x, (tuple, list)) and not hasattr(x, 'node'):
        socket.default_value = x
    else:
        L(nt, x, socket)


def M(nt, op, a, b=None, c=None, clamp=False):
    n = nt.nodes.new('ShaderNodeMath')
    n.operation = op
    n.use_clamp = clamp
    for i, x in enumerate((a, b, c)):
        if x is not None:
            setin(nt, n.inputs[i], float(x) if isinstance(x, (int, float, np.floating)) else x)
    return n.outputs[0]


def maprange(nt, v, fmin, fmax, tmin=0.0, tmax=1.0, interp='LINEAR'):
    n = nt.nodes.new('ShaderNodeMapRange')
    n.data_type = 'FLOAT'
    n.interpolation_type = interp
    n.clamp = True
    for sname, x in (('Value', v), ('From Min', fmin), ('From Max', fmax), ('To Min', tmin), ('To Max', tmax)):
        setin(nt, n.inputs[sname], float(x) if isinstance(x, (int, float, np.floating)) else x)
    return n.outputs['Result']


def noise(nt, vec, scale, detail, rough, offset):
    add = nt.nodes.new('ShaderNodeVectorMath')
    add.operation = 'ADD'
    L(nt, vec, add.inputs[0])
    add.inputs[1].default_value = tuple(float(o) for o in offset)
    n = nt.nodes.new('ShaderNodeTexNoise')
    n.noise_dimensions = '3D'
    n.noise_type = 'FBM'
    n.normalize = True
    n.inputs['Scale'].default_value = scale
    n.inputs['Detail'].default_value = detail
    n.inputs['Roughness'].default_value = rough
    n.inputs['Lacunarity'].default_value = 2.0
    n.inputs['Distortion'].default_value = 0.0
    L(nt, add.outputs[0], n.inputs['Vector'])
    return n.outputs['Fac']


def voronoi(nt, vec, scale, smooth, offset):
    """3D Euclidean Voronoi distance to the nearest feature point (cell units); smooth > 0: SMOOTH_F1 (rounded unions)."""
    add = nt.nodes.new('ShaderNodeVectorMath')
    add.operation = 'ADD'
    L(nt, vec, add.inputs[0])
    add.inputs[1].default_value = tuple(float(o) for o in offset)
    n = nt.nodes.new('ShaderNodeTexVoronoi')
    n.voronoi_dimensions = '3D'
    n.feature = 'SMOOTH_F1' if smooth > 0 else 'F1'
    n.distance = 'EUCLIDEAN'
    n.inputs['Scale'].default_value = scale
    n.inputs['Detail'].default_value = 0.0
    if smooth > 0:  # (name lookup only sees available sockets)
        n.inputs['Smoothness'].default_value = float(smooth)
    n.inputs['Randomness'].default_value = 1.0
    L(nt, add.outputs[0], n.inputs['Vector'])
    return n.outputs['Distance']


def mixc(nt, fac, a, b):
    n = nt.nodes.new('ShaderNodeMix')
    n.data_type = 'RGBA'
    n.blend_type = 'MIX'
    n.clamp_factor = True
    setin(nt, sock(n.inputs, 'Factor_Float'), fac)
    setin(nt, sock(n.inputs, 'A_Color'), a if not isinstance(a, tuple) else (*a, 1.0))
    setin(nt, sock(n.inputs, 'B_Color'), b if not isinstance(b, tuple) else (*b, 1.0))
    return sock(n.outputs, 'Result_Color')


def gamma(nt, col, g):
    n = nt.nodes.new('ShaderNodeGamma')
    setin(nt, n.inputs['Color'], col if not isinstance(col, tuple) else (*col, 1.0))
    n.inputs['Gamma'].default_value = g
    return n.outputs['Color']


def mixc_perc(nt, fac, a, b, g=2.2):
    """Mix in a gamma-encoded (perceptual) space: ((1-f) a^(1/g) + f b^(1/g))^g. b may be a constant tuple."""
    bb = tuple(float(x) ** (1.0 / g) for x in b) if isinstance(b, tuple) else gamma(nt, b, 1.0 / g)
    return gamma(nt, mixc(nt, fac, gamma(nt, a, 1.0 / g), bb), g)


def scale_color(nt, col, f):
    n = nt.nodes.new('ShaderNodeVectorMath')
    n.operation = 'SCALE'
    L(nt, col, n.inputs[0])
    setin(nt, n.inputs['Scale'], f)
    return n.outputs['Vector']


def vmul(nt, vec, f):
    n = nt.nodes.new('ShaderNodeVectorMath')
    n.operation = 'MULTIPLY'
    L(nt, vec, n.inputs[0])
    n.inputs[1].default_value = tuple(float(x) for x in f)
    return n.outputs['Vector']


def dither(nt, pos, st, prm):
    """Turn the smooth state of the growth frontier into object-space spots that merge as s grows.
    a = smoothstep(d-delta, d+delta, st) with d = delta + (1-2 delta) * clamp(spread*(noise-.5)+.5) in [delta, 1-delta]
    => a(st=0)=0, a(st=1)=1, a monotone in st (hence in s). The returned value is the actual blend mask (state AOV)."""
    scale, delta, spread = prm
    dn = noise(nt, pos, scale, 6.0, 0.6, (17.0, -13.0, 5.0))
    d0 = M(nt, 'MULTIPLY_ADD', dn, spread, 0.5 - 0.5 * spread, clamp=True)
    d = M(nt, 'MULTIPLY_ADD', d0, 1.0 - 2.0 * delta, delta)
    return maprange(nt, st, M(nt, 'SUBTRACT', d, delta), M(nt, 'ADD', d, delta), 0.0, 1.0, 'SMOOTHSTEP')


def shader_attr(nt, name):
    n = nt.nodes.new('ShaderNodeAttribute')
    n.attribute_type = 'GEOMETRY'
    n.attribute_name = name
    return n.outputs['Fac']


# ---- multi-stop ramps over the state t (multi-stage families) ----
def isconst(x):
    return isinstance(x, (int, float, np.floating))


def seg(nt, t, a, b, interp='LINEAR'):
    """Segment factor: 0 for t <= a, 1 for t >= b (clamped Map Range)."""
    return maprange(nt, t, a, b, 0.0, 1.0, interp)


def lerp_f(nt, f, a, b):
    """a + f (b - a); a, b float constants or sockets (f = 0 returns a exactly)."""
    if isconst(a) and isconst(b):
        return M(nt, 'MULTIPLY_ADD', f, float(b) - float(a), float(a))
    return M(nt, 'MULTIPLY_ADD', f, M(nt, 'SUBTRACT', b, a), a)


def ramp_f(nt, t, stops, interp='LINEAR'):
    """Multi-stop scalar ramp: stops = [(t_0, v_0), ..., (t_K, v_K)] (v_k float or socket), piecewise interpolation
    between consecutive stops (v_0 for t <= t_0, v_K for t >= t_K)."""
    v = stops[0][1]
    for (ta, _), (tb, vb) in zip(stops[:-1], stops[1:]):
        v = lerp_f(nt, seg(nt, t, ta, tb, interp), v, vb)
    return v


def ramp_c(nt, t, stops, interp='LINEAR', g=2.2):
    """Multi-stop colour ramp (colours = constant tuples or sockets, e.g. functions of the base albedo), interpolated
    in a gamma-encoded (perceptual) space like mixc_perc: ((1-f) a^(1/g) + f b^(1/g))^g within each segment."""
    enc = lambda c: tuple(float(x) ** (1.0 / g) for x in c) if isinstance(c, (tuple, list)) else gamma(nt, c, 1.0 / g)
    v = enc(stops[0][1])
    for (ta, _), (tb, cb) in zip(stops[:-1], stops[1:]):
        v = mixc(nt, seg(nt, t, ta, tb, interp), v, enc(cb))
    return gamma(nt, v, g)


def desat(nt, col, k):
    """mix(col, luminance(col), k)."""
    gray = nt.nodes.new('ShaderNodeRGBToBW')
    L(nt, col, gray.inputs[0])
    return mixc(nt, k, col, gray.outputs[0])


def vadd(nt, a, b):
    n = nt.nodes.new('ShaderNodeVectorMath')
    n.operation = 'ADD'
    setin(nt, n.inputs[0], a)
    setin(nt, n.inputs[1], tuple(float(x) for x in b) if isinstance(b, (tuple, list)) else b)
    return n.outputs['Vector']


# ----------------------------------------------------------------------------------------------- field definitions
class Fields:
    """Builds the aged / moss (/ paint / burn / frost / patina) susceptibility fields identically in numpy (samples) and
    in shader nodes."""

    def __init__(self, rng):
        self.offsets = {k: rng.uniform(-100, 100, 3).tolist() for k in FIELD_NOISE}
        self.mu, self.sd, self.knots, self.stats = {}, {}, {}, {}
        self.paint = False
        self.ms = []   # enabled multi-stage families

    def init_paint(self, rng):
        """Enable the paint field. Offsets come from a SEPARATE rng, so the group's other draws are unchanged."""
        self.paint = True
        for k in PAINT_COMPS:
            self.offsets[k] = rng.uniform(-100, 100, 3).tolist()

    def init_ms(self, kind, rng):
        """Enable a multi-stage family field; offsets from its own rng stream (main stream and other families untouched)."""
        self.ms.append(kind)
        for k in MS_COMPS[kind]:
            self.offsets[k] = rng.uniform(-100, 100, 3).tolist()

    def ms_comps(self):
        return [k for kind in self.ms for k in MS_COMPS[kind]]

    def comps(self):
        return list(FIELD_NOISE) + (list(PAINT_COMPS) if self.paint else []) + self.ms_comps()

    def kinds(self):
        return ('aged', 'moss') + (('paint',) if self.paint else ()) + tuple(self.ms)

    def attrs(self):
        """Per-vertex geometry attributes the fields read (gs_low / gs_down only exist when burn is enabled)."""
        geo = {a for k in self.ms for a in EDIT_PARAMS[k].get('geo', {})}
        low = any(k in LOW_EDITS for k in self.ms) or bool(geo & {'gs_low', 'gs_down'})
        return ['gs_edge', 'gs_cav', 'gs_up', 'gs_gate'] + (['gs_low', 'gs_down'] if low else []) + (['gs_face'] if 'gs_face' in geo else [])

    def raw(self, nt, pos, k):
        """Raw (un-standardised) component k as a node socket; nt is a shader OR a geometry-node tree."""
        if k in FIELD_NOISE:
            sc, de, ro = FIELD_NOISE[k]
            return noise(nt, pos, sc, de, ro, self.offsets[k])
        for kind, cs in MS_COMPS.items():
            if k in cs:
                sc, de, ro = EDIT_PARAMS[kind]['n1' if k == cs[0] else 'n2'][:3]
                return noise(nt, pos, sc, de, ro, self.offsets[k])
        p = EDIT_PARAMS['paint']
        if k in ('p_v1', 'p_v2'):
            q = p['v1'] if k == 'p_v1' else p['v2']
            return voronoi(nt, pos, q[0], q[1], self.offsets[k])
        sc, de, ro = (p['n1'] if k == 'p_n1' else p['n2'])[:3]
        return noise(nt, pos, sc, de, ro, self.offsets[k])

    # numpy side ---------------------------------------------------------
    def np_F(self, kind, smp):
        z = {k: (smp[k] - self.mu[k]) / self.sd[k] for k in self.comps()}
        if kind == 'aged':
            p = EDIT_PARAMS['aged']
            G = np.maximum(smp['gs_edge'], p['cav_w'] * smp['gs_cav'])
            return z['a_n1'] + p['w_n2'] * z['a_n2'] + p['w_geo'] * G
        if kind == 'paint':
            p = EDIT_PARAMS['paint']
            drops = np.maximum(-z['p_v1'], p['v2'][2] * -z['p_v2'] + p['v2'][3])
            return drops + p['n1'][3] * z['p_n1'] + p['n2'][3] * z['p_n2']
        if kind in MS_EDITS:
            p = EDIT_PARAMS[kind]
            c1, c2 = MS_COMPS[kind]
            F = p['n1'][3] * z[c1] + p['n2'][3] * z[c2]
            if 'geo' in p:         # v2 families: weighted geometry attributes
                return F + sum(w * smp[at] for at, w in p['geo'].items())
            if kind == 'burn':     # edges + bottom / downward-facing regions
                return F + p['w_edge'] * smp['gs_edge'] + p['w_low'] * smp['gs_low'] + p['w_down'] * smp['gs_down']
            if kind == 'frost':    # edges / convex + up-facing
                return F + p['w_edge'] * smp['gs_edge'] + p['w_up'] * smp['gs_up']
            if kind == 'peel':     # exposed edges / convex parts first (worn, flexed paint fails first)
                return F + p['w_edge'] * smp['gs_edge']
            if kind in ('wet', 'stone'):   # from the bottom up (water wicks up; stone creeps up from the ground)
                return F + p['w_low'] * smp['gs_low'] + p['w_edge'] * smp['gs_edge']
            return F + p['w_cav'] * smp['gs_cav']   # patina: cavities first
        p = EDIT_PARAMS['moss']
        return p['w_up'] * smp['gs_up'] + p['w_n1'] * z['m_n1'] + p['w_n2'] * z['m_n2'] + p['w_cav'] * smp['gs_cav']

    @staticmethod
    def np_gate(smp):
        return smp['gs_gate']

    def fit(self, smp):
        for k in self.comps():
            self.mu[k] = float(smp[k].mean())
            self.sd[k] = float(smp[k].std() + 1e-6)
        for kind in self.kinds():
            F = self.np_F(kind, smp)
            wts = self.np_gate(smp) if kind == 'moss' else np.ones_like(F)
            m = wts > 1e-6
            o = np.argsort(F[m])
            Fs, cw = F[m][o], np.cumsum(wts[m][o])
            cw = (cw - cw[0]) / (cw[-1] - cw[0])
            kn = np.interp(np.linspace(0, 1, NKNOTS + 1), cw, Fs)
            kn[0], kn[-1] = Fs[0], Fs[-1]
            for i in range(1, len(kn)):  # strictly increasing
                kn[i] = max(kn[i], kn[i - 1] + 1e-5)
            self.knots[kind] = kn.tolist()
            U = self.np_equalize(F, kn)
            self.stats[kind] = dict(F_mean=float(F.mean()), F_std=float(F.std()),
                                    U_weighted_mean=float((U * wts).sum() / wts.sum()),
                                    gate_area_frac=float(wts.mean()))

    @staticmethod
    def np_equalize(F, kn):
        K = len(kn) - 1
        return sum(np.clip((F - kn[k]) / (kn[k + 1] - kn[k]), 0, 1) / K for k in range(K))

    def np_state(self, kind, smp, s):
        p = EDIT_PARAMS[kind]
        U = self.np_equalize(self.np_F(kind, smp), np.array(self.knots[kind]))
        if kind in MS_EDITS:   # continuous state t = clip((s(1+w) - tau)/w, 0, 1), tau = 1 - U
            return np.clip((s * (1 + p['w']) - (1 - U)) / p['w'], 0, 1)
        lo, hi = 1 - s * (p['c'] + 2 * p['w']), 1 + 2 * p['w'] - s * (p['c'] + 2 * p['w'])
        x = np.clip((U - lo) / (hi - lo), 0, 1)
        st = x * x * (3 - 2 * x)
        return st * self.np_gate(smp) if kind == 'moss' else st

    # shader side --------------------------------------------------------
    def sh_comp(self, nt, pos, k):
        n = self.raw(nt, pos, k)
        return M(nt, 'MULTIPLY_ADD', n, 1.0 / self.sd[k], -self.mu[k] / self.sd[k])

    def sh_F(self, nt, pos, kind):
        p = EDIT_PARAMS[kind]
        if kind == 'aged':
            G = M(nt, 'MAXIMUM', shader_attr(nt, 'gs_edge'), M(nt, 'MULTIPLY', shader_attr(nt, 'gs_cav'), p['cav_w']))
            F = M(nt, 'ADD', self.sh_comp(nt, pos, 'a_n1'),
                  M(nt, 'MULTIPLY_ADD', self.sh_comp(nt, pos, 'a_n2'), p['w_n2'], M(nt, 'MULTIPLY', G, p['w_geo'])))
        elif kind == 'paint':
            drops = M(nt, 'MAXIMUM', M(nt, 'MULTIPLY', self.sh_comp(nt, pos, 'p_v1'), -1.0),
                      M(nt, 'MULTIPLY_ADD', self.sh_comp(nt, pos, 'p_v2'), -p['v2'][2], p['v2'][3]))
            F = M(nt, 'MULTIPLY_ADD', self.sh_comp(nt, pos, 'p_n1'), p['n1'][3], drops)
            F = M(nt, 'MULTIPLY_ADD', self.sh_comp(nt, pos, 'p_n2'), p['n2'][3], F)
        elif kind in MS_EDITS:
            c1, c2 = MS_COMPS[kind]
            if 'geo' in p:
                G = 0.0
                for at, w in p['geo'].items():
                    G = M(nt, 'MULTIPLY_ADD', shader_attr(nt, at), w, G)
            elif kind == 'burn':
                G = M(nt, 'MULTIPLY_ADD', shader_attr(nt, 'gs_edge'), p['w_edge'],
                      M(nt, 'MULTIPLY_ADD', shader_attr(nt, 'gs_low'), p['w_low'],
                        M(nt, 'MULTIPLY', shader_attr(nt, 'gs_down'), p['w_down'])))
            elif kind == 'frost':
                G = M(nt, 'MULTIPLY_ADD', shader_attr(nt, 'gs_edge'), p['w_edge'],
                      M(nt, 'MULTIPLY', shader_attr(nt, 'gs_up'), p['w_up']))
            elif kind == 'peel':
                G = M(nt, 'MULTIPLY', shader_attr(nt, 'gs_edge'), p['w_edge'])
            elif kind in ('wet', 'stone'):
                G = M(nt, 'MULTIPLY_ADD', shader_attr(nt, 'gs_low'), p['w_low'],
                      M(nt, 'MULTIPLY', shader_attr(nt, 'gs_edge'), p['w_edge']))
            else:
                G = M(nt, 'MULTIPLY', shader_attr(nt, 'gs_cav'), p['w_cav'])
            F = M(nt, 'MULTIPLY_ADD', self.sh_comp(nt, pos, c1), p['n1'][3], G)
            F = M(nt, 'MULTIPLY_ADD', self.sh_comp(nt, pos, c2), p['n2'][3], F)
        else:
            up, cav = shader_attr(nt, 'gs_up'), shader_attr(nt, 'gs_cav')
            F = M(nt, 'MULTIPLY_ADD', up, p['w_up'], M(nt, 'MULTIPLY', cav, p['w_cav']))
            F = M(nt, 'MULTIPLY_ADD', self.sh_comp(nt, pos, 'm_n1'), p['w_n1'], F)
            F = M(nt, 'MULTIPLY_ADD', self.sh_comp(nt, pos, 'm_n2'), p['w_n2'], F)
        return F

    def sh_U(self, nt, pos, kind):
        """Area-equalised field U(p) in [0,1]: sum of clamped Map-Range ramps through the CDF knots."""
        F = self.sh_F(nt, pos, kind)
        kn = self.knots[kind]
        K = len(kn) - 1
        U = None
        for k in range(K):
            r = maprange(nt, F, kn[k], kn[k + 1], 0.0, 1.0 / K)
            U = r if U is None else M(nt, 'ADD', U, r)
        return U

    def sh_state(self, nt, pos, s, kind, U=None):
        p = EDIT_PARAMS[kind]
        if U is None:
            U = self.sh_U(nt, pos, kind)
        if kind in MS_EDITS:   # t = clamp((U - lo)/w), lo = 1 - s(1+w)  <=>  clip((s(1+w) - (1 - U))/w, 0, 1)
            lo = M(nt, 'MULTIPLY_ADD', s, -(1.0 + p['w']), 1.0)
            hi = M(nt, 'MULTIPLY_ADD', s, -(1.0 + p['w']), 1.0 + p['w'])
            return maprange(nt, U, lo, hi, 0.0, 1.0, 'LINEAR')
        a = p['c'] + 2 * p['w']
        lo = M(nt, 'MULTIPLY_ADD', s, -a, 1.0)
        hi = M(nt, 'MULTIPLY_ADD', s, -a, 1.0 + 2 * p['w'])
        st = maprange(nt, U, lo, hi, 0.0, 1.0, 'SMOOTHSTEP')
        if kind == 'moss':
            st = M(nt, 'MULTIPLY', st, shader_attr(nt, 'gs_gate'))
        return st


# ----------------------------------------------------------------------------------------------- scene setup
def setup_render(scene, a):
    scene.render.engine = 'CYCLES'
    cy = scene.cycles
    cy.device = 'GPU' if a.device == 'gpu' else 'CPU'
    cy.samples = a.samples
    cy.use_adaptive_sampling = False
    cy.seed = a.seed
    cy.use_animated_seed = False
    cy.use_denoising = True
    cy.denoiser = 'OPENIMAGEDENOISE'
    cy.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    cy.denoising_prefilter = 'ACCURATE'
    cy.denoising_quality = 'HIGH'
    cy.denoising_use_gpu = a.device == 'gpu'   # cpu: never touch a GPU, also not for OIDN
    cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces = 8, 4, 4
    cy.transmission_bounces, cy.volume_bounces, cy.transparent_max_bounces = 4, 0, 8
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    cy.sample_clamp_indirect = 10.0
    cy.blur_glossy = 0.5
    r = scene.render
    r.resolution_x = r.resolution_y = a.res
    r.resolution_percentage = 100
    r.film_transparent = False
    r.threads_mode = 'FIXED'
    r.threads = a.threads
    r.use_persistent_data = True
    r.compositor_device = 'CPU'
    r.compositor_precision = 'FULL'
    r.use_compositing = True
    scene.display_settings.display_device = 'sRGB'
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = a.look
    scene.view_settings.gamma = 1.0
    scene.frame_current = 1
    # make sure no GPU compute device is configured in (factory) preferences
    try:
        pr = bpy.context.preferences.addons['cycles'].preferences
        if a.device == 'gpu':                      # only the GPU(s) made visible by CUDA_VISIBLE_DEVICES, OptiX backend
            pr.compute_device_type = 'OPTIX'; pr.get_devices()
            for d in pr.devices: d.use = d.type == 'OPTIX'
            print('GPU devices:', [(d.name, d.type, d.use) for d in pr.devices], flush=True)
        else:
            pr.compute_device_type = 'NONE'
    except Exception as e:  # noqa
        print('prefs:', e)


def import_object(scene, a):
    d = os.path.join(a.gso_root, a.obj)
    bpy.ops.wm.obj_import(filepath=os.path.join(d, 'meshes', 'model.obj'), forward_axis='Y', up_axis='Z')
    objs = [o for o in scene.objects if o.type == 'MESH']
    if len(objs) > 1:
        with bpy.context.temp_override(active_object=objs[0], selected_editable_objects=objs):
            bpy.ops.object.join()
        objs = [o for o in scene.objects if o.type == 'MESH']
    ob = objs[0]
    me = ob.data
    me.transform(ob.matrix_world)
    ob.matrix_world = Matrix.Identity(4)
    V = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', V)
    V = V.reshape(-1, 3).astype(np.float64)
    lo, hi = V.min(0), V.max(0)
    sc = 1.0 / float((hi - lo).max())
    T = Matrix.Translation(Vector((-(lo[0] + hi[0]) / 2 * sc, -(lo[1] + hi[1]) / 2 * sc, -lo[2] * sc))) @ Matrix.Scale(sc, 4)
    me.transform(T)
    me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), bool))
    me.update()
    img = bpy.data.images.load(os.path.join(d, 'materials', 'textures', 'texture.png'))
    img.colorspace_settings.name = 'sRGB'
    me.materials.clear()
    norm = dict(scale=sc, src_bbox_min=lo.tolist(), src_bbox_max=hi.tolist(),
                bbox_dims=((hi - lo) * sc).tolist(), n_verts=len(me.vertices), n_faces=len(me.polygons))
    return ob, img, norm


def geometry_features(ob, radius=0.015):
    """Per-vertex convexity (pointiness-like, smoothed over ~radius), edge/cavity/up-facing factors in [0,1]."""
    me = ob.data
    n = len(me.vertices)
    V = np.empty(n * 3, np.float32); me.vertices.foreach_get('co', V); V = V.reshape(-1, 3).astype(np.float64)
    N = np.empty(n * 3, np.float32); me.vertex_normals.foreach_get('vector', N); N = N.reshape(-1, 3).astype(np.float64)
    E = np.empty(len(me.edges) * 2, np.int32); me.edges.foreach_get('vertices', E); E = E.reshape(-1, 2).astype(np.int64)
    d = V[E[:, 1]] - V[E[:, 0]]
    ln = np.linalg.norm(d, axis=1) + 1e-12
    ci = -(N[E[:, 0]] * d).sum(1) / ln
    cj = (N[E[:, 1]] * d).sum(1) / ln
    acc = np.zeros(n); cnt = np.zeros(n)
    np.add.at(acc, E[:, 0], ci); np.add.at(acc, E[:, 1], cj)
    np.add.at(cnt, E[:, 0], 1); np.add.at(cnt, E[:, 1], 1)
    cnt = np.maximum(cnt, 1)
    k = acc / cnt
    iters = int(np.clip(round((radius / ln.mean()) ** 2), 1, 60))
    for _ in range(iters):
        nb = np.zeros(n); np.add.at(nb, E[:, 0], k[E[:, 1]]); np.add.at(nb, E[:, 1], k[E[:, 0]])
        k = 0.5 * k + 0.5 * nb / cnt
    kn = np.clip(k / (np.percentile(np.abs(k), 97) + 1e-9), -1, 1)

    def sstep(x, a, b):
        t = np.clip((x - a) / (b - a), 0, 1)
        return t * t * (3 - 2 * t)
    # gs_up: moss preference (vertical walls 0.16, tops 1); gs_gate: 0 only on strongly downward-facing surfaces
    feats = dict(gs_edge=sstep(kn, 0.2, 0.8), gs_cav=sstep(-kn, 0.2, 0.8), gs_up=sstep(N[:, 2], -0.3, 0.9),
                 gs_gate=sstep(N[:, 2], -0.65, -0.35))
    for name, val in feats.items():
        at = me.attributes.new(name, 'FLOAT', 'POINT')
        at.data.foreach_set('value', val.astype(np.float32))
    return dict(curv_smooth_iters=iters, mean_edge_len=float(ln.mean()),
                frac_edge=float((feats['gs_edge'] > 0.5).mean()), frac_cav=float((feats['gs_cav'] > 0.5).mean()),
                frac_up=float((feats['gs_up'] > 0.5).mean()), frac_gate=float((feats['gs_gate'] > 0.5).mean()))


def burn_geometry_features(ob):
    """Extra per-vertex attributes for burn (only created when burn is rendered): gs_low = 1 - z / z_max (bottom of the
    object = 1; the object rests on z = 0), gs_down = smoothstep(.2, .8, -n_z) (downward-facing surfaces)."""
    me = ob.data
    n = len(me.vertices)
    V = np.empty(n * 3, np.float32); me.vertices.foreach_get('co', V); V = V.reshape(-1, 3).astype(np.float64)
    N = np.empty(n * 3, np.float32); me.vertex_normals.foreach_get('vector', N); N = N.reshape(-1, 3).astype(np.float64)
    x = np.clip((-N[:, 2] - 0.2) / 0.6, 0, 1)
    feats = dict(gs_low=np.clip(1.0 - V[:, 2] / max(float(V[:, 2].max()), 1e-6), 0, 1), gs_down=x * x * (3 - 2 * x))
    for name, val in feats.items():
        at = me.attributes.new(name, 'FLOAT', 'POINT')
        at.data.foreach_set('value', val.astype(np.float32))
    return dict(mean_low=float(feats['gs_low'].mean()), frac_down=float((feats['gs_down'] > 0.5).mean()))


def face_feature(ob):
    """gs_face (v2 sunbleach): smoothstep(-.2, .9, n . L) for the fixed object-space light direction FACE_DIR"""
    me = ob.data; n = len(me.vertices)
    N = np.empty(n * 3, np.float32); me.vertex_normals.foreach_get('vector', N); N = N.reshape(-1, 3).astype(np.float64)
    L_ = np.array(FACE_DIR, np.float64); L_ /= np.linalg.norm(L_)
    x = np.clip((N @ L_ + 0.2) / 1.1, 0, 1)
    at = me.attributes.new('gs_face', 'FLOAT', 'POINT'); at.data.foreach_set('value', (x * x * (3 - 2 * x)).astype(np.float32))


def sample_surface(ob, img, fields, nsamp, uv_name):
    """Area-uniform surface samples of every field component, evaluated with the same noise nodes (GN)."""
    me = ob.data
    area = sum(p.area for p in me.polygons)
    ng = bpy.data.node_groups.new('GS_sample', 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    gi, go = ng.nodes.new('NodeGroupInput'), ng.nodes.new('NodeGroupOutput')
    dist = ng.nodes.new('GeometryNodeDistributePointsOnFaces')
    dist.distribute_method = 'RANDOM'
    dist.inputs['Density'].default_value = nsamp / area
    dist.inputs['Seed'].default_value = 7
    L(ng, gi.outputs[0], dist.inputs['Mesh'])
    geo = dist.outputs['Points']
    pos = ng.nodes.new('GeometryNodeInputPosition').outputs[0]

    def store(geo, name, val, dtype='FLOAT'):
        st = ng.nodes.new('GeometryNodeStoreNamedAttribute')
        st.data_type = dtype
        st.domain = 'POINT'
        st.inputs['Name'].default_value = name
        L(ng, geo, st.inputs['Geometry'])
        L(ng, val, enabled(st.inputs, 'Value'))
        return st.outputs['Geometry']
    for k, (sc, de, ro) in FIELD_NOISE.items():
        geo = store(geo, k, noise(ng, pos, sc, de, ro, fields.offsets[k]))
    for k in (PAINT_COMPS if fields.paint else ()):
        geo = store(geo, k, fields.raw(ng, pos, k))
    for k in fields.ms_comps():
        geo = store(geo, k, fields.raw(ng, pos, k))
    uv = ng.nodes.new('GeometryNodeInputNamedAttribute')
    uv.data_type = 'FLOAT_VECTOR'
    uv.inputs['Name'].default_value = uv_name
    it = ng.nodes.new('GeometryNodeImageTexture')
    it.interpolation = 'Linear'
    it.inputs['Image'].default_value = img
    L(ng, enabled(uv.outputs, 'Attribute'), it.inputs['Vector'])
    geo = store(geo, 'gs_col', it.outputs['Color'], 'FLOAT_COLOR')
    p2v = ng.nodes.new('GeometryNodePointsToVertices')
    L(ng, geo, p2v.inputs['Points'])
    L(ng, p2v.outputs['Mesh'], go.inputs[0])
    mod = ob.modifiers.new('GS_sample', 'NODES')
    mod.node_group = ng
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    em = ev.to_mesh()
    n = len(em.vertices)
    smp = {}
    for k in fields.comps() + fields.attrs():
        arr = np.empty(n, np.float32); em.attributes[k].data.foreach_get('value', arr); smp[k] = arr.astype(np.float64)
    col = np.empty(n * 4, np.float32); em.attributes['gs_col'].data.foreach_get('color', col)
    smp['col'] = col.reshape(-1, 4)[:, :3].astype(np.float64)
    P = np.empty(n * 3, np.float32); em.vertices.foreach_get('co', P); smp['pos'] = P.reshape(-1, 3)
    ev.to_mesh_clear()
    ob.modifiers.remove(mod)
    bpy.data.node_groups.remove(ng)
    return smp


def noise_col(nt, vec, scale, detail, rough, offset):
    """FBM noise colour output (3 decorrelated channels in ~[0,1])."""
    return noise(nt, vec, scale, detail, rough, offset).node.outputs['Color']


def cmul(nt, col, f):
    """colour (socket or constant tuple) times scalar f (socket or float)."""
    n = nt.nodes.new('ShaderNodeVectorMath')
    n.operation = 'SCALE'
    setin(nt, n.inputs[0], tuple(float(x) for x in col) if isinstance(col, (tuple, list)) else col)
    setin(nt, n.inputs['Scale'], f)
    return n.outputs['Vector']


def voronoi_node(nt, vec, scale, feature, offset=(0.0, 0.0, 0.0)):
    n = nt.nodes.new('ShaderNodeTexVoronoi')
    n.voronoi_dimensions = '3D'
    n.feature = feature
    n.distance = 'EUCLIDEAN'
    n.inputs['Scale'].default_value = scale
    n.inputs['Detail'].default_value = 0.0
    n.inputs['Randomness'].default_value = 1.0
    L(nt, vadd(nt, vec, offset), n.inputs['Vector'])
    return n


def look_burn(nt, p, base, rough0, t, pos):
    """burn: original -> scorch (t1: warm brown multiply of the slightly desaturated base, texture still visible) ->
    browned (t2: dark brown, texture almost gone) -> charring (t3: blackish brown, rougher, crackle starts) ->
    char (t = 1: matte black char blocks, crack network bump)."""
    t1, t2, t3 = p['stops']
    scorch = vmul(nt, desat(nt, base, p['scorch_desat']), p['scorch_mult'])
    browned = vadd(nt, cmul(nt, scorch, p['browned_keep']), p['browned'])
    charring = vadd(nt, cmul(nt, scorch, p['charring_keep']), p['charring'])
    warp = cmul(nt, noise_col(nt, pos, 6.0, 2.0, 0.5, (3.0, 1.0, -2.0)), 0.03)       # crack lines meander
    vor = voronoi_node(nt, vadd(nt, pos, warp), p['crackle'][0], 'DISTANCE_TO_EDGE', (-7.0, 4.0, 1.0))
    crack = maprange(nt, vor.outputs['Distance'], 0.0, p['crackle'][1], 1.0, 0.0, 'SMOOTHSTEP')   # 1 on crack lines
    cv = maprange(nt, noise(nt, pos, p['char_var'][0], 4.0, 0.6, (4.0, 2.0, -6.0)), 0.3, 0.7,
                  p['char_var'][1], p['char_var'][2])
    char = cmul(nt, cmul(nt, p['char'], cv), M(nt, 'MULTIPLY_ADD', crack, p['crackle'][2] - 1.0, 1.0))
    r, sp, b = p['rough'], p['spec'], p['bump']
    fine = noise(nt, pos, 90.0, 4.0, 0.6, (5.0, 5.0, -1.0))
    h = M(nt, 'MULTIPLY', ramp_f(nt, t, [(0.0, 0.0), (t1, b[0]), (t2, b[1]), (t3, b[2]), (1.0, b[3])]),
          M(nt, 'MULTIPLY_ADD', fine, 0.35, M(nt, 'MULTIPLY', crack, -1.0)))
    return dict(albedo=ramp_c(nt, t, [(0.0, base), (t1, scorch), (t2, browned), (t3, charring), (1.0, char)]),
                rough=ramp_f(nt, t, [(0.0, rough0), (t1, r[0]), (t2, r[1]), (t3, r[2]), (1.0, r[3])]), metal=0.0,
                spec=ramp_f(nt, t, [(0.0, 0.5), (t1, sp[0]), (t2, sp[1]), (t3, sp[2]), (1.0, sp[3])]), height=h)


def look_frost(nt, p, base, rough0, t, pos):
    """frost: original -> haze (t1: translucent bluish-white veil, original visible) -> opaque white crystalline layer
    with sparkle (t2: rougher, crystal bump) -> thick white-blue frost (t = 1). Sparkle = a fraction of object-space
    crystal cells acting as tilted mirror facets (clear-coat lobe with a per-cell random normal)."""
    t1, t2 = p['stops']
    haze = mixc(nt, p['haze_cover'], desat(nt, base, p['haze_desat']), p['haze'])
    crystal = mixc(nt, p['crystal_cover'], base, p['crystal'])
    gv = maprange(nt, noise(nt, pos, p['grain_var'][0], 4.0, 0.6, (6.0, -2.0, 3.0)), 0.3, 0.7,
                  p['grain_var'][1], p['grain_var'][2])
    frost = cmul(nt, p['frost'], gv)
    r, sp, sh, b, k = p['rough'], p['spec'], p['sheen'], p['bump'], p['spark']
    grains = voronoi_node(nt, pos, p['grain'][0], 'F1', (2.0, -5.0, 8.0))
    mound = maprange(nt, grains.outputs['Distance'], 0.0, 0.6, 1.0, 0.0, 'SMOOTHSTEP')   # crystal grains
    h = M(nt, 'MULTIPLY', ramp_f(nt, t, [(0.0, 0.0), (t1, b[0]), (t2, b[1]), (1.0, b[2])]),
          M(nt, 'MULTIPLY_ADD', noise(nt, pos, p['grain'][1], 3.0, 0.6, (1.0, 8.0, -3.0)), 0.5, mound))
    sc, frac, tilt, crough, cior = p['sparkle']
    cells = voronoi_node(nt, pos, sc, 'F1', (-3.0, 6.0, 2.0))
    sep = nt.nodes.new('ShaderNodeSeparateColor')
    L(nt, cells.outputs['Color'], sep.inputs['Color'])
    glint = maprange(nt, sep.outputs['Red'], 1.0 - frac, 1.0 - frac + 0.002, 0.0, 1.0)
    tv = nt.nodes.new('ShaderNodeVectorMath')            # per-cell random facet tilt (2 c - 1) * tilt
    tv.operation = 'MULTIPLY_ADD'
    L(nt, cells.outputs['Color'], tv.inputs[0])
    tv.inputs[1].default_value = (2 * tilt,) * 3
    tv.inputs[2].default_value = (-tilt,) * 3
    coat_w = M(nt, 'MULTIPLY', glint, ramp_f(nt, t, [(0.0, 0.0), (t1, k[0]), (t2, k[1]), (1.0, k[2])]))
    return dict(albedo=ramp_c(nt, t, [(0.0, base), (t1, haze), (t2, crystal), (1.0, frost)]),
                rough=ramp_f(nt, t, [(0.0, rough0), (t1, r[0]), (t2, r[1]), (1.0, r[2])]), metal=0.0,
                spec=ramp_f(nt, t, [(0.0, 0.5), (t1, sp[0]), (t2, sp[1]), (1.0, sp[2])]), height=h,
                sheen=ramp_f(nt, t, [(0.0, 0.0), (t1, sh[0]), (t2, sh[1]), (1.0, sh[2])]),
                coat=(coat_w, tv.outputs['Vector'], crough, cior))


def look_patina(nt, p, base, rough0, t, pos):
    """patina: original -> warm bronze tarnish (t1: darker, metallic) -> dark brown tarnish (t2) -> blue-green
    verdigris crust (t = 1: matte teal, rough, bumpy). The crust forms in object-space patches over the tarnish during
    the last segment (c = 0 for t <= t2, 1 at t = 1 everywhere, non-decreasing in t)."""
    t1, t2 = p['stops']
    bronze = mixc(nt, p['bronze_cover'], cmul(nt, desat(nt, base, 0.5), p['bronze_keep']), p['bronze'])
    tv = maprange(nt, noise(nt, pos, p['tarnish_var'][0], 4.0, 0.6, (-2.0, 7.0, 3.0)), 0.3, 0.7,
                  p['tarnish_var'][1], p['tarnish_var'][2])
    pre = ramp_c(nt, t, [(0.0, base), (t1, bronze), (t2, cmul(nt, p['tarnish'], tv))])
    cs, dl = p['crust']
    d0 = M(nt, 'MULTIPLY_ADD', noise(nt, pos, cs, 5.0, 0.6, (8.0, -4.0, -9.0)), 2.5, -0.75, clamp=True)
    d = M(nt, 'MULTIPLY_ADD', d0, 1.0 - 2.0 * dl, dl)                    # crust onset threshold in [dl, 1 - dl]
    c = maprange(nt, seg(nt, t, t2, 1.0), M(nt, 'SUBTRACT', d, dl), M(nt, 'ADD', d, dl), 0.0, 1.0, 'SMOOTHSTEP')
    vd, vl = (tuple(float(x) for x in v) for v in p['verdigris'])
    vg = mixc(nt, maprange(nt, noise(nt, pos, p['vg_scale'][0], 3.0, 0.5, (1.0, -1.0, 6.0)), 0.35, 0.65,
                           p['vg_mix'][0], p['vg_mix'][1], 'SMOOTHSTEP'), vd, vl)
    vg = cmul(nt, vg, M(nt, 'MULTIPLY', maprange(nt, noise(nt, pos, p['vg_scale'][1], 4.0, 0.6, (-6.0, 2.0, 5.0)),
                                                 0.3, 0.7, p['vg_fine'][0], p['vg_fine'][1]),
                        M(nt, 'MULTIPLY_ADD', shader_attr(nt, 'gs_cav'), -p['vg_cav'], 1.0)))   # darker in recesses
    m, r, sp, b = p['metal'], p['rough'], p['spec'], p['bump']
    cn = noise(nt, pos, p['crust_noise'], 6.0, 0.65, (3.0, 3.0, 3.0))
    h = M(nt, 'MULTIPLY_ADD', ramp_f(nt, t, [(0.0, 0.0), (t1, b[0]), (t2, b[1])]), cn,
          M(nt, 'MULTIPLY', c, M(nt, 'MULTIPLY_ADD', cn, 0.5 * b[2], 0.5 * b[2])))
    return dict(albedo=mixc(nt, c, pre, vg),
                metal=lerp_f(nt, c, ramp_f(nt, t, [(0.0, 0.0), (t1, m[0]), (t2, m[1])]), m[2]),
                rough=lerp_f(nt, c, ramp_f(nt, t, [(0.0, rough0), (t1, r[0]), (t2, r[1])]), r[2]),
                spec=lerp_f(nt, c, ramp_f(nt, t, [(0.0, 0.5), (t1, sp[0]), (t2, sp[1])]), sp[2]), height=h)


def look_peel(nt, p, base, rough0, t, pos):
    """peel: original -> yellowed paint with a hairline crack network (t1) -> dulled paint, wide dark cracks, flake edges
    lifting, the first flakes gone (t2) -> most flakes gone, pale primer between the remaining cracked islands (t = 1).
    Flakes = object-space Voronoi cells; a cell is lost once the lost fraction f(t) passes the cell's random value, so the
    look is non-decreasing in t (t = 0: no crack, no lost cell, the original material)."""
    t1, t2 = p['stops']
    (am, ad), (dm, dd) = p['aged'], p['dull']
    paint = ramp_c(nt, t, [(0.0, base), (t1, vmul(nt, desat(nt, base, ad), am)), (t2, vmul(nt, desat(nt, base, dd), dm))])
    sc, off = p['cells']
    q = vadd(nt, pos, cmul(nt, noise_col(nt, pos, 5.0, 2.0, 0.5, (2.0, -6.0, 3.0)), 0.04))   # flake borders meander
    dist = voronoi_node(nt, q, sc, 'DISTANCE_TO_EDGE', off).outputs['Distance']
    rnd = nt.nodes.new('ShaderNodeSeparateColor')
    L(nt, voronoi_node(nt, q, sc, 'F1', off).outputs['Color'], rnd.inputs['Color'])
    r = rnd.outputs['Red']                                                        # per-flake random value in [0, 1]
    cw = ramp_f(nt, t, [(0.0, 0.0), (t1, p['crack_w'][0]), (t2, p['crack_w'][1]), (1.0, p['crack_w'][2])])
    on = seg(nt, t, 0.0, 0.5 * t1)                                                # 0 at t = 0: no crack on the original
    crack = M(nt, 'MULTIPLY', maprange(nt, dist, 0.0, M(nt, 'ADD', cw, 0.001), 1.0, 0.0, 'SMOOTHSTEP'), on)
    lift = M(nt, 'MULTIPLY', maprange(nt, dist, M(nt, 'ADD', cw, 0.001), M(nt, 'ADD', cw, 0.06), 1.0, 0.0), seg(nt, t, t1, t2))
    f = ramp_f(nt, t, [(0.0, 0.0), (t1, 0.0), (t2, p['lost'][0]), (1.0, p['lost'][1])])   # lost fraction of the flakes
    lost = maprange(nt, f, M(nt, 'ADD', r, 0.001), M(nt, 'ADD', r, 0.004), 0.0, 1.0)      # 1 once f > r (0 when f = 0)
    pv = maprange(nt, noise(nt, pos, p['primer_var'][0], 4.0, 0.6, (-3.0, 9.0, 1.0)), 0.3, 0.7,
                  p['primer_var'][1], p['primer_var'][2])
    albedo = mixc(nt, lost, mixc(nt, crack, paint, p['crack']), cmul(nt, p['primer'], pv))
    rr = p['rough']
    rough = lerp_f(nt, lost, ramp_f(nt, t, [(0.0, rough0), (t1, rr[0]), (t2, rr[1]), (1.0, rr[2])]), p['primer_rough'])
    b = p['bump']
    rel = M(nt, 'MULTIPLY_ADD', lift, p['lift'], M(nt, 'MULTIPLY_ADD', lost, -0.5, M(nt, 'MULTIPLY', crack, -1.0)))
    h = M(nt, 'MULTIPLY', ramp_f(nt, t, [(0.0, 0.0), (t1, b[0]), (t2, b[1]), (1.0, b[2])]), rel)
    return dict(albedo=albedo, rough=rough, metal=0.0, spec=lerp_f(nt, lost, 0.5, 0.4), height=h)


def look_wet(nt, p, base, rough0, t, pos):
    """wet: original -> damp (t1: darker, more saturated, still matte) -> wet film (t2: dark, glossy water film) ->
    soaked (t = 1: darkest, mirror-like film with beaded droplets). Wet darkening = albedo^g * k (light lost in the
    water-filled pores; also saturates the colours). The water film is a clear-coat lobe (IOR 1.33) over the bump."""
    t1, t2 = p['stops']
    (g1, k1), (g2, k2), (g3, k3) = p['dark']
    albedo = ramp_c(nt, t, [(0.0, base), (t1, cmul(nt, gamma(nt, base, g1), k1)), (t2, cmul(nt, gamma(nt, base, g2), k2)),
                            (1.0, cmul(nt, gamma(nt, base, g3), k3))])
    sc, rad = p['drops']
    cells = voronoi_node(nt, pos, sc, 'F1', (4.0, -7.0, 2.0))
    rv = nt.nodes.new('ShaderNodeSeparateColor')
    L(nt, cells.outputs['Color'], rv.inputs['Color'])
    grow = seg(nt, t, t2, 1.0)                                                    # beads appear after the film
    rb = M(nt, 'MULTIPLY', M(nt, 'MULTIPLY_ADD', rv.outputs['Green'], 0.6, 0.4), M(nt, 'MULTIPLY', grow, rad))  # bead radius
    bead = M(nt, 'MULTIPLY', maprange(nt, cells.outputs['Distance'], 0.0, M(nt, 'ADD', rb, 0.001), 1.0, 0.0, 'SMOOTHSTEP'), grow)
    r, sp, c, b = p['rough'], p['spec'], p['coat'], p['bump']
    h = M(nt, 'MULTIPLY', ramp_f(nt, t, [(0.0, 0.0), (t1, b[0]), (t2, b[1]), (1.0, b[2])]),
          M(nt, 'MULTIPLY_ADD', noise(nt, pos, 40.0, 2.0, 0.5, (1.0, 1.0, 9.0)), 0.15, bead))
    return dict(albedo=albedo, rough=ramp_f(nt, t, [(0.0, rough0), (t1, r[0]), (t2, r[1]), (1.0, r[2])]), metal=0.0,
                spec=ramp_f(nt, t, [(0.0, 0.5), (t1, sp[0]), (t2, sp[1]), (1.0, sp[2])]), height=h,
                coat=(ramp_f(nt, t, [(0.0, 0.0), (t1, c[0]), (t2, c[1]), (1.0, c[2])]), (0.0, 0.0, 0.0),
                      p['coat_rough'], p['coat_ior']))


def look_stone(nt, p, base, rough0, t, pos):
    """stone: original -> chalky mineral crust (t1: pale, desaturated, the pattern fading) -> sandstone (t2: beige-grey
    grain with a trace of the original pattern) -> grey granite (t = 1: darker speckled stone, crack lines, rough)."""
    t1, t2 = p['stops']
    chalk = mixc(nt, p['chalk_cover'], desat(nt, base, p['chalk_desat']), p['chalk'])
    gv = maprange(nt, noise(nt, pos, p['grain'][0], 4.0, 0.6, (7.0, 3.0, -5.0)), 0.3, 0.7, p['grain'][1], p['grain'][2])
    sand = mixc(nt, p['sand_keep'], cmul(nt, p['sand'], gv), desat(nt, base, 1.0))
    sk = maprange(nt, noise(nt, pos, p['speckle'][0], 2.0, 0.5, (-5.0, 2.0, 8.0)), 0.4, 0.6, p['speckle'][1], p['speckle'][2])
    cs, cwid, cdark = p['cracks']
    q = vadd(nt, pos, cmul(nt, noise_col(nt, pos, 4.0, 2.0, 0.5, (9.0, -1.0, 4.0)), 0.05))
    cl = maprange(nt, voronoi_node(nt, q, cs, 'DISTANCE_TO_EDGE', (-2.0, 5.0, 7.0)).outputs['Distance'], 0.0, cwid, 1.0, 0.0,
                  'SMOOTHSTEP')                                                   # 1 on crack lines
    granite = cmul(nt, cmul(nt, p['granite'], M(nt, 'MULTIPLY', sk, gv)), M(nt, 'MULTIPLY_ADD', cl, cdark - 1.0, 1.0))
    r, sp, b = p['rough'], p['spec'], p['bump']
    rel = M(nt, 'MULTIPLY_ADD', gv, 0.6, M(nt, 'MULTIPLY', M(nt, 'MULTIPLY', cl, seg(nt, t, t2, 1.0)), -1.0))
    h = M(nt, 'MULTIPLY', ramp_f(nt, t, [(0.0, 0.0), (t1, b[0]), (t2, b[1]), (1.0, b[2])]), rel)
    return dict(albedo=ramp_c(nt, t, [(0.0, base), (t1, chalk), (t2, sand), (1.0, granite)]),
                rough=ramp_f(nt, t, [(0.0, rough0), (t1, r[0]), (t2, r[1]), (1.0, r[2])]), metal=0.0,
                spec=ramp_f(nt, t, [(0.0, 0.5), (t1, sp[0]), (t2, sp[1]), (1.0, sp[2])]), height=h)


MS_LOOKS = dict(burn=look_burn, frost=look_frost, patina=look_patina, peel=look_peel, wet=look_wet, stone=look_stone)


# ---------------------------------------------------------------- GroupSlide-3D v2 looks (11-11)
def cellrand(nt, pos, scale, offset, ch='Red'):
    """object-space Voronoi F1: (distance to the cell point, one random value of the cell in [0, 1])"""
    v = voronoi_node(nt, pos, scale, 'F1', offset)
    sp = nt.nodes.new('ShaderNodeSeparateColor'); L(nt, v.outputs['Color'], sp.inputs['Color'])
    return v.outputs['Distance'], sp.outputs[ch], sp


def palette(nt, fac, cols):
    """piecewise-constant colour choice by fac in [0, 1] (Color Ramp, CONSTANT interpolation)"""
    cr = nt.nodes.new('ShaderNodeValToRGB'); cr.color_ramp.interpolation = 'CONSTANT'
    el = cr.color_ramp.elements
    while len(el) < len(cols): el.new(0.5)
    for i, c in enumerate(cols):
        el[i].position = i / len(cols); el[i].color = (*c, 1.0)
    setin(nt, cr.inputs['Fac'], fac)
    return cr.outputs['Color']


def appear(nt, t, r, lo=0.0, span=0.9, soft=0.06):
    """0 -> 1 once the local state passes the item's own threshold lo + span r (items pop in one by one, monotone in t)"""
    th = M(nt, 'MULTIPLY_ADD', r, span, lo)
    return maprange(nt, t, th, M(nt, 'ADD', th, soft), 0.0, 1.0)


def varied(nt, pos, col, var, off):
    return cmul(nt, col, maprange(nt, noise(nt, pos, var[0], 4.0, 0.6, off), 0.3, 0.7, var[1], var[2]))


def look_dust(nt, p, base, rough0, t, pos):
    """dust: a powdery grey-beige layer that thickens (mix weight t^0.8), matte, faint sheen"""
    c = M(nt, 'POWER', t, 0.8)
    layer = varied(nt, pos, p['color'], p['var'], (3.0, 1.0, -4.0))
    return dict(albedo=mixc(nt, c, base, layer), rough=lerp_f(nt, c, rough0, p['rough']), metal=0.0,
                spec=lerp_f(nt, c, 0.5, p['spec']), sheen=M(nt, 'MULTIPLY', c, p['sheen']),
                height=M(nt, 'MULTIPLY', c, noise(nt, pos, 200.0, 4.0, 0.6, (1.0, 7.0, 3.0))))


def look_soot(nt, p, base, rough0, t, pos):
    return look_dust(nt, p, base, rough0, t, pos)


def look_mud(nt, p, base, rough0, t, pos):
    """mud: wet dark glossy mud (t1) -> drying, lighter (t2) -> pale dry crust with a crack network (t = 1)"""
    t1, t2 = p['stops']
    cs, cw, cd = p['cracks']
    cl = maprange(nt, voronoi_node(nt, pos, cs, 'DISTANCE_TO_EDGE', (2.0, 6.0, -1.0)).outputs['Distance'], 0.0, cw, 1.0, 0.0, 'SMOOTHSTEP')
    crack = M(nt, 'MULTIPLY', cl, seg(nt, t, 0.8, 1.0))
    dry = cmul(nt, varied(nt, pos, p['dry'], (12.0, 0.85, 1.12), (5.0, -2.0, 1.0)), M(nt, 'MULTIPLY_ADD', crack, cd - 1.0, 1.0))
    r, c, b = p['rough'], p['coat'], p['bump']
    lumps = noise(nt, pos, 14.0, 4.0, 0.6, (-3.0, 4.0, 8.0))
    h = M(nt, 'MULTIPLY', ramp_f(nt, t, [(0.0, 0.0), (t1, b[0]), (t2, b[1]), (1.0, b[2])]), M(nt, 'MULTIPLY_ADD', crack, -1.0, lumps))
    return dict(albedo=ramp_c(nt, t, [(0.0, base), (t1, p['wet']), (t2, p['drying']), (1.0, dry)]),
                rough=ramp_f(nt, t, [(0.0, rough0), (t1, r[0]), (t2, r[1]), (1.0, r[2])]), metal=0.0,
                spec=ramp_f(nt, t, [(0.0, 0.5), (t1, 0.6), (1.0, 0.3)]), height=h,
                coat=(ramp_f(nt, t, [(0.0, 0.0), (t1, c[0]), (t2, c[1]), (1.0, c[2])]), (0.0, 0.0, 0.0), 0.05, 1.33))


def look_ivy(nt, p, base, rough0, t, pos):
    """ivy: leaves (object-space Voronoi cells, one green per leaf) appear one by one as the state passes their threshold"""
    d, r, sp = cellrand(nt, pos, p['cells'], (4.0, -3.0, 9.0))
    leaf = maprange(nt, d, p['leaf'][1], p['leaf'][0], 1.0, 0.0, 'SMOOTHSTEP')
    vis = M(nt, 'MULTIPLY', leaf, appear(nt, t, r))
    green = mixc(nt, sp.outputs['Green'], p['green'][0], p['green'][1])
    dome = maprange(nt, d, 0.0, p['leaf'][0], 1.0, 0.0)
    return dict(albedo=mixc(nt, vis, base, green), rough=lerp_f(nt, vis, rough0, p['rough']), metal=0.0,
                spec=lerp_f(nt, vis, 0.5, 0.5), sheen=M(nt, 'MULTIPLY', vis, p['sheen']), height=M(nt, 'MULTIPLY', vis, dome))


def look_mold(nt, p, base, rough0, t, pos):
    """mold: brownish discolouration (t1) -> dark rot spots (t2) -> fuzzy white-green mold (t = 1)"""
    t1, t2 = p['stops']
    disc = vmul(nt, desat(nt, base, 0.2), p['discolor'])
    rot = varied(nt, pos, p['rot'], (20.0, 0.7, 1.3), (6.0, 2.0, -5.0))
    mold = mixc(nt, maprange(nt, noise(nt, pos, 25.0, 4.0, 0.6, (1.0, -8.0, 2.0)), 0.4, 0.6, 0.0, 1.0, 'SMOOTHSTEP'), p['mold'][0], p['mold'][1])
    r, sh, b = p['rough'], p['sheen'], p['bump']
    fuzz = noise(nt, pos, 250.0, 6.0, 0.7, (3.0, 3.0, 9.0))
    return dict(albedo=ramp_c(nt, t, [(0.0, base), (t1, disc), (t2, rot), (1.0, mold)]),
                rough=ramp_f(nt, t, [(0.0, rough0), (t1, r[0]), (t2, r[1]), (1.0, r[2])]), metal=0.0,
                spec=ramp_f(nt, t, [(0.0, 0.5), (t2, 0.35), (1.0, 0.2)]),
                sheen=ramp_f(nt, t, [(0.0, 0.0), (t1, sh[0]), (t2, sh[1]), (1.0, sh[2])]),
                height=M(nt, 'MULTIPLY', ramp_f(nt, t, [(0.0, 0.0), (t1, b[0]), (t2, b[1]), (1.0, b[2])]), fuzz))


def look_heat(nt, p, base, rough0, t, pos):
    """heat: oxide / temper tint (t1) -> dull red glow (t2) -> bright orange-yellow glow (t = 1), emissive"""
    t1, t2 = p['stops']
    oxide = mixc(nt, 0.6, desat(nt, base, 0.5), p['oxide'])
    m, r = p['metal'], p['rough']
    return dict(albedo=ramp_c(nt, t, [(0.0, base), (t1, oxide), (t2, p['glow_albedo']), (1.0, p['glow_albedo'])]),
                rough=ramp_f(nt, t, [(0.0, rough0), (t1, r[0]), (t2, r[1]), (1.0, r[2])]),
                metal=ramp_f(nt, t, [(0.0, 0.0), (t1, m[0]), (t2, m[1]), (1.0, m[2])]),
                spec=ramp_f(nt, t, [(0.0, 0.5), (t1, 0.6), (1.0, 0.4)]),
                height=M(nt, 'MULTIPLY', seg(nt, t, t1, 1.0), noise(nt, pos, 60.0, 3.0, 0.6, (2.0, 9.0, -7.0))),
                emission=(ramp_c(nt, t, [(0.0, p['glow'][0]), (t2, p['glow'][0]), (1.0, p['glow'][1])]),
                          M(nt, 'MULTIPLY', ramp_f(nt, t, [(0.0, 0.0), (t1, 0.0), (t2, p['strength'][0]), (1.0, p['strength'][1])]),
                            maprange(nt, noise(nt, pos, 7.0, 3.0, 0.55, (4.0, -2.0, 6.0)), 0.3, 0.7, 0.55, 1.3))))   # hot spots


def look_coat(nt, p, base, rough0, t, pos):
    """choco / honey: a glossy liquid coat poured from the top (sharp front), thickness lumps, clear-coat gloss"""
    c = maprange(nt, t, 0.0, 1.0, 0.0, 1.0, 'SMOOTHSTEP')
    layer = varied(nt, pos, p['color'], p['var'], (-6.0, 2.0, 5.0))
    if p['base_keep'] > 0: layer = mixc(nt, p['base_keep'], layer, base)        # translucent: some of the surface shows
    cw, cr, ci = p['coat']
    h = M(nt, 'MULTIPLY', c, M(nt, 'MULTIPLY_ADD', noise(nt, pos, p['lumps'], 2.0, 0.5, (7.0, -1.0, 3.0)), 0.6, 0.4))
    return dict(albedo=mixc(nt, c, base, layer), rough=lerp_f(nt, c, rough0, p['rough']), metal=0.0,
                spec=lerp_f(nt, c, 0.5, p['spec']), height=h, coat=(M(nt, 'MULTIPLY', c, cw), (0.0, 0.0, 0.0), cr, ci))


look_choco = look_honey = look_coat


def look_polka(nt, p, base, rough0, t, pos):
    """polka: round red dots (one per Voronoi cell) appear one by one as the state passes each dot's threshold"""
    d, r, _ = cellrand(nt, pos, p['cells'], (9.0, 4.0, -2.0))
    dot = maprange(nt, d, p['radius'][1], p['radius'][0], 1.0, 0.0, 'SMOOTHSTEP')
    vis = M(nt, 'MULTIPLY', dot, appear(nt, t, r))
    return dict(albedo=mixc(nt, vis, base, p['color']), rough=lerp_f(nt, vis, rough0, p['rough']), metal=0.0,
                spec=lerp_f(nt, vis, 0.5, p['spec']), height=M(nt, 'MULTIPLY', vis, 0.3))


def look_salt(nt, p, base, rough0, t, pos):
    """salt: white crystalline crust (faceted Voronoi mounds) growing in from the edges"""
    c = maprange(nt, t, 0.0, 1.0, 0.0, 1.0, 'SMOOTHSTEP')
    d, r, _ = cellrand(nt, pos, p['cells'], (-4.0, 8.0, 1.0))
    layer = cmul(nt, p['color'], M(nt, 'MULTIPLY_ADD', r, 0.2, 0.85))
    return dict(albedo=mixc(nt, c, base, layer), rough=lerp_f(nt, c, rough0, p['rough']), metal=0.0,
                spec=lerp_f(nt, c, 0.5, p['spec']), height=M(nt, 'MULTIPLY', c, maprange(nt, d, 0.0, 0.5, 1.0, 0.0, 'SMOOTHSTEP')))


def look_snow(nt, p, base, rough0, t, pos):
    """snow: a patchy light dusting (t1) -> a thick soft white cover (t = 1)"""
    t1, = p['stops']
    patchy = maprange(nt, noise(nt, pos, 30.0, 4.0, 0.6, (5.0, 5.0, -8.0)), 0.35, 0.65, 0.25, 0.85)
    dusting = mixc(nt, patchy, base, p['white'])
    r, sh, b = p['rough'], p['sheen'], p['bump']
    lumps = M(nt, 'MULTIPLY_ADD', noise(nt, pos, 6.0, 2.0, 0.5, (2.0, -4.0, 6.0)), 0.7, M(nt, 'MULTIPLY', noise(nt, pos, 150.0, 4.0, 0.6, (8.0, 1.0, 1.0)), 0.3))
    return dict(albedo=ramp_c(nt, t, [(0.0, base), (t1, dusting), (1.0, p['white'])]),
                rough=ramp_f(nt, t, [(0.0, rough0), (t1, r[0]), (1.0, r[1])]), metal=0.0,
                spec=ramp_f(nt, t, [(0.0, 0.5), (1.0, 0.35)]), sheen=ramp_f(nt, t, [(0.0, 0.0), (t1, sh[0]), (1.0, sh[1])]),
                height=M(nt, 'MULTIPLY', ramp_f(nt, t, [(0.0, 0.0), (t1, b[0]), (1.0, b[1])]), lumps))


def look_flowers(nt, p, base, rough0, t, pos):
    """flowers: a green leafy carpet spreads first, then blossoms (one colour per cell) open one by one"""
    leafc = seg(nt, t, 0.0, 0.5)
    leaf = varied(nt, pos, p['leaf'], (30.0, 0.7, 1.3), (1.0, 9.0, -2.0))
    d, r, sp = cellrand(nt, pos, p['cells'], (3.0, -7.0, 5.0))
    pet = palette(nt, sp.outputs['Green'], p['petals'])
    bl = M(nt, 'MULTIPLY', maprange(nt, d, p['radius'][1], p['radius'][0], 1.0, 0.0, 'SMOOTHSTEP'), appear(nt, t, r, lo=0.3, span=0.6))
    pet = mixc(nt, maprange(nt, d, 0.06, 0.09, 1.0, 0.0), pet, p['center'])
    alb = mixc(nt, bl, mixc(nt, leafc, base, leaf), pet)
    h = M(nt, 'MULTIPLY_ADD', bl, 0.6, M(nt, 'MULTIPLY', leafc, M(nt, 'MULTIPLY', noise(nt, pos, 40.0, 4.0, 0.6, (6.0, 6.0, 1.0)), 0.5)))
    return dict(albedo=alb, rough=lerp_f(nt, leafc, rough0, p['rough']), metal=0.0, spec=lerp_f(nt, leafc, 0.5, 0.45),
                sheen=M(nt, 'MULTIPLY', leafc, 0.3), height=h)


def look_sunbleach(nt, p, base, rough0, t, pos):
    """sunbleach: colours drain and lighten on the lit side (t1) -> washed-out chalky pale (t = 1)"""
    t1, = p['stops']
    faded = cmul(nt, desat(nt, base, 0.6), 1.15)
    pale = mixc(nt, 0.55, desat(nt, base, 0.95), p['pale'])
    r = p['rough']
    return dict(albedo=ramp_c(nt, t, [(0.0, base), (t1, faded), (1.0, pale)]),
                rough=ramp_f(nt, t, [(0.0, rough0), (t1, M(nt, 'ADD', rough0, r[0]) if not isconst(rough0) else rough0 + r[0]), (1.0, r[1])]),
                metal=0.0, spec=ramp_f(nt, t, [(0.0, 0.5), (1.0, 0.3)]), height=M(nt, 'MULTIPLY', t, 0.0))


def look_graffiti(nt, p, base, rough0, t, pos):
    """graffiti: large spray-paint patches (palette colour per cell, ragged edge, dark outline) appear one by one"""
    q = vadd(nt, pos, cmul(nt, noise_col(nt, pos, 8.0, 3.0, 0.6, (4.0, 1.0, -6.0)), 0.06))
    d, r, sp = cellrand(nt, q, p['cells'], (8.0, -5.0, 2.0))
    pal = palette(nt, sp.outputs['Green'], p['palette'])
    patch = maprange(nt, d, 0.44, 0.54, 1.0, 0.0, 'SMOOTHSTEP')
    edge = M(nt, 'MULTIPLY', maprange(nt, d, 0.47, 0.51, 0.0, 1.0), maprange(nt, d, 0.51, 0.56, 1.0, 0.0))
    vis = appear(nt, t, r)
    alb = mixc(nt, M(nt, 'MULTIPLY', M(nt, 'MAXIMUM', patch, edge), vis), base, mixc(nt, edge, pal, (0.02, 0.02, 0.02)))
    cov = M(nt, 'MULTIPLY', M(nt, 'MAXIMUM', patch, edge), vis)
    return dict(albedo=alb, rough=lerp_f(nt, cov, rough0, p['rough']), metal=0.0, spec=lerp_f(nt, cov, 0.5, p['spec']),
                height=M(nt, 'MULTIPLY', cov, 0.2))


MS_LOOKS.update(dust=look_dust, mud=look_mud, ivy=look_ivy, mold=look_mold, heat=look_heat, choco=look_choco, polka=look_polka,
                salt=look_salt, snow=look_snow, soot=look_soot, flowers=look_flowers, sunbleach=look_sunbleach,
                graffiti=look_graffiti, honey=look_honey)


def uniform_look(nt, edit, p, base, rough0, s, pos, bsdf):
    """v2 uniform families (state = s): wood / marble patterned materials, neon emission (albedo, rough, spec, height)"""
    if edit == 'wood':
        wv = nt.nodes.new('ShaderNodeTexWave'); wv.wave_type = 'RINGS'; wv.rings_direction = 'Z'
        wv.inputs['Scale'].default_value = p['scale']; wv.inputs['Distortion'].default_value = p['distortion']
        wv.inputs['Detail'].default_value = 2.0
        L(nt, vadd(nt, pos, cmul(nt, noise_col(nt, vmul(nt, pos, (1.0, 1.0, 0.12)), 3.0, 3.0, 0.5, (1.0, 2.0, 3.0)), 0.25)), wv.inputs['Vector'])
        streak = noise(nt, vmul(nt, pos, (6.0, 6.0, 0.4)), 4.0, 6.0, 0.6, (-2.0, 5.0, 1.0))
        grain = M(nt, 'MULTIPLY', maprange(nt, wv.outputs['Fac'], 0.25, 0.75, 0.0, 1.0, 'SMOOTHSTEP'), maprange(nt, streak, 0.3, 0.7, 0.6, 1.0))
        wood = mixc(nt, grain, p['dark'], p['light'])
        return dict(albedo=mixc_perc(nt, s, base, wood), rough=lerp_f(nt, s, rough0, p['rough']), spec=lerp_f(nt, s, 0.5, 0.4),
                    height=M(nt, 'MULTIPLY', s, M(nt, 'MULTIPLY', grain, 0.6)))
    if edit == 'marble':
        nz = noise(nt, pos, p['scale'], 8.0, 0.65, (2.0, 2.0, 2.0))
        vein = maprange(nt, M(nt, 'ABSOLUTE', M(nt, 'SUBTRACT', nz, 0.5)), 0.0, 0.03, 1.0, 0.0, 'SMOOTHSTEP')
        marble = mixc(nt, M(nt, 'MULTIPLY', vein, 0.8), p['white'], p['vein'])
        return dict(albedo=mixc_perc(nt, s, base, marble), rough=lerp_f(nt, s, rough0, p['rough']), spec=lerp_f(nt, s, 0.5, p['spec']),
                    height=M(nt, 'MULTIPLY', s, 0.0))
    # neon: albedo -> pink, emission strength ~ s^1.5
    setin(nt, bsdf.inputs['Emission Color'], (*p['color'], 1.0))
    setin(nt, bsdf.inputs['Emission Strength'], M(nt, 'MULTIPLY', M(nt, 'POWER', s, 1.5), p['strength']))
    return dict(albedo=mixc_perc(nt, s, base, p['albedo']), rough=lerp_f(nt, s, rough0, p['rough']), spec=lerp_f(nt, s, 0.5, 0.5),
                height=M(nt, 'MULTIPLY', s, 0.0))


def build_material(edit, img, uv_name, fields, rough0, lum_mean):
    mat = bpy.data.materials.new(f'GS_{edit}')
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    L(nt, bsdf.outputs[0], out.inputs['Surface'])
    tc = nt.nodes.new('ShaderNodeTexCoord')
    pos = tc.outputs['Object']
    uvn = nt.nodes.new('ShaderNodeUVMap'); uvn.uv_map = uv_name
    tex = nt.nodes.new('ShaderNodeTexImage'); tex.image = img; tex.interpolation = 'Linear'
    L(nt, uvn.outputs['UV'], tex.inputs['Vector'])
    base = tex.outputs['Color']
    sv = nt.nodes.new('ShaderNodeValue'); sv.name = sv.label = 'GS_STRENGTH'; sv.outputs[0].default_value = 0.0
    s = sv.outputs[0]
    bsdf.inputs['Specular IOR Level'].default_value = 0.5
    albedo, rough, metal, state = base, rough0, 0.0, s
    p = EDIT_PARAMS[edit]
    if edit in ('gold', 'chrome', 'copper'):   # chrome / copper (v2): the gold recipe with their own F0 / roughness
        # albedo: perceptual mix; metallic/roughness: ease-out 1-(1-s)^2 (a small diffuse residue kills the metal look,
        # so a linear schedule only looks metallic for s > ~0.9)
        albedo = mixc_perc(nt, s, base, p['color'])
        ease = M(nt, 'SUBTRACT', 1.0, M(nt, 'POWER', M(nt, 'SUBTRACT', 1.0, s), 2.0))
        L(nt, mixc(nt, ease, (1.0, 1.0, 1.0), p['edge_tint']), bsdf.inputs['Specular Tint'])
        metal = ease
        rough = M(nt, 'MULTIPLY_ADD', ease, p['roughness'] - rough0, rough0)
    elif edit in ('blue', 'red'):              # red (v2): the blue recipe with its own hue
        lum = nt.nodes.new('ShaderNodeRGBToBW'); L(nt, base, lum.inputs[0])
        r = M(nt, 'MAXIMUM', M(nt, 'DIVIDE', lum.outputs[0], lum_mean), 0.02)
        rv = M(nt, 'MULTIPLY', M(nt, 'POWER', r, p['gamma']), p['val'])
        cc = nt.nodes.new('ShaderNodeCombineColor'); cc.mode = 'HSV'
        cc.inputs[0].default_value = p['hue']
        L(nt, M(nt, 'MULTIPLY', M(nt, 'MINIMUM', M(nt, 'POWER', rv, -p['sat_falloff']), 1.0), p['sat']), cc.inputs[1])
        L(nt, M(nt, 'MINIMUM', rv, 1.0), cc.inputs[2])
        albedo = mixc_perc(nt, s, base, cc.outputs[0])
    elif edit == 'aged':
        state = dither(nt, pos, fields.sh_state(nt, pos, s, 'aged'), p['dither'])
        gray = nt.nodes.new('ShaderNodeRGBToBW'); L(nt, base, gray.inputs[0])
        based = mixc(nt, M(nt, 'MULTIPLY', s, p['desat']), base, gray.outputs[0])        # mild global desaturation
        based = scale_color(nt, based, M(nt, 'MULTIPLY_ADD', s, -p['darken'], 1.0))
        ncol = noise(nt, pos, 32.0, 8.0, 0.62, (11.0, 3.0, 7.0))     # fine rust colour variation
        ncol2 = noise(nt, pos, 7.0, 4.0, 0.55, (3.0, -6.0, 2.0))     # mid-scale orange blooms
        streak = noise(nt, vmul(nt, pos, (1.0, 1.0, 0.22)), 7.0, 5.0, 0.6, (-5.0, 8.0, 2.0))  # gravity streaks (grime)
        nop = noise(nt, pos, 18.0, 6.0, 0.6, (9.0, 9.0, -4.0))       # layer opacity variation
        rust = mixc(nt, maprange(nt, ncol, 0.36, 0.64, 0, 1, 'SMOOTHSTEP'), p['rust_dark'], p['rust_mid'])
        rust = mixc(nt, maprange(nt, ncol2, 0.5, 0.7, 0, 0.9, 'SMOOTHSTEP'), rust, p['rust_orange'])
        gz = M(nt, 'MAXIMUM', maprange(nt, streak, 0.47, 0.62, 0, 0.9, 'SMOOTHSTEP'),
               M(nt, 'MULTIPLY', shader_attr(nt, 'gs_cav'), 0.9))
        rust = mixc(nt, gz, rust, p['grime'])
        opa = maprange(nt, nop, 0.4, 0.6, p['opacity'][0], p['opacity'][1], 'SMOOTHSTEP')
        albedo = mixc(nt, M(nt, 'MULTIPLY', state, opa), based, rust)
        rough = M(nt, 'MULTIPLY_ADD', state, p['roughness'] - rough0, rough0)
        nb = noise(nt, pos, 120.0, 8.0, 0.65, (1.0, 2.0, 3.0))
        vor = nt.nodes.new('ShaderNodeTexVoronoi'); vor.feature = 'F1'; vor.distance = 'EUCLIDEAN'
        vor.inputs['Scale'].default_value = 40.0; L(nt, pos, vor.inputs['Vector'])
        pits = maprange(nt, vor.outputs['Distance'], 0.0, 0.35, 0.0, 1.0, 'SMOOTHSTEP')
        h = M(nt, 'MULTIPLY', state, M(nt, 'MULTIPLY_ADD', nb, 0.6, M(nt, 'MULTIPLY', pits, 0.4)))
        bump = nt.nodes.new('ShaderNodeBump'); bump.inputs['Distance'].default_value = p['bump_dist']
        bump.inputs['Strength'].default_value = 1.0
        L(nt, h, bump.inputs['Height']); L(nt, bump.outputs['Normal'], bsdf.inputs['Normal'])
    elif edit == 'moss':
        state = dither(nt, pos, fields.sh_state(nt, pos, s, 'moss'), p['dither'])
        nbig = noise(nt, pos, 5.0, 3.0, 0.5, (4.0, -9.0, 1.0))       # large-scale dark/light patches
        ncol = noise(nt, pos, 28.0, 6.0, 0.6, (1.0, 6.0, -2.0))      # fine colour variation
        ntip = noise(nt, pos, 60.0, 4.0, 0.6, (7.0, 7.0, -3.0))      # yellowish tips
        moss = mixc(nt, maprange(nt, nbig, 0.38, 0.62, 0, 1, 'SMOOTHSTEP'), p['moss_dark'], p['moss_light'])
        moss = scale_color(nt, moss, maprange(nt, ncol, 0.3, 0.7, 0.6, 1.25, 'LINEAR'))
        moss = mixc(nt, maprange(nt, ntip, 0.56, 0.74, 0, 0.55, 'SMOOTHSTEP'), moss, p['moss_tip'])
        moss = mixc(nt, M(nt, 'MULTIPLY', shader_attr(nt, 'gs_cav'), 0.6), moss, p['moss_dark'])  # darker in crevices
        albedo = mixc(nt, state, base, moss)
        rough = M(nt, 'MULTIPLY_ADD', state, p['roughness'] - rough0, rough0)
        L(nt, M(nt, 'MULTIPLY', state, p['sheen']), bsdf.inputs['Sheen Weight'])
        bsdf.inputs['Sheen Tint'].default_value = (0.55, 0.75, 0.35, 1.0)
        bsdf.inputs['Sheen Roughness'].default_value = 0.6
        # specular level 0.5 (base) -> 0.4*noise inside moss
        L(nt, M(nt, 'MULTIPLY_ADD', state, M(nt, 'MULTIPLY_ADD', ncol, 0.4, -0.5), 0.5), bsdf.inputs['Specular IOR Level'])
        nf = noise(nt, pos, 300.0, 6.0, 0.7, (2.0, 5.0, 9.0))
        ncl = noise(nt, pos, 45.0, 4.0, 0.6, (8.0, 1.0, 6.0))
        h = M(nt, 'MULTIPLY', state, M(nt, 'MULTIPLY_ADD', nf, 0.5, M(nt, 'MULTIPLY_ADD', ncl, 0.35, 0.15)))
        bump = nt.nodes.new('ShaderNodeBump'); bump.inputs['Distance'].default_value = p['bump_dist']
        bump.inputs['Strength'].default_value = 1.0
        L(nt, h, bump.inputs['Height']); L(nt, bump.outputs['Normal'], bsdf.inputs['Normal'])
    elif edit == 'paint':
        # glossy white paint splatter; state = coverage of the equalised splat field (crisp edge w, no dithering)
        U = fields.sh_U(nt, pos, 'paint')
        state = fields.sh_state(nt, pos, s, 'paint', U=U)
        e = M(nt, 'SUBTRACT', U, M(nt, 'MULTIPLY_ADD', s, -(p['c'] + 2 * p['w']), 1.0 + p['w']))  # U - t(s): >0 inside
        tone = maprange(nt, noise(nt, pos, p['tone_scale'], 2.0, 0.5, (5.0, -3.0, 8.0)), 0.35, 0.65, 0.0, 1.0,
                        'SMOOTHSTEP')                                    # slight tone / gloss variation of the paint
        albedo = mixc(nt, state, base, mixc(nt, tone, p['albedo'][0], p['albedo'][1]))
        rp = M(nt, 'MULTIPLY_ADD', tone, p['roughness'][1] - p['roughness'][0], p['roughness'][0])
        rough = M(nt, 'MULTIPLY_ADD', state, M(nt, 'SUBTRACT', rp, rough0), rough0)
        # paint thickness h(e): 0 outside, rises across the edge band to a raised rim, settles to a plateau inside,
        # + faint orange peel. h = 0 everywhere at s = 0 (e <= -w), so s = 0 renders equal the base material.
        w, (wr, rim) = p['w'], p['rim']
        ramp = maprange(nt, e, -w, w + wr, 0.0, 1.0, 'SMOOTHSTEP')
        fall = maprange(nt, e, w + wr, w + 3 * wr, rim, 0.0, 'SMOOTHSTEP')
        h = M(nt, 'MULTIPLY', ramp, M(nt, 'ADD', fall, 1.0))
        peel = noise(nt, pos, p['peel'][0], 3.0, 0.5, (2.0, -7.0, 4.0))
        h = M(nt, 'MULTIPLY_ADD', M(nt, 'MULTIPLY', peel, p['peel'][1]), state, h)
        bump = nt.nodes.new('ShaderNodeBump'); bump.inputs['Distance'].default_value = p['bump_dist']
        bump.inputs['Strength'].default_value = 1.0
        L(nt, h, bump.inputs['Height']); L(nt, bump.outputs['Normal'], bsdf.inputs['Normal'])
    elif edit in ('wood', 'marble', 'neon'):
        lk = uniform_look(nt, edit, p, base, rough0, s, pos, bsdf)
        albedo, rough = lk['albedo'], lk['rough']
        setin(nt, bsdf.inputs['Specular IOR Level'], lk['spec'])
        bump = nt.nodes.new('ShaderNodeBump'); bump.inputs['Distance'].default_value = p.get('bump_dist', 0.002)
        bump.inputs['Strength'].default_value = 1.0
        L(nt, lk['height'], bump.inputs['Height']); L(nt, bump.outputs['Normal'], bsdf.inputs['Normal'])
    elif edit in MS_EDITS:
        # continuous state t = clip((s(1+w) - (1 - U))/w, 0, 1); every BSDF input is a multi-stop ramp over t whose
        # t = 0 value is the original material (s = 0 renders equal the base material)
        state = fields.sh_state(nt, pos, s, edit)
        lk = MS_LOOKS[edit](nt, p, base, rough0, state, pos)
        albedo, rough, metal = lk['albedo'], lk['rough'], lk['metal']
        setin(nt, bsdf.inputs['Specular IOR Level'], lk['spec'])
        bump = nt.nodes.new('ShaderNodeBump'); bump.inputs['Distance'].default_value = p['bump_dist']
        bump.inputs['Strength'].default_value = 1.0
        L(nt, lk['height'], bump.inputs['Height']); L(nt, bump.outputs['Normal'], bsdf.inputs['Normal'])
        if 'sheen' in lk:
            setin(nt, bsdf.inputs['Sheen Weight'], lk['sheen'])
        if 'emission' in lk:   # v2 heat: glowing stages
            ec, es = lk['emission']
            setin(nt, bsdf.inputs['Emission Color'], ec); setin(nt, bsdf.inputs['Emission Strength'], es)
        if 'coat' in lk:   # glint facets: clear-coat lobe with a per-cell tilted normal
            cw, tilt, crough, cior = lk['coat']
            setin(nt, bsdf.inputs['Coat Weight'], cw)
            bsdf.inputs['Coat Roughness'].default_value = crough
            bsdf.inputs['Coat IOR'].default_value = cior
            cn = nt.nodes.new('ShaderNodeVectorMath'); cn.operation = 'NORMALIZE'
            L(nt, vadd(nt, bump.outputs['Normal'], tilt), cn.inputs[0])
            L(nt, cn.outputs['Vector'], bsdf.inputs['Coat Normal'])
    setin(nt, bsdf.inputs['Base Color'], albedo)
    setin(nt, bsdf.inputs['Roughness'], rough)
    setin(nt, bsdf.inputs['Metallic'], metal)
    # AOVs: local edit state, coverage mask, object-space position (p+1)/2
    for name, val, kind in (('state', state, 'Value'), ('mask', 1.0, 'Value'), ('pos', None, 'Color')):
        a = nt.nodes.new('ShaderNodeOutputAOV')
        a.aov_name = name
        if name == 'pos':
            v = nt.nodes.new('ShaderNodeVectorMath'); v.operation = 'MULTIPLY_ADD'
            L(nt, pos, v.inputs[0]); v.inputs[1].default_value = (0.5, 0.5, 0.5); v.inputs[2].default_value = (0.5, 0.5, 0.5)
            L(nt, v.outputs[0], a.inputs['Color'])
        else:
            setin(nt, a.inputs['Value'], val)
    return mat, sv


def setup_world(scene, hdri_path, rot_z, strength=1.0):
    w = bpy.data.worlds.new('GS_world')
    scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputWorld')
    bg = nt.nodes.new('ShaderNodeBackground'); bg.inputs['Strength'].default_value = strength
    env = nt.nodes.new('ShaderNodeTexEnvironment')
    env.image = bpy.data.images.load(hdri_path)
    env.interpolation = 'Linear'
    tc = nt.nodes.new('ShaderNodeTexCoord')
    mp = nt.nodes.new('ShaderNodeMapping'); mp.inputs['Rotation'].default_value = (0.0, 0.0, rot_z)
    L(nt, tc.outputs['Generated'], mp.inputs['Vector']); L(nt, mp.outputs['Vector'], env.inputs['Vector'])
    L(nt, env.outputs['Color'], bg.inputs['Color']); L(nt, bg.outputs[0], out.inputs['Surface'])
    w.cycles.sampling_method = 'AUTOMATIC'
    im = env.image
    px = np.empty(im.size[0] * im.size[1] * 4, np.float32)
    im.pixels.foreach_get(px)
    px = px.reshape(-1, 4)
    lum = (0.2126 * px[:, 0] + 0.7152 * px[:, 1] + 0.0722 * px[:, 2]).reshape(im.size[1], im.size[0])
    H, W = lum.shape
    lat = -math.pi / 2 + (np.arange(H) + 0.5) / H * math.pi          # row 0 = bottom (Blender buffers are bottom-up)
    dw = (2 * math.pi / W) * (math.pi / H) * np.cos(lat)
    e_up = float((lum * (np.maximum(np.sin(lat), 0) * dw)[:, None]).sum())   # horizontal surface, facing up
    e_side = float((lum * (np.cos(lat) / math.pi * dw)[:, None]).sum())      # vertical surface, azimuth-averaged
    return dict(logavg=float(np.exp(np.mean(np.log(lum + 1e-4)))), E_up=e_up, E_side=e_side,
                E=0.5 * (e_up + e_side))


def add_ground():
    bpy.ops.mesh.primitive_plane_add(size=60.0, location=(0, 0, -5e-4))
    g = bpy.context.active_object
    g.name = 'GS_ground'
    g.is_shadow_catcher = True
    return g


def setup_compositor(scene, tmpdir):
    vl = scene.view_layers[0]
    for name, t in (('state', 'VALUE'), ('mask', 'VALUE'), ('pos', 'COLOR')):
        a = vl.aovs.add(); a.name = name; a.type = t
    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new('CompositorNodeRLayers')
    comp = nt.nodes.new('CompositorNodeComposite')
    L(nt, rl.outputs['Image'], comp.inputs['Image'])

    def cmath(op, a, b, clamp=False):
        n = nt.nodes.new('CompositorNodeMath'); n.operation = op; n.use_clamp = clamp
        for i, x in enumerate((a, b)):
            if isinstance(x, float):
                n.inputs[i].default_value = x
            else:
                L(nt, x, n.inputs[i])
        return n.outputs[0]
    den = cmath('MAXIMUM', rl.outputs['mask'], 1e-4)
    st = cmath('DIVIDE', rl.outputs['state'], den, clamp=True)
    mx = nt.nodes.new('CompositorNodeMixRGB'); mx.blend_type = 'DIVIDE'; mx.use_clamp = True
    mx.inputs[0].default_value = 1.0
    L(nt, rl.outputs['pos'], mx.inputs[1]); L(nt, den, mx.inputs[2])

    def fout(slots):
        fo = nt.nodes.new('CompositorNodeOutputFile')
        fo.base_path = tmpdir
        fo.file_slots.clear()
        for name, src, mode, depth, raw in slots:
            fo.file_slots.new(name)
            sl = fo.file_slots[name]
            sl.use_node_format = False
            f = sl.format
            f.file_format = 'PNG'; f.color_mode = mode; f.color_depth = depth; f.compression = 15
            if raw:
                f.color_management = 'OVERRIDE'
                f.display_settings.display_device = 'sRGB'
                f.view_settings.view_transform = 'Raw'
                f.view_settings.look = 'None'
                f.view_settings.exposure = 0.0
                f.view_settings.gamma = 1.0
            L(nt, src, fo.inputs[name])
        return fo
    fo_main = fout([('rgb', rl.outputs['Image'], 'RGB', '8', False),
                    ('state', st, 'BW', '16', True),
                    ('mask', rl.outputs['mask'], 'BW', '16', True)])
    fo_pos = fout([('pos', mx.outputs[0], 'RGB', '16', True)])
    return fo_main, fo_pos


# ----------------------------------------------------------------------------------------------- cameras
def look_at_rot(loc, target):
    return (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_matrix()


def project(P, loc, Rcw, lens, sensor=36.0, shift=(0.0, 0.0)):
    Pc = (P - np.asarray(loc)) @ np.asarray(Rcw)       # world->camera = R^T (row-vector form: P @ R)
    x, y = Pc[:, 0] / -Pc[:, 2], Pc[:, 1] / -Pc[:, 2]
    return x * lens / sensor + 0.5 - shift[0], y * lens / sensor + 0.5 - shift[1]


def make_views(rng, verts, a):
    e0, e1 = map(float, a.elev.split(','))
    g0, g1 = map(float, a.gap.split(','))
    f0, f1 = map(float, a.fill.split(','))
    l0, l1 = map(float, a.lens.split(','))
    lens = float(rng.uniform(l0, l1))
    az = [float(rng.uniform(0, 360))]
    for _ in range(a.nviews - 1):
        az.append(az[-1] + float(rng.uniform(g0, g1)))
    lo, hi = verts.min(0), verts.max(0)
    target = (lo + hi) / 2
    views = []
    for k in range(a.nviews):
        el = float(rng.uniform(e0, e1))
        fill = float(rng.uniform(f0, f1))
        th, ph = math.radians(az[k]), math.radians(el)
        dirv = np.array([math.cos(ph) * math.cos(th), math.cos(ph) * math.sin(th), math.sin(ph)])
        d = 3.0
        for _ in range(8):
            loc = target + d * dirv
            R = np.array(look_at_rot(loc, target))
            u, v = project(verts, loc, R, lens)
            ext = max(u.max() - u.min(), v.max() - v.min())
            d *= ext / fill
        loc = target + d * dirv
        R = np.array(look_at_rot(loc, target))
        u, v = project(verts, loc, R, lens)
        jit = rng.uniform(-0.035, 0.035, 2)
        shift = (float((u.min() + u.max()) / 2 - 0.5 + jit[0]), float((v.min() + v.max()) / 2 - 0.5 + jit[1]))
        u2, v2 = project(verts, loc, R, lens, shift=shift)
        views.append(dict(azimuth_deg=az[k] % 360, elevation_deg=el, fill_target=fill, distance=float(d),
                          lens_mm=lens, sensor_mm=36.0, shift=shift, location=loc.tolist(), target=target.tolist(),
                          R_cam_to_world=R.tolist(),
                          bbox_uv=[float(u2.min()), float(v2.min()), float(u2.max()), float(v2.max())]))
    return views


def apply_view(cam, v, dof):
    cam.data.dof.use_dof = dof['use']
    cam.data.dof.focus_distance = v['distance']
    cam.data.dof.aperture_fstop = dof['fstop_scene']
    cam.data.dof.aperture_blades = 0
    cam.data.lens = v['lens_mm']
    cam.data.sensor_width = v['sensor_mm']
    cam.data.sensor_fit = 'AUTO'
    cam.data.shift_x, cam.data.shift_y = v['shift']
    cam.matrix_world = Matrix.Translation(Vector(v['location'])) @ Matrix(v['R_cam_to_world']).to_4x4()


# ----------------------------------------------------------------------------------------------- main
def png_maxabs(p1, p2):
    """max |a - b| of two PNGs in [0,1] (16-bit aware); verifies a re-rendered pos map against the existing one."""
    arrs = []
    for p in (p1, p2):
        im = bpy.data.images.load(p, check_existing=False)
        im.colorspace_settings.name = 'Non-Color'
        px = np.empty(im.size[0] * im.size[1] * im.channels, np.float32)
        im.pixels.foreach_get(px)
        arrs.append(px)
        bpy.data.images.remove(im)
    return float(np.abs(arrs[0] - arrs[1]).max()) if arrs[0].shape == arrs[1].shape else None


def init_ms_fields(fields, ob, edits, seed):
    """Enable the requested multi-stage families (each with its own rng stream, so a family's field does not depend on
    which other edits are rendered) and create the burn geometry attributes. Returns burn geometry stats or None."""
    for kind in MS_EDITS:
        if kind in edits:
            fields.init_ms(kind, np.random.default_rng([seed, MS_RNG_TAG[kind]]))
    geo = {a for k in edits if k in EDIT_PARAMS for a in EDIT_PARAMS[k].get('geo', {})}
    if 'gs_face' in geo:
        face_feature(ob)
    return burn_geometry_features(ob) if any(k in edits for k in LOW_EDITS) or geo & {'gs_low', 'gs_down'} else None


def deep_merge(d, o):
    for k, v in o.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            deep_merge(d[k], v)
        else:
            d[k] = tuple(v) if isinstance(v, list) else v


def main():
    a = parse()
    if a.override:
        deep_merge(EDIT_PARAMS, json.loads(a.override))
    t_start = time.time()
    rng = np.random.default_rng(a.seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    setup_render(scene, a)
    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, '_tmp' if a.meta_name == 'meta.json' else '_tmp_' + os.path.splitext(a.meta_name)[0])
    os.makedirs(tmp, exist_ok=True)

    ob, img, norm = import_object(scene, a)
    uv_name = ob.data.uv_layers.active.name
    geo = geometry_features(ob)
    fields = Fields(rng)
    if 'paint' in a.edits.split(','):
        fields.init_paint(np.random.default_rng([a.seed, PAINT_RNG_TAG]))  # separate stream: main rng untouched
    geo_ms = init_ms_fields(fields, ob, a.edits.split(','), a.seed)
    t0 = time.time()
    smp = sample_surface(ob, img, fields, a.nsamp, uv_name)
    fields.fit(smp)
    lumc = np.array([0.2126, 0.7152, 0.0722])
    lum_mean = float((smp['col'] @ lumc).mean())
    t_sample = time.time() - t0
    rough0 = a.roughness if a.roughness >= 0 else float(rng.uniform(0.35, 0.6))
    # predicted (area-weighted) coverage / mean state per strength, from the surface samples
    strengths = [float(x) for x in a.strengths.split(',')]
    pred = {kind: {f'{s:g}': dict(mean_state=float(fields.np_state(kind, smp, s).mean()),
                                  cover50=float((fields.np_state(kind, smp, s) > 0.5).mean()))
                   for s in strengths} for kind in fields.kinds()}
    edits = a.edits.split(',')
    mats = {e: build_material(e, img, uv_name, fields, rough0, lum_mean) for e in edits}
    ob.data.materials.append(mats[edits[0]][0])

    rot_z = float(rng.uniform(0, 2 * math.pi))
    hstat = setup_world(scene, a.hdri, rot_z)
    # 'spot metering' on the object: an albedo-0.18 diffuse surface under the mean of up/side irradiance -> 0.18*boost
    exposure = float(np.clip(math.log2(math.pi * a.boost / hstat['E']) + rng.uniform(-a.exp_jitter, a.exp_jitter),
                             -3, 3))
    scene.view_settings.exposure = exposure
    if a.ground == 'catcher':
        add_ground()
    cam = bpy.data.objects.new('GS_cam', bpy.data.cameras.new('GS_cam'))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.clip_start, cam.data.clip_end = 0.01, 1000.0
    V = np.empty(len(ob.data.vertices) * 3, np.float32); ob.data.vertices.foreach_get('co', V)
    V = V.reshape(-1, 3).astype(np.float64)
    views = make_views(rng, V, a)
    # depth of field: physically equivalent to a phys_size-metre object shot at f/N (scene is 1 unit = phys_size m)
    ps0, ps1 = map(float, a.phys_size.split(','))
    n0, n1 = map(float, a.fstop.split(','))
    phys, fst = float(rng.uniform(ps0, ps1)), float(rng.uniform(n0, n1))
    dof = dict(use=bool(a.dof), phys_size_m=phys, fstop_real=fst, fstop_scene=fst * phys)
    fo_main, fo_pos = setup_compositor(scene, tmp)

    meta = dict(obj=a.obj, seed=a.seed, hdri=os.path.basename(a.hdri), hdri_rot_z=rot_z, hdri_stats=hstat,
                exposure=exposure, look=a.look, view_transform='AgX', samples=a.samples, res=a.res,
                threads=a.threads, ground=a.ground, base_roughness=rough0, normalisation=norm, geometry=geo,
                lum_mean=lum_mean, uv=uv_name,
                edit_params={k: v for k, v in EDIT_PARAMS.items() if k in BASE_EDITS or k in edits},
                field_noise=FIELD_NOISE,
                field_offsets=fields.offsets, field_mu=fields.mu, field_sd=fields.sd, field_knots=fields.knots,
                field_stats=fields.stats, predicted_surface_state=pred, views=views, dof=dof, renders=[],
                setup_time_s=None, sample_time_s=t_sample, blender=bpy.app.version_string)
    if fields.ms:   # multi-stage families only (default meta.json unchanged)
        meta['ms_field_noise'] = {k: list(EDIT_PARAMS[kind]['n1' if k == MS_COMPS[kind][0] else 'n2'])
                                  for kind in fields.ms for k in MS_COMPS[kind]}
        meta['ms_rng_tags'] = {kind: MS_RNG_TAG[kind] for kind in fields.ms}
        if geo_ms:
            meta['geometry_burn'] = geo_ms
    only =[int(x) for x in a.only_views.split(',')] if a.only_views else list(range(a.nviews))
    os.makedirs(os.path.join(a.out, 'views'), exist_ok=True)
    meta['setup_time_s'] = time.time() - t_start
    print(f'[setup] {a.obj}: {meta["setup_time_s"]:.1f}s (sampling {t_sample:.1f}s), rough0={rough0:.2f}, '
          f'lum_mean={lum_mean:.3f}, exposure={exposure:+.2f}, geo={geo}', flush=True)

    def flush_meta():
        with open(os.path.join(a.out, a.meta_name), 'w') as fh:
            json.dump(meta, fh, indent=1)

    for k in only:
        apply_view(cam, views[k], dof)
        first = True
        for e in edits:
            mat, sv = mats[e]
            ob.data.materials[0] = mat
            os.makedirs(os.path.join(a.out, e), exist_ok=True)
            for s in strengths:
                sv.outputs[0].default_value = s
                fo_pos.mute = not first
                t1 = time.time()
                bpy.ops.render.render(write_still=False)
                dt = time.time() - t1
                stem = f'v{k}_s{int(round(s * 100)):03d}'
                for slot in ('rgb', 'state', 'mask'):
                    shutil.move(os.path.join(tmp, f'{slot}0001.png'), os.path.join(a.out, e, f'{stem}_{slot}.png'))
                if first:
                    src, dst = os.path.join(tmp, 'pos0001.png'), os.path.join(a.out, 'views', f'v{k}_pos.png')
                    if a.keep_views and os.path.exists(dst):  # adding an edit to a rendered group: verify, keep old
                        meta.setdefault('pos_check_maxabs', {})[str(k)] = png_maxabs(src, dst)
                        os.remove(src)
                    else:
                        shutil.move(src, dst)
                    first = False
                meta['renders'].append(dict(view=k, edit=e, s=s, time_s=dt))
                print(f'[render] {a.obj} v{k} {e} s={s:.2f}: {dt:.2f}s', flush=True)
                flush_meta()
    meta['total_time_s'] = time.time() - t_start
    flush_meta()
    shutil.rmtree(tmp, ignore_errors=True)
    print(f'[done] {a.obj}: {len(meta["renders"])} renders, total {meta["total_time_s"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
