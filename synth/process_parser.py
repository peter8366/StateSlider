"""Instruction -> process program, read by the editor's own text encoder (Qwen3-8B inside FLUX.2-klein; no extra model).

For an instruction c the LLM returns how the described physical process unfolds on the object:
  subject    noun phrase of the edited object (-> GroundingDINO + SAM masks on new photos)
  process    short name of the process
  spread     front  : a front sweeps across the object, starting at one side
             radial : the change spreads outward from a starting point on the object
             facing : surfaces that face a direction (a light, the sky, the wind) change first
             uniform: every point changes together (color or material changes)
  direction  where it starts: up, down, left, right, front, back, up-left, up-right, down-left, down-right, center, edges,
             none (front: the side it starts from; radial: where the starting point is, 'edges' = from the outer parts
             inward; facing: the way the first surfaces face)
  width      sharp (a clear boundary between changed and unchanged parts) | medium | wide (a broad band of intermediate
             stages) | none (uniform)
  stages     2-4 short phrases: how the appearance of one point evolves, early to late (the natural phenomenon, not a
             crossfade), e.g. fire: warm brown scorch -> dark blistered patches -> black char and ash
Programs map to the state law (paper Sec. 3.3): spread + direction -> onset field from VGGT points / normals, width -> w.
Object-agnostic: the subject is named first (or given, --nouns) and replaced by 'the object' before the process is read, so a
process reads the same on every object (and each canonical instruction is parsed once).
Usage: process_parser.py --prompts <json list or txt> [--nouns prompt->noun json] --out data/process_specs.json   (greedy)"""
import argparse, json, re, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gs.klein import MODEL

SPREAD = ('front', 'radial', 'facing', 'uniform')
DIRS = ('up', 'down', 'left', 'right', 'front', 'back', 'up-left', 'up-right', 'down-left', 'down-right', 'center', 'edges', 'none')
WIDTH = {'sharp': 0.2, 'medium': 0.35, 'wide': 0.5, 'none': None}

SYSTEM = """You turn an image-editing instruction into a short program that says how the described physical process unfolds over time on the edited object. Answer with one JSON object and nothing else, with the keys:
"subject": the edited object (noun phrase),
"process": a short name of the process,
"spread": one of "front" (a front sweeps across the object from one side), "radial" (it spreads outward from a starting point on the object), "facing" (surfaces facing a light, the sky or the wind change first), "uniform" (every point changes at the same time, e.g. a change of color or material),
"direction": where it starts, one of "up", "down", "left", "right", "front", "back", "up-left", "up-right", "down-left", "down-right", "center", "edges", "none" (for "front": the side it starts from; for "radial": where the starting point is, or "edges" if it creeps inward from the outer parts; for "facing": the direction the first surfaces face; "none" for "uniform"),
"width": "sharp" (a clear boundary between changed and unchanged parts), "medium", "wide" (a broad band of gradual, intermediate stages) or "none" (for "uniform"),
"stages": 2 to 4 short phrases describing how the appearance of one point changes from early to late, following the real phenomenon.
Use physics when the instruction does not say where it starts: deposits such as moss, dust or snow settle on top first; fire starts low and climbs; water rises from below; rust and wear begin at exposed upper parts; a light or the sun first reaches the surfaces facing it. An explicit location in the instruction always wins."""

SHOTS = [
    ('Cover the vase with green moss.',
     {"subject": "vase", "process": "moss growth", "spread": "front", "direction": "up", "width": "sharp",
      "stages": ["small green specks", "spreading moss patches", "thick green moss"]}),
    ('Make the chair look burnt and charred.',
     {"subject": "chair", "process": "burning", "spread": "front", "direction": "down", "width": "wide",
      "stages": ["warm brown scorch marks", "dark blistered patches", "black char and ash"]}),
    ('Change the color of the mug to bright red.',
     {"subject": "mug", "process": "recoloring", "spread": "uniform", "direction": "none", "width": "none",
      "stages": ["slightly reddish", "bright red"]}),
    ('Light a fire at the top left of the teddy bear and let it spread.',
     {"subject": "teddy bear", "process": "burning", "spread": "radial", "direction": "up-left", "width": "wide",
      "stages": ["warm brown scorch marks", "dark blistered patches", "black char and ash"]}),
    ('A lamp on the right lights up the shoe.',
     {"subject": "shoe", "process": "illumination", "spread": "facing", "direction": "right", "width": "wide",
      "stages": ["faint warm glow", "bright lit surface"]}),
]


def build(tok, prompt):
    msgs = [{'role': 'system', 'content': SYSTEM}]
    for q, a in SHOTS:
        msgs += [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': json.dumps(a)}]
    msgs.append({'role': 'user', 'content': prompt})
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


SUBJ = 'Name the object that this image-editing instruction edits. Answer with the noun phrase only, without an article.'
SUBJ_SHOTS = [('Cover the vase with green moss.', 'vase'), ('Set the old wooden chair on fire from the bottom.', 'old wooden chair'),
              ('A lamp on the right lights up the teddy bear.', 'teddy bear')]


def canonical(q, noun):
    """instruction with its subject replaced by 'the object' (process programs must not depend on the object's identity)"""
    if not noun or noun.lower() == 'object': return q
    pat = re.compile(r'\b(the|a|an)\s+' + re.escape(noun) + r'\b', re.I)
    out = pat.sub('the object', q, count=1)
    if out == q: out = re.compile(r'\b' + re.escape(noun) + r'\b', re.I).sub('object', q, count=1)
    return out


def chat(tok, system, shots, q):
    msgs = [{'role': 'system', 'content': system}]
    for x, y in shots: msgs += [{'role': 'user', 'content': x}, {'role': 'assistant', 'content': y}]
    msgs.append({'role': 'user', 'content': q})
    try: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def validate(js):
    """-> program dict with legal values (illegal or missing fields fall back to the most common reading)"""
    out = dict(subject=str(js.get('subject', 'object')), process=str(js.get('process', '')),
               spread=js.get('spread') if js.get('spread') in SPREAD else 'front',
               direction=js.get('direction') if js.get('direction') in DIRS else 'up',
               width=js.get('width') if js.get('width') in WIDTH else 'sharp',
               stages=[str(s) for s in js.get('stages', [])][:4])
    if out['spread'] == 'uniform': out['direction'], out['width'] = 'none', 'none'
    elif out['width'] == 'none': out['width'] = 'medium'
    if out['spread'] != 'uniform' and out['direction'] == 'none': out['direction'] = 'center' if out['spread'] == 'radial' else 'up'
    out['w'] = WIDTH[out['width']]
    return out


LOC = {'top': 'up', 'upper': 'up', 'above': 'up', 'bottom': 'down', 'lower': 'down', 'below': 'down', 'base': 'down',
       'beneath': 'down', 'left': 'left', 'right': 'right', 'front': 'front', 'back': 'back', 'rear': 'back', 'behind': 'back',
       'center': 'center', 'centre': 'center', 'middle': 'center', 'edge': 'edges', 'edges': 'edges', 'rim': 'edges'}
LOC_RE = re.compile(r'\b(?:from|at|starting (?:at|from)|beginning (?:at|from))\s+(?:the\s+|its\s+)?((?:\w+[\s-]+){0,2}\w+)', re.I)


def explicit_direction(q):
    """explicit start location in the instruction ('from the top right', 'starting at its left side', 'from below') ->
    direction word, else None. Grounded by rule; it overrides the LLM's direction (the LLM supplies the physics)."""
    for m in LOC_RE.finditer(q):
        words = [LOC[w] for w in re.split(r'[\s-]+', m.group(1).lower()) if w in LOC]
        if not words: continue
        if 'center' in words: return 'center'
        if 'edges' in words and len(set(words)) == 1: return 'edges'
        v = next((w for w in words if w in ('up', 'down')), None); h = next((w for w in words if w in ('left', 'right')), None)
        d = next((w for w in words if w in ('front', 'back')), None)
        if v and h: return f'{v}-{h}'
        return v or h or d
    return None


POINT_RE = re.compile(r'\b(corner|point|spot|centre|center|middle|edges?|rim|tip)\b', re.I)


def ground(spec, q):
    """apply the explicit-location rule to a parsed program (keeps the LLM's reading in direction_llm / spread_llm), and
    'radial needs a point': without a point-like start in the instruction (corner, spot, centre, edges, ...), a radial reading
    of a side or a vertical extreme ('from the bottom', 'from its base', no location at all) is a front"""
    e = explicit_direction(q)
    out = dict(spec, direction_llm=spec.get('direction_llm', spec['direction']), spread_llm=spec.get('spread_llm', spec['spread']))
    if e and spec['spread'] != 'uniform': out['direction'] = e
    if out['spread'] == 'radial' and out['direction'] not in ('center', 'edges') and not POINT_RE.search(q): out['spread'] = 'front'
    return out


def stage_sentence(spec):
    """appearance trajectory as text appended to the instruction (renderer conditioning)"""
    st = spec.get('stages') or []
    if len(st) < 2: return ''
    mid = ', then '.join(st[1:-1])
    return f'It changes gradually: first {st[0]}' + (f', then {mid}' if mid else '') + f', finally {st[-1]}.'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--prompts', required=True); ap.add_argument('--out', default=str(ROOT / 'data/process_specs.json'))
    ap.add_argument('--nouns', default='', help='json prompt -> subject noun (known from the data); others are named by the LLM')
    ap.add_argument('--memfrac', type=float, default=0.45); ap.add_argument('--cpu', action='store_true')
    a = ap.parse_args()
    p = Path(a.prompts)
    prompts = json.load(open(p)) if p.suffix == '.json' else [l.strip() for l in open(p) if l.strip()]
    out = json.load(open(a.out)) if Path(a.out).exists() else {}
    todo = [q for q in dict.fromkeys(prompts) if q not in out]
    print('prompts', len(prompts), 'new', len(todo), flush=True)
    if not todo: return
    from transformers import Qwen3ForCausalLM, Qwen2TokenizerFast
    dev = 'cpu' if a.cpu else 'cuda'
    if not a.cpu: torch.cuda.set_per_process_memory_fraction(a.memfrac)
    tok = Qwen2TokenizerFast.from_pretrained(MODEL / 'tokenizer', local_files_only=True)
    lm = Qwen3ForCausalLM.from_pretrained(MODEL / 'text_encoder', local_files_only=True,
                                         torch_dtype=torch.float32 if a.cpu else torch.bfloat16).eval().to(dev)
    nouns = json.load(open(a.nouns)) if a.nouns else {}

    def gen(text, n_new):
        ids = tok(text, return_tensors='pt').to(dev)
        with torch.no_grad():
            g = lm.generate(**ids, max_new_tokens=n_new, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(g[0, ids['input_ids'].shape[1]:], skip_special_tokens=True).strip()
    progs = {v['canonical']: v for v in out.values() if 'canonical' in v}          # canonical instruction -> program
    for n, q in enumerate(todo):
        noun = nouns.get(q) or gen(chat(tok, SUBJ, SUBJ_SHOTS, q), 12).strip(' .\n"\'')
        cq = canonical(q, noun)
        if cq not in progs:
            txt = gen(build(tok, cq), 220)
            m = re.search(r'\{.*\}', txt, re.S)
            try: js = json.loads(m.group(0)) if m else {}
            except Exception: js = {}
            progs[cq] = dict(validate(js), raw_ok=bool(js), canonical=cq)
        spec = ground(dict(progs[cq], subject=noun), q); out[q] = spec
        print(n, q, '=>', cq, '->', spec['spread'], spec['direction'], spec['width'], '|', '; '.join(spec['stages']), flush=True)
        if n % 20 == 0: Path(a.out).write_text(json.dumps(out, indent=1))
    Path(a.out).write_text(json.dumps(out, indent=1))
    print('PARSER_DONE', len(out), flush=True)


if __name__ == '__main__':
    main()
