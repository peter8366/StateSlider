"""Frozen exploratory evaluation; never modifies manuscript, outputs, or old scores."""
import json, hashlib, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT/'pylib')]
METHODS = ['kk','fsl','sle','edxf','gexf','mafxf','ours']
LABELS = dict(zip(METHODS,['KK','FlowSlider','SliderEdit','Edicho','GroupEditing','Match-and-Fuse','GLISS v6']))
GSO_EDITS = ['moss','burn','frost','patina','peel','wet','stone']
REAL_EDITS = ['aged','gold','blue','moss','burn','frost']
def read(p): return json.loads(Path(p).read_text())
def save(name,data):
    p=OUT/name; p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False));tmp.replace(p)
def tag(domain,m): return ('v6_p' if domain=='gso' else 'v6') if m=='ours' else m
def canonical(m): return 'ours' if m in ('v6_p','v6') else m
def cases():
    gm={r['id']:r for r in read(ROOT/'data/gs2_test/meta.json')}
    rm={r['id']:r for r in read(ROOT/'data/bench/meta.json')}
    mm={r['id']:r for r in read(ROOT/'data/bench_ms/meta.json')}
    held=(ROOT/'data/gso_bench/heldout32.txt').read_text().strip().split(',')
    result=[]
    for g in sorted(held):
        for e in GSO_EDITS:
            result.append(dict(domain='gso',group=g,edit=e,instruction=gm[g]['edits'][e],noun='object',
                source=str(ROOT/'data/gs2_test'/g),layout=str(ROOT/'runs/gso_v6cmp'/g/e)))
    rr=read(ROOT/'paper/results40/gs2/real_v7_cases.json')
    keys=sorted({(r['group'],r['edit']) for k,r in rr.items() if k.rsplit(':',1)[-1]=='v6'})
    for g,e in keys:
        md=mm[g] if e in ('burn','frost') else rm[g]
        result.append(dict(domain='real',group=g,edit=e,instruction=md['edits'][e],noun=md['noun'],
            source=str(ROOT/('data/bench_ms' if e in ('burn','frost') else 'data/bench')/g),
            layout=str(ROOT/'runs/real_gs2x'/g/e)))
    return result
def output(c,m,v,u): return Path(c['layout'])/f'{tag(c["domain"],m)}_v{v}_u{u}.png'
def identity(c,m): return (c['domain'],c['group'],c['edit'],m)
if __name__=='__main__':
    cc=cases(); missing=[]
    for c in cc:
        for m in METHODS:
            for v in range(3):
                for u in range(5):
                    p=output(c,m,v,u)
                    if not p.exists(): missing.append(str(p))
    plan={'date':'2026-11-15','status':'exploratory; these evaluation objects have already informed the paper',
      'scope':{'gso_cases':224,'real_cases':136,'methods':METHODS,'gso_edits':GSO_EDITS,'real_edits':REAL_EDITS},
      'policy':['All models and eligible cases; no searching for weights or subsets that produce first place.',
        'Existing metrics: equal edit weight primary; pooled cases secondary; PSE per-edit median primary.',
        'New endpoint metrics: LPIPS full/object, DreamSim, CLIP and DINO similarity to rendered references on GSO only.',
        'Source DINO/CLIP similarity on both domains is preservation, not edit correctness.',
        'New common synchronization: independent DINOv2 source correspondences, 16px LAB cells, endpoint delta E>=8; same algorithm in both domains.',
        'VLM pilot: blinded labels, fixed instructions, controls for unedited/wrong/degraded outputs before any ranking; not a replacement for human evaluation.',
        'Teacher or FLUX generated images are not measured ground truth and will not be relabeled GT.',
        'All values, exclusions, failures and uncertainty retained; no manuscript/table updates.'],
      'cases':cc,'missing_outputs':missing}
    save('protocol.json',plan);print('cases',len(cc),'missing',len(missing));assert not missing
