"""Predeclared endpoint reference and preservation metrics, no generated GT."""
from common import *
import argparse,time,numpy as np,torch
from PIL import Image
import torch.nn.functional as F
from gs.corr import Features,token_mask
def image(p):return Image.open(p).convert('RGB').resize((512,512))
def tensors(ims):return torch.stack([torch.from_numpy(np.array(x,dtype=np.float32)/127.5-1).permute(2,0,1) for x in ims]).cuda()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--shard',type=int,default=0);ap.add_argument('--shards',type=int,default=1)
    ap.add_argument('--state',type=int,default=4,choices=[2,4]);a=ap.parse_args()
    torch.set_num_threads(4)
    import clip,lpips
    from dreamsim import dreamsim
    cmodel,cp=clip.load('ViT-B/32',device='cuda');dino=Features('dinov2')
    lp=lpips.LPIPS(net='alex',spatial=True,verbose=False).cuda().eval()
    ds,dp=dreamsim(pretrained=True,device='cuda',cache_dir=str(ROOT/'pylib/dreamsim_cache'))
    name=f'{"endpoint" if a.state==4 else "midpoint"}_{a.shard}.json';rows=read(OUT/name) if (OUT/name).exists() else []
    done={(r['domain'],r['group'],r['edit']) for r in rows};t0=time.time()
    @torch.inference_mode()
    def enc(ims):
        cf=F.normalize(cmodel.encode_image(torch.stack([cp(x) for x in ims]).cuda()).float(),dim=-1)
        df=dino(ims)
        de=F.normalize(ds.embed(torch.cat([dp(x) for x in ims]).cuda()).float(),dim=-1)
        return cf,df,de
    for ci,c in enumerate(cases()):
        if a.state==2 and c['domain']!='gso':continue
        if ci%a.shards!=a.shard or (c['domain'],c['group'],c['edit']) in done:continue
        src=[image(Path(c['source'])/f'v{v}.png') for v in range(3)]
        masks=[np.asarray(Image.open(Path(c['source'])/f'm{v}.png').convert('L').resize((512,512)),np.float32)/255 for v in range(3)]
        tm=torch.stack([token_mask(Image.open(Path(c['source'])/f'm{v}.png')) for v in range(3)]).cuda()
        def masked(ims):return [Image.fromarray((np.asarray(x)*m[...,None]+255*(1-m[...,None])).clip(0,255).astype(np.uint8)) for x,m in zip(ims,masks)]
        with torch.inference_mode():
            sc,sd,se=enc(src);smc,smd,sme=enc(masked(src));st=tensors(src)
            if c['domain']=='gso':
                gt=[image(Path(c['layout'])/f'gt_v{v}_u{a.state}.png') for v in range(3)]
                gc,gd,ge=enc(gt);gmc,gmd,gme=enc(masked(gt));gt_t=tensors(gt)
            for method in METHODS:
                yy=[image(output(c,method,v,a.state)) for v in range(3)]
                yc,yd,ye=enc(yy);ymc,ymd,yme=enc(masked(yy))
                def objcos(a,b):return ((a*b).sum(-1)*tm).sum(1)/tm.sum(1).clamp(min=1)
                vals={'source_CLIP_cos':float((yc*sc).sum(-1).mean()),
                  'source_DINO_object_cos':float(objcos(yd,sd).mean()),
                  'source_DreamSim':float((1-(ye*se).sum(-1)).mean()),
                  'source_CLIP_object_cos':float((ymc*smc).sum(-1).mean())}
                if c['domain']=='gso':
                    maps=lp(tensors(yy),gt_t)[:,0];mt=torch.from_numpy(np.stack(masks)).cuda()
                    vals.update({'render_LPIPS_full':float(maps.mean()),
                      'render_LPIPS_object':float(((maps*mt).sum((1,2))/mt.sum((1,2)).clamp(min=1)).mean()),
                      'render_CLIP_cos':float((yc*gc).sum(-1).mean()),
                      'render_CLIP_object_cos':float((ymc*gmc).sum(-1).mean()),
                      'render_DINO_object_cos':float(objcos(yd,gd).mean()),
                      'render_DreamSim':float((1-(ye*ge).sum(-1)).mean()),
                      'render_DreamSim_object':float((1-(yme*gme).sum(-1)).mean())})
                rows.append(dict(domain=c['domain'],group=c['group'],edit=c['edit'],method=method,values=vals))
        save(name,rows)
        if len(rows)%35==0:print('endpoints',a.shard,len(rows),'seconds',round(time.time()-t0),flush=True)
    print('ENDPOINT_DONE',a.shard,len(rows),flush=True)
if __name__=='__main__':main()
