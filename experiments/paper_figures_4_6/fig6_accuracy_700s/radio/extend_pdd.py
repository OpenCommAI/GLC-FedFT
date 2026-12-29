"""PDD with the archived solver, on the same extra channels as the green curve."""
from pathlib import Path
import hashlib, json, os
os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np
from pdd_midpace import solve, _case

HERE=Path(__file__).resolve().parent
ORIG='28d013fabf63cc9f119d1cd4e8ca797dac24037f40026ad4239bf1f1f7d6f461'
GREEN='f978f0fbcadfabdf1532d6b31b3090aa02576fb969ce002ab92896a0176fcf18'
KEYS=('PDD_z','PDD_b_hz','PDD_fp_ghz','PDD_fg_ghz','PDD_latency')
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def solve_round(h):
    z,b,fp,fg=solve(h)
    z=z.astype(bool)
    b,fg=np.where(z,b,0.),np.where(z,fg,0.)
    lat=float(_case(h).score(z,b,fp,fg))
    assert np.isfinite(lat) and lat>0 and z.sum()>=5
    return dict(zip(KEYS,(z,b,fp,fg,lat)))

def run():
    assert digest(HERE/'original_plan.npz')==ORIG and digest(HERE/'mdu_plan.npz')==GREEN
    with np.load(HERE/'original_plan.npz',allow_pickle=False) as src, np.load(HERE/'mdu_plan.npz',allow_pickle=False) as green:
        orig={k:src[k] for k in ['channels','bits','fmax','ranks','rounds',*KEYS]}
        channels=green['channels']
        np.testing.assert_array_equal(green['rounds'],np.arange(1,230))
        assert channels.shape==(229,20) and np.unique(channels,axis=0).shape==(229,20)
        for k in ('channels','rounds','bits','fmax','ranks'):
            np.testing.assert_array_equal(green[k][:200],orig[k])
    t=float(np.cumsum(orig['PDD_latency'])[-1])
    assert abs(t-678.7425439041796)<1e-8
    source_s=t
    for number in (51,200):
        replay=solve_round(channels[number-1])
        for k in KEYS:
            np.testing.assert_allclose(replay[k],orig[k][number-1],rtol=1e-7,atol=1e-9)
        print('Verified original PDD round',number,flush=True)
    added=[]
    for n in range(201,230):
        a=solve_round(channels[n-1])
        added.append(a)
        previous=t
        t+=a['PDD_latency']
        print('PDD',n,'selected',np.flatnonzero(a['PDD_z']).tolist(),'delay',a['PDD_latency'],'total',t,flush=True)
        if t>=700:break
    assert previous<700<=t
    result=dict(rounds=np.arange(1,n+1),channels=channels[:n],**{k:orig[k] for k in ('bits','fmax','ranks')})
    for k in KEYS:
        result[k]=np.concatenate([orig[k],np.array([row[k] for row in added])])
    for k in orig:
        np.testing.assert_array_equal(result[k][:200],orig[k])
    plan=HERE/'allocations.npz'
    if plan.exists():
        with np.load(plan,allow_pickle=False) as f:
            for k,v in result.items():np.testing.assert_array_equal(f[k],v)
    else:
        np.savez(HERE/'allocations.tmp.npz',**result)
        (HERE/'allocations.tmp.npz').replace(plan)
    audit=dict(method='PDD',source_rounds=200,source_s=source_s,rounds=n,previous_s=previous,final_s=t,
        added_rounds=len(added),target_s=700,damping=0.005,iterations=300,checked_original_rounds=[51,200],
        channel_source='MDU-PDD extension, identical rounds and channels',channel_plan_sha256=GREEN,
        source_plan_sha256=ORIG,plan_sha256=digest(plan),allocation_counts=np.unique(result['PDD_z'][200:].sum(1)).tolist())
    (HERE/'plan.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit),flush=True)
if __name__=='__main__':run()
