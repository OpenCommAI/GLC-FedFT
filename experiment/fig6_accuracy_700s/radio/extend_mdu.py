"""Continue the saved MDU-PDD policy on fresh wireless channels until 700 s."""
from pathlib import Path
import os, hashlib, json
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import numpy as np
import fixed_network as net
from run_rank_unfolded import sample_channels
from pdd_midpace import _case

BASE=Path(__file__).resolve().parent
M='MDU-PDD'
ORIG='28d013fabf63cc9f119d1cd4e8ca797dac24037f40026ad4239bf1f1f7d6f461'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def run():
    th=net.torch
    th.set_num_threads(1)
    th.manual_seed(42)
    assert digest(BASE/'original_plan.npz')==ORIG
    proto=json.loads((BASE/'solver/mdu_pdd_protocol.json').read_bytes())
    # Use the verified output of this fit. PyTorch serializations can differ by version.
    weights=proto['weights_sha256']
    if digest(BASE/'solver/mdu_pdd_final.pt')!=weights:
        raise ValueError('Fitted MDU-PDD weights do not match the training protocol')
    for k,v in proto['source_hashes'].items():
        if digest(BASE/'solver'/k)!=v:raise ValueError('Modified MDU source '+k)
    with np.load(BASE/'original_plan.npz',allow_pickle=False) as archive:
        src={k:archive[k] for k in archive.files if k.startswith(M+'_') or k in ('channels','rounds','fmax','ranks','bits')}
    h=th.stack([sample_channels(128,20,500,th.Generator(device='cpu').manual_seed(42+i))[0]
                for i in range(1,401)]).numpy()
    np.testing.assert_allclose(h[:200],src['channels'],rtol=1e-5,atol=1e-8)
    h[:200]=src['channels']
    assert np.unique(h,axis=0).shape==(400,20)
    def predict(ch):
        a=net.predict(M,ch)
        assert a.shape==(200,4,20) and np.isfinite(a).all()
        z,b,fp,fg=a.transpose(1,0,2)
        assert np.isin(z,[0,1]).all() and z.sum(1).min()>=5
        z=z.astype(bool)
        b,fg=np.where(z,b,0.),np.where(z,fg,0.)
        lat=np.array([_case(c).score(*args) for c,*args in zip(ch,z,b,fp,fg)],float)
        assert np.isfinite(lat).all() and (lat>0).all()
        return dict(zip([M+'_'+k for k in ('z','b_hz','fp_ghz','fg_ghz','latency')],(z,b,fp,fg,lat)))
    replay=predict(h[:200])
    np.testing.assert_array_equal(replay[M+'_z'],src[M+'_z'])
    err=float(abs(replay[M+'_latency']-src[M+'_latency']).max())
    print('Checked 200 prior selections. Max delay difference on recomputation:',err,flush=True)
    np.testing.assert_allclose(replay[M+'_latency'],src[M+'_latency'],rtol=3e-5,atol=1e-6)
    new=predict(h[200:])
    sums=np.cumsum(np.r_[src[M+'_latency'],new[M+'_latency']])
    n=int(np.searchsorted(sums,700.0))+1
    assert 200<n<=400 and sums[n-2]<700<=sums[n-1] and abs(sums[199]-612.0886336899163)<1e-8
    result=dict(rounds=np.arange(1,n+1),channels=np.concatenate((src['channels'],h[200:n])),**{k:src[k] for k in ['bits','fmax','ranks']})
    for k in new:
        result[k]=np.concatenate((src[k],new[k][:n-200]))
    for k,v in src.items():
        np.testing.assert_array_equal(result[k] if k in ['bits','fmax','ranks'] else result[k][:200],v)
    path=BASE/'allocations.npz'
    if path.is_file():
        with np.load(path,allow_pickle=False) as prior:
            for k,v in result.items(): np.testing.assert_array_equal(v,prior[k])
    else:
        np.savez(BASE/'plan.tmp.npz',**result)
        (BASE/'plan.tmp.npz').replace(path)
    record=dict(method=M,source_rounds=200,rounds=n,target_s=700,source_s=float(sums[199]),
        previous_s=float(sums[n-2]),final_s=float(sums[n-1]),policy_sha256=weights,
        source_plan_sha256=ORIG,plan_sha256=digest(path),channel_rule='first row of sample_channels(128,20,500), CPU seed 42 + round',
        max_replay_difference_s=err,added_rounds=n-200,allocation_counts=np.unique(result[M+'_z'][200:].sum(1)).tolist())
    (BASE/'plan.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record),flush=True)

if __name__=='__main__':run()
