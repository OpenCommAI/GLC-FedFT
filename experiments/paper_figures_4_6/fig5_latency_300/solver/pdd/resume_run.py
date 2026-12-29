from run_rank_pdd import solve, HERE, HeldOutRound, STEPS
import os, json, multiprocessing as mp
import numpy as np
import torch

def saved_solve(j):
    file=HERE/"partial"/f"case{j:03d}.npy"
    if not file.exists():
        a=solve(j)
        assert a.shape==(STEPS,4,20) and np.isfinite(a).all()
        tmp=file.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f,a,allow_pickle=False)
        tmp.replace(file)
    return np.load(file,allow_pickle=False)

if __name__ == "__main__":
    torch.set_num_threads(1)
    (HERE/"partial").mkdir(exist_ok=True)
    with mp.get_context("fork").Pool(min(8,len(os.sched_getaffinity(0)))) as pool:
        results=[]
        for i,a in enumerate(pool.imap(saved_solve,range(128)),1):
            results.append(a)
            if i%8==0 or i==1: print(f"PDD {i}/128 scenarios",flush=True)
    a=np.stack(results,axis=1)
    assert a.shape==(300,128,4,20)
    np.savez_compressed(HERE/"pdd_alloc.npz",mask=a[:,:,0,:].astype(bool),b_hz=a[:,:,1,:],
                        fp_ghz=a[:,:,2,:],fg_ghz=a[:,:,3,:])
    import hashlib
    hashes = {name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in [
        "legacy_src/PDD.py","legacy_src/dotdic.py","config/config_1.json","config/config_2.json",
        "rank_fig5_model.py","run_rank_pdd.py","resume_run.py","test128.npy","test_channel.json","pdd_alloc.npz"]}
    lat = np.empty((STEPS,128))
    for j in range(128):
        case = HeldOutRound(j)
        lat[:,j]=case.per_client_latency(a[:,j,0,:].astype(bool),a[:,j,1,:],a[:,j,2,:],a[:,j,3,:]).max(1)
    count=a[:,:,0,:].sum(2)
    stats = dict(hashes=hashes, minimum=5, mechanism="positive-part linear and quadratic penalty",
                 initial_users=20, initial_cpu=[0.07,0.07], guard=None, cpu_candidates=[0.5714,0.4286], cpu_limits=[0.80,0.20], unselected_small_target=1.0, unselected_immediate=True,
                 tau_cpu=0.005, tau_bw=0.005, actual_min=int(count.min()), actual_max=int(count.max()),
                 torch=str(torch.__version__), numpy=np.__version__, steps=STEPS, scenarios=128,
                 mean_s=lat.mean(1).tolist())
    (HERE/"pdd_protocol.json").write_text(json.dumps(stats,indent=2))
    print("Min and max users", stats["actual_min"], stats["actual_max"], flush=True)
    print("Mean delay steps 1,50,150,300",lat.mean(1)[[0,49,149,299]],flush=True)
