"""Use the same 200 wireless inputs as the reference. Refit the two networks and solve PDD afresh."""
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from pdd_midpace import _case, solve, PAYLOAD_BITS

ROOT=Path(__file__).resolve().parent
SOLVER=ROOT/"solver"
NETS=("DU-PDD","MDU-PDD")
RADIO_SHA="743c913ede79cd1ec816151b07362b889960bd9adf67dd872002eaeba62ee853"

def inputs():
    src=ROOT/"radio_inputs.npz"
    if hashlib.sha256(src.read_bytes()).hexdigest()!=RADIO_SHA:
        raise ValueError("Unexpected channel inputs")
    with np.load(src,allow_pickle=False) as f:
        data={k:f[k] for k in ("channels","rounds","ranks","fmax")}
    h=data["channels"]
    assert h.shape==(200,20) and np.unique(h,axis=0).shape[0]==200
    np.testing.assert_array_equal(data["rounds"],np.arange(1,201))
    np.testing.assert_array_equal(h[50],np.load(SOLVER/"test128.npy",allow_pickle=False)[0])
    ref=_case(h[50])
    np.testing.assert_array_equal(data["ranks"],ref.ranks)
    np.testing.assert_array_equal(data["fmax"],ref.fmax)
    data["bits"]=np.full(20,PAYLOAD_BITS,dtype=np.int64)
    return data

def score(data,method,values):
    if values.shape!=(200,4,20) or not np.isfinite(values).all():
        raise ValueError(method+" malformed output")
    z,b,fp,fg=values.transpose(1,0,2)
    if not np.isin(z,(0,1)).all() or z.sum(axis=1).min()<5:
        raise ValueError(method+" invalid selection")
    z=z.astype(bool)
    b=np.where(z,b,0.)
    fg=np.where(z,fg,0.)
    lat=np.asarray([_case(h).score(*alloc) for h,*alloc in zip(data["channels"],z,b,fp,fg)],dtype=float)
    if not (np.isfinite(lat).all() and np.all(lat>0)):
        raise ValueError(method+" infeasible allocation")
    for k,v in zip(("z","b_hz","fp_ghz","fg_ghz","latency"),(z,b,fp,fg,lat)):
        data[method+"_"+k]=v
    stats=dict(total_s=float(lat.sum()),mean_s=float(lat.mean()),round51_s=float(lat[50]),
               round51_ids=np.flatnonzero(z[50]).tolist(),distinct_selections=len(np.unique(z,axis=0)))
    print(method,stats,flush=True)
    return stats

def run():
    data=inputs()
    report=dict(bits_per_transfer=PAYLOAD_BITS,download="all",upload="selected",channel_sha256=RADIO_SHA,
                minimum_selected=5,solver_iterations=300,communication_rounds=200,damping=.005,methods={})
    if (ROOT/"allocations.npz").exists() and (ROOT/"solver_report.json").exists():
        raise FileExistsError("Use a fresh working directory for allocation fitting.")
    t=time.monotonic()
    processes={}
    for name in NETS:
        with (ROOT/(name+".solver.log")).open("w") as out:
            processes[name]=subprocess.Popen([sys.executable,"-B","-u",str(ROOT/"fixed_network.py"),name],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
    try:
        pdd=np.empty((200,4,20))
        print("Started DU05, MDU and PDD with 25.6 Mbit fixed payloads",flush=True)
        with mp.get_context("spawn").Pool(4) as pool:
            for i,a in enumerate(pool.imap(solve, data["channels"]),1):
                pdd[i-1]=a
                if i==1 or i%10==0:
                    print(f"PDD solved {i}/200 channels in {time.monotonic()-t:.1f} s",flush=True)
                    for name,p in processes.items():
                        if p.poll() not in (None,0):
                            raise RuntimeError("Read "+name+".solver.log")
        report["methods"]["PDD"]=score(data,"PDD",pdd)
    finally:
        for name,p in processes.items():
            if p.wait():
                print("Check "+name+".solver.log",flush=True)
    import fixed_network as net
    net.torch.set_num_threads(1)
    for name,p in processes.items():
        if p.returncode:
            raise RuntimeError("Read "+name+".solver.log")
        arr=net.predict(name,data["channels"])
        stats=score(data,name,arr)
        with (SOLVER/(net.slug(name)+"_test.csv")).open() as f:
            test=list(csv.DictReader(f))
        if len(test)!=300 or int(test[-1]["iteration"])!=300:
            raise RuntimeError("Incomplete test stream")
        # Channel 51 is the first held-out test realization in both solvers.
        np.testing.assert_allclose(stats["round51_s"],float(test[-1]["round51_s"]),rtol=1e-5)
        stats["mean128_s"]=float(test[-1]["mean_test_s"])
        report["methods"][name]=stats
    np.savez(ROOT/"allocations.tmp.npz",**data)
    (ROOT/"allocations.tmp.npz").replace(ROOT/"allocations.npz")
    (ROOT/"solver_report.json").write_text(json.dumps(report,indent=2))
    print(f"All solver outputs saved after {time.monotonic()-t:.1f} s",flush=True)

if __name__=="__main__":
    run()
