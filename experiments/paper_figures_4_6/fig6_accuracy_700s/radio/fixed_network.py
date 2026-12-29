"""Fit the two published-in-figure policies again, with a common 25.6 Mbit objective."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

BASE = Path(__file__).resolve().parent
SOLVER = BASE / "solver"
sys.path.insert(0, str(SOLVER))
from rank_fig5_model import HeldOutRound
import train_stable as du
import mdu_train_stable as mdu

SPECS = {"DU-PDD": (du, .000467, .5), "MDU-PDD": (mdu, .01, .6)}
BITS = 25_600_000

def configure(method):
    mod, lr, threshold = SPECS[method]
    prob = HeldOutRound()
    for bits in (prob.upload_bits, prob.download_bits):
        np.testing.assert_array_equal(bits, np.full(20, BITS))
    if (mod.L, mod.K, mod.BATCH, mod.STEPS, mod.MIN_SELECTED, du.DU_COMPUTE_TEMPERATURE) != (50,20,128,300,5,2):
        raise RuntimeError("Unexpected unfolded solver settings")
    mod.TRIALS = [(lr,False)]
    mod.HORIZONS = [300]
    mod.HASH_FILES[0] = Path(mod.__file__).name
    return mod,prob

def build(method, prob):
    mod = SPECS[method][0]
    args = (mod.DotDic(prob.scenario), mod.DotDic(prob.training), prob.fmax)
    if method == "MDU-PDD":
        return mod.DeepUnfoldedPDDMeta(*args, 50, prob.budget, hidden_dim=32)
    return mod.DeepUnfoldedPDD(*args, 0., torch.zeros(20), 50, prob.budget, hidden_dim=32)

def slug(method):
    return method.lower().replace("-", "_")

def train(method):
    mod, prob = configure(method)
    cpu = torch.device("cpu")
    if method == "DU-PDD":
        # The original DU05 script activates the two-stage scheduler via this callback.
        mod.run(method, cpu, on_validation=lambda rows: True)
    else:
        mod.run(method, cpu)
    name = slug(method)
    path = SOLVER / (name+"_protocol.json")
    info = json.loads(path.read_text())
    with (SOLVER / (name+"_validation.csv")).open() as f:
        rates = np.array([float(r["actual_lr"]) for r in csv.DictReader(f)])
    if method == "DU-PDD":
        np.testing.assert_allclose(rates[:9], .005, rtol=1e-9)
        np.testing.assert_allclose(rates[[9,89]], [.000467,.00003],rtol=1e-9)
        info.update(first_updates=9, previous_lr=.005, compute_temperature=2.,fast_cosine=80,tail_peak=.00003)
    else:
        np.testing.assert_allclose(rates[0],.01)
    if len(rates)!=300 or not np.isfinite(rates).all():
        raise ValueError("Unexpected training schedule")
    info.update(initial_lr=float(rates[0]),selection="Frozen configuration from the supplied figure. No new hyperparameter search.",
                hard_threshold=SPECS[method][2],cpu_floor=.055, upload_bits=BITS,download_bits=BITS,
                weights_sha256=mod.digest(name+"_final.pt"))
    path.write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(method,"verified all 300 optimizer steps and fixed-size training",flush=True)

@torch.no_grad()
def predict(method, channels):
    mod, prob = configure(method)
    name = slug(method)
    info = json.loads((SOLVER/(name+"_protocol.json")).read_text())
    if (info["trials"] != [[SPECS[method][1],False]] or info["minimum_selected"]!=5 or
        info["upload_bits"]!=BITS or info["download_bits"]!=BITS or
        info["weights_sha256"]!=mod.digest(name+"_final.pt")):
        raise RuntimeError("Invalid trained policy")
    model = build(method,prob)
    model.load_state_dict(torch.load(SOLVER/(name+"_final.pt"), map_location="cpu", weights_only=True))
    model.eval()
    h=torch.as_tensor(channels,dtype=torch.float32)
    a,_,_=mod.forward([model],h,torch.zeros((1,1,1),dtype=torch.bool),method=="MDU-PDD",
                      torch.tensor(prob.fmax,dtype=torch.float32),prob.budget,False)
    return np.stack([t[0].double().numpy() for t in a],axis=1)

def smoke():
    torch.set_num_threads(1)
    for method in SPECS:
        mod, prob = configure(method)
        torch.manual_seed(42)
        model = build(method,prob)
        h = torch.tensor(np.load(SOLVER/"test128.npy")[:8],dtype=torch.float32)
        cap = torch.tensor(prob.fmax,dtype=torch.float32)
        bits = torch.tensor(prob.upload_bits,dtype=torch.float32)
        args=([model],h,torch.zeros((1,1,1),dtype=torch.bool),method=="MDU-PDD",cap,prob.budget)
        a,d,_ = mod.forward(*args,True)
        _,loss = mod.objective(a,d,h,cap,bits,args[3],prob.budget)
        loss.sum().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
        with torch.no_grad():
            a,d,_ = mod.forward(*args,False)
            actual=mod.objective(a,d,h,cap,bits,args[3],prob.budget)[0].item()
        import pdd_midpace
        expected=np.mean([pdd_midpace._case(channel.numpy()).score(x[0].astype(bool),*x[1:])
                          for channel,x in zip(h, np.stack([v[0].double().numpy() for v in a],axis=1))])
        np.testing.assert_allclose(actual,expected,rtol=2e-6)
        print(method,"fixed-payload forward, backward and Eq. 13 verified",flush=True)

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:
        smoke()
    else:
        train(sys.argv[1])
