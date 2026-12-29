"""Enumerate subsets for the five-uploader minimum on each channel."""
import json,hashlib
from rank_fig5_model import HERE,HeldOutRound

if __name__ == "__main__":
    results=[]
    for index in range(128):
        instance=HeldOutRound(index)
        assert instance.personal_work==600_000_000 and instance.global_work==800_000_000
        results.append(dict(index=index,five=instance.optimum(5)))
        if index==0 or (index+1)%8==0:print("Optimum",index+1,"/128",flush=True)
    names=["rank_fig5_model.py","config/config_1.json","config/config_2.json",
           "test_channel.json","test128.npy","run_optimum.py"]
    hashes={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in names}
    (HERE/"exhaustive.json").write_text(json.dumps(dict(scenarios=results,source_hashes=hashes),indent=1))
