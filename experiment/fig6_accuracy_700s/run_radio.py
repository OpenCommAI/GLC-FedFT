"""Optional Figure 6 wireless-policy checks and recomputation using shared Figure 5 code."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SRC = ROOT/'radio'
SHARED = ROOT.parent/'fig5_latency_300'/'solver'
INPUTS = ROOT/'inputs'
sys.dont_write_bytecode = True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k] = '1'
os.environ.update(MKL_THREADING_LAYER='SEQUENTIAL', CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
import numpy as np


def assemble(dst, shared):
    shutil.copytree(SRC, dst, ignore=shutil.ignore_patterns('__pycache__','shared.json'))
    for rel, spec in json.loads((SRC/'shared.json').read_bytes()).items():
        src = shared/spec['file']
        if hashlib.sha256(src.read_bytes()).hexdigest() != spec['sha256']:
            raise ValueError(f'Figure 5 dependency differs: {src}')
        file = dst/rel
        file.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, file)


def verify(dst):
    sys.path[:0] = [str(dst), str(ROOT/'training')]
    from policies import inputs
    from pdd_midpace import _case, _source
    from protocol import METHODS, PLANS, POLICY_DIGESTS
    _source()
    common = inputs()
    for method in METHODS:
        path = INPUTS/PLANS[method]
        if hashlib.sha256(path.read_bytes()).hexdigest() != POLICY_DIGESTS[path.name]:
            raise ValueError(f'Changed allocation file {path}')
        with np.load(path,allow_pickle=False) as data:
            for k,v in common.items():
                np.testing.assert_array_equal(data[k][:len(v)], v)
            z, b, fp, fg, latency = [data[method+'_'+k] for k in ('z','b_hz','fp_ghz','fg_ghz','latency')]
            actual = [_case(h).score(mask,bw,p,g) for h,mask,bw,p,g in
                      zip(data['channels'],z,b,fp,fg,strict=True)]
            np.testing.assert_allclose(actual,latency,rtol=1e-9,atol=1e-10)
            print(f'{method}: verified all {len(actual)} modeled delays',flush=True)


def compare(generated, reference):
    with np.load(generated,allow_pickle=False) as a, np.load(reference,allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            raise ValueError(f'Inconsistent allocation fields: {generated}')
        for field in a.files:
            if field.endswith('_z') or field in ('bits','rounds','fmax','ranks'):
                np.testing.assert_array_equal(a[field], b[field])
            else:
                np.testing.assert_allclose(a[field],b[field],rtol=3e-5,atol=1e-8,err_msg=field)
    print('Matched', reference.name,flush=True)


def fit(dst):
    # Keep the fitted and reference schedules separate and compare each stage.
    shutil.copyfile(INPUTS/'original_plan.npz', dst/'original_plan.npz')
    shutil.copyfile(INPUTS/'original_mdu.npz', dst/'mdu_plan.npz')
    for script, name, reference in [('policies','base','original_plan.npz'),
                                     ('extend_mdu','mdu','original_mdu.npz'),
                                     ('extend_pdd','pdd','original_pdd.npz')]:
        subprocess.run([sys.executable,'-u','-B',str(dst/(script+'.py'))],cwd=dst,check=True)
        plan = dst/('fit_'+name+'.npz')
        (dst/'allocations.npz').rename(plan)
        if (dst/'plan.json').exists():
            (dst/'plan.json').rename(dst/('fit_'+name+'.json'))
        compare(plan,INPUTS/reference)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['check','smoke','fit'])
    p.add_argument('--shared',type=Path,default=SHARED)
    p.add_argument('--work',type=Path,default=ROOT/'work'/'radio')
    args = p.parse_args()
    if args.command == 'fit':
        dst = args.work.resolve()
        if dst.exists():
            raise SystemExit('Use a fresh --work directory for a new fit.')
        assemble(dst,args.shared)
        verify(dst)
        fit(dst)
    else:
        with tempfile.TemporaryDirectory(prefix='fig6_radio_') as tmp:
            dst = Path(tmp)/'radio'
            assemble(dst,args.shared)
            verify(dst)
            if args.command == 'smoke':
                for program in (['fixed_network.py','--check'],['pdd_midpace.py']):
                    subprocess.run([sys.executable,'-B',*program],cwd=dst,check=True)
