"""Use the final Figure 6 training recipe, measurements and MATLAB plot."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'training'))
sys.dont_write_bytecode = True
from measure import collect, validate, digest, read, check, INPUTS
from protocol import METHODS, PLANS
from prepare_data import RUN_ID

SERVER_DATA = Path('/home/hackx/wax/FedFT_optimization_1109/datasets')
FIGURES = ROOT/'figures'


def copy_once(src, dst):
    if dst.exists():
        check(digest(src) == digest(dst), f'Changed input {dst}. Use a new --work folder.')
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)


def prepare(args, env):
    if os.name != 'posix':
        raise SystemExit('Use Linux or WSL with CUDA for the original training workers. Plotting also works on Windows.')
    datasets = (args.datasets or (SERVER_DATA if SERVER_DATA.exists() else ROOT/'datasets')).resolve()
    project = args.work/'project'
    run = args.work/'training'
    expected = read(INPUTS/'input_manifest.json')
    for name, info in expected.items():
        source = (ROOT/'project'/name if name == 'LoRA_data_v3.py'
                  else datasets/Path(name).relative_to('datasets'))
        check(source.is_file(), f'Missing {source}. Set --datasets to the folder containing CIFAR10 and googlenet_cinic10.pth.')
        check(source.stat().st_size == info['bytes'] and digest(source) == info['sha256'], f'Wrong input {source}')
    for src in (ROOT/'project').rglob('*.py'):
        copy_once(src, project/src.relative_to(ROOT/'project'))
    if not (project/'datasets').exists():
        (project/'datasets').symlink_to(datasets, target_is_directory=True)
    check((project/'datasets').resolve() == datasets, 'Changed --datasets for an existing run')
    for src in (ROOT/'training').glob('*.py'):
        if src.name != 'measure.py':
            copy_once(src, run/src.name)
    for name in PLANS.values():
        copy_once(INPUTS/name, run/name)
    reference = read(INPUTS/'data_audit.json')
    if args.cache:
        for name, expected_hash in reference['sha256'].items():
            src = args.cache/name
            check(digest(src) == expected_hash, f'Different cached split {src}')
            copy_once(src, run/'cache'/RUN_ID/name)
        copy_once(INPUTS/'data_audit.json', run/'data_audit.json')
    # The original preparer generates the split from scratch if no cache was supplied.
    subprocess.run([sys.executable,'-B','-u',str(run/'prepare_data.py')], cwd=project,
                   env=dict(env, CUDA_VISIBLE_DEVICES=''), check=True)
    audit = read(run/'data_audit.json')
    for key in reference:
        if key != 'sha256':
            check(audit[key] == reference[key], f'Split differs from the paper in {key}')
    if audit['sha256'] != reference['sha256']:
        print('Class counts match. Rebuilt cache files have different hashes. Use --cache for byte identity.')
    return project, run


def train(args):
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               RUN_ID=RUN_ID, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg',
               CUDA_VISIBLE_DEVICES=args.gpu, SHARED_GPU='1')
    project, run = prepare(args, env)
    if args.command == 'prepare':
        return
    for method in METHODS if args.method == 'all' else [args.method]:
        target = run/'results'/method
        cmd = [sys.executable,'-B','-u',str(run/'train.py'),'--method',method,'--device','cuda:0']
        if args.resume:
            if (target/'status.json').exists() and read(target/'status.json')['completed']:
                print('Already finished:', method)
                continue
            if (target/'checkpoint.pt').is_file():
                cmd.append('--resume')
        subprocess.run(cmd, cwd=project, env=env, check=True)
    if args.method == 'all':
        export(args.work)


def export(work):
    dest = work/'figures'
    collect(work/'training/results', dest)
    shutil.copyfile(FIGURES/'plot_fig6.m', dest/'plot_fig6.m')
    print('New run:', dest)


def plot(work, new):
    if new:
        dest = work/'figures'
        validate(dest/'curves.csv')
    else:
        validate(FIGURES/'curves.csv')
        dest = work/'paper'
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(FIGURES/'curves.csv', dest/'curves.csv')
    shutil.copyfile(FIGURES/'plot_fig6.m', dest/'plot_fig6.m')
    exe = os.getenv('MATLAB_EXE') or shutil.which('matlab')
    if not exe:
        raise SystemExit(f'Run plot_fig6 in MATLAB in {dest}, or set MATLAB_EXE.')
    flags = ['-wait'] if os.name == 'nt' else []
    subprocess.run([exe,*flags,'-noFigureWindows','-nosplash','-batch','plot_fig6;'], cwd=dest, check=True)
    print('Exported:', dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['check','plot','prepare','train','collect'])
    p.add_argument('--work',type=Path,default=ROOT/'work')
    p.add_argument('--datasets',type=Path,help='Parent of CIFAR10/ and googlenet_cinic10.pth')
    p.add_argument('--cache',type=Path,help='Existing alpha050_seed42 folder with 61 verified PKL files')
    p.add_argument('--method',choices=['all',*METHODS],default='all')
    p.add_argument('--gpu',default=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0],
                   help='One GPU index or UUID visible to the worker')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--new',action='store_true',help='Plot the newly collected results in --work/figures')
    args = p.parse_args()
    args.work = args.work.resolve()
    if args.new and args.command != 'plot':
        p.error('--new is for plot only')
    check(args.work != ROOT, 'Use a separate work directory')
    if args.command == 'plot':
        plot(args.work,args.new)
    elif args.command == 'collect':
        export(args.work)
    else:
        validate(FIGURES/'curves.csv')
        if args.command != 'check':
            check(',' not in args.gpu and args.gpu.strip(), 'Choose one GPU')
            train(args)


if __name__ == '__main__':
    main()
