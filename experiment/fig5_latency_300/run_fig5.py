"""Run the selected Fig. 5 jobs in isolation, or just render the saved curves."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "solver"
FIG = ROOT / "figures"
JOBS = {
    "optimal": ["run_optimum.py"],
    "pdd": ["resume_run.py"],
    "du": ["run_selected.py"],
    "mdu": ["train_stable.py", "MDU-PDD", "--device", "cpu"],
    "tns": ["train_tns_channel.py", "TNS", "--device", "cpu"],
}


def prepare(job, path):
    """Restore the relative paths used by the training code without name collisions."""
    shutil.copytree(SRC / "common", path)
    shutil.copytree(SRC / job, path, dirs_exist_ok=True)
    if job in ("pdd", "du", "mdu"):
        models = path / "legacy_src"
        models.mkdir()
        files = ["PDD.py"] if job == "pdd" else [
            "unfolding_allnetwork.py", "unfolding_allnetwork_meta.py"]
        for name in ["dotdic.py", *files]:
            shutil.copy2(SRC / "models" / name, models / name)


def execute(path, command):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    subprocess.run([sys.executable, "-B", "-u", *command], cwd=path, env=env, check=True)


def plot(folder):
    for name in ("plot.py", "plot_fig5.m"):
        shutil.copy2(FIG / name, folder / name)
    execute(folder, ["plot.py"])
    print("Figures:", folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plot", "all", *JOBS, "collect"], nargs="?",
                        default="plot", help="plot uses saved measurements; all runs all five jobs")
    parser.add_argument("--work", type=Path, default=ROOT / "work", help="experiment output directory")
    args = parser.parse_args()
    work = args.work.resolve()
    if work == ROOT or work == SRC or SRC in work.parents or work == FIG or FIG in work.parents:
        parser.error("Choose a work directory outside the source and reference folders.")
    if args.action == "plot":
        out = work / "reference"
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(FIG / "curves.csv", out / "curves.csv")
        plot(out)
        return

    jobs = list(JOBS) if args.action == "all" else ([args.action] if args.action in JOBS else [])
    if "pdd" in jobs and not sys.platform.startswith("linux"):
        parser.error("PDD uses Linux fork and CPU affinity. Use the Linux server for this job.")
    for job in jobs:
        if (work / job).exists():
            parser.error(f"{work / job} already exists. Choose a new --work directory.")
    for job in jobs:
        print("Running", job, flush=True)
        prepare(job, work / job)
        execute(work / job, JOBS[job])

    if args.action in ("all", "collect"):
        from collect_curves import aggregate
        out = work / "figures"
        out.mkdir(parents=True, exist_ok=True)
        aggregate({j: work / j for j in JOBS}, out / "curves.csv")
        plot(out)


if __name__ == "__main__":
    main()
