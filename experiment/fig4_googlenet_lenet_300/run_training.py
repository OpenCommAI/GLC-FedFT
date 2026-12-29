"""Run one original Fig. 4 training entry point in an isolated Linux work directory."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SERVER = Path("/data/hackx/wax/final_optimized_1103/experiments/googlenet_lenet")
CONT = "fig4_continue_300_20261214"
COSINE = "feddpa_cosine_300_20261214"


def inputs(method, source, work):
    """Map read-only inputs and shared code to the layout of the original run."""
    fed = method == "feddpa"
    family = "feddpa" if fed else "googlenet"
    parent = work / family
    sub = "runtime" if fed else "g"
    runtime = parent / sub
    base = source / (COSINE if fed else CONT)
    control = source / CONT / "f/runs/feddpa"
    links = {runtime / p.name: p for p in (HERE / family).glob("*.py")}
    shared = ["legacy_data.py", "models.py"]
    for name in shared:
        links[runtime / name] = HERE.parent / name
    links[runtime / "inputs"] = base / sub / "inputs"
    required = [base / sub / "inputs" / name for name in ("paths.json", "random_student.pt")]
    if fed:
        links[parent / "historical_expected.json"] = base / "historical_expected.json"
        required.extend(control / name for name in
                        ("config.json", "report.json", "metrics.json", "round_000_evaluation.json"))
    else:
        links[parent / "parents.json"] = base / "parents.json"
        links[parent / "parents"] = base / "parents"
        required.extend(base / sub / "inputs" / n for n in ("data_protocol.json", "reference_config.json"))
        required.append(base / "parents" / method / "metrics.json")
        if method == "local":
            links[parent / "local_students_200.npz"] = base / "local_students_200.npz"
        else:
            required.append(base / "parents" / method / "progress.pt")
    missing = [str(p) for p in [*links.values(), *required] if not p.exists()]
    if missing:
        raise FileNotFoundError("Original run inputs required:\n" + "\n".join(missing))
    return runtime, links, control


def export_results(work):
    """Join the three continuations and the cosine run. Keep the original table intact."""
    from plot_baselines import HERE as figures
    if (work / "figures").resolve() == figures.resolve():
        raise ValueError("Choose a separate work directory")
    with (figures / "comparison_metrics_four.csv").open(encoding="utf-8-sig", newline="") as f:
        previous = {(r["method"], int(r["round"])): (float(r["test_ce"]), float(r["test_accuracy"]))
                    for r in csv.DictReader(f) if r["method"] in ("local", "fixed")}
    out = []
    for method in ("local", "fixed", "feddpa_cosine"):
        fed = method == "feddpa_cosine"
        run = work / ("feddpa/runtime/runs/feddpa" if fed else "googlenet/g/runs/" + method)
        rows = json.loads((run / "metrics.json").read_bytes())
        if [r["round"] for r in rows] != list(range(1, 301)):
            raise ValueError(f"Missing or unordered rounds for {method}")
        if fed:
            z = json.loads((run / "round_000_evaluation.json").read_bytes())["test"]["client_macro"]
            start = z["loss"], z["accuracy"]
        else:
            start = previous[method, 0]
        out.append((method, 0, *start))
        for i, r in enumerate(rows, 1):
            if fed:
                if r["profile"] != method:
                    raise ValueError("Expected the FedDPA cosine run")
                test = r["test"]["client_macro"]
                scores = test["loss"], test["accuracy"]
            else:
                scores = r["local_test_loss"], r["local_test_accuracy"]
                if i <= 200 and any(abs(a-b) > 1e-9 for a, b in zip(scores, previous[method, i])):
                    raise ValueError(f"Different parent at {method} round {i}")
            if not math.isfinite(scores[0]) or not 0 <= scores[1] <= 1:
                raise ValueError(f"Invalid metrics at {method} round {i}")
            out.append((method, i, *scores))
    folder = work / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    table = folder / "comparison_metrics_three.csv"
    if table.is_symlink():
        raise ValueError("Expected a regular output file")
    with table.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("method", "round", "test_ce", "test_accuracy"))
        writer.writerows(out)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("local", "fixed", "feddpa", "plot"))
    parser.add_argument("--source-root", type=Path, default=SERVER)
    parser.add_argument("--work-dir", type=Path, default=HERE / "work")
    parser.add_argument("--resume", action="store_true", help="Resume a checkpoint inside --work-dir")
    args = parser.parse_args()
    if args.method == "plot":
        import plot_baselines as fig
        fig.HERE = export_results(args.work_dir.resolve())
        fig.render()
        return
    if not sys.platform.startswith("linux"):
        parser.error("Use Linux with CUDA for training. For plotting run plot_baselines.py.")
    source, work = args.source_root.resolve(), args.work_dir.resolve()
    runtime, links, control = inputs(args.method, source, work)
    output = runtime / "runs" / args.method
    if output.resolve() != output or any((source / name) in output.parents for name in (COSINE, CONT)):
        parser.error("Choose an isolated work directory outside the original runs.")
    import torch
    if not torch.cuda.is_available():
        parser.error("CUDA device required")
    runtime.mkdir(parents=True, exist_ok=True)
    for link, original in links.items():
        if link.is_symlink() and link.resolve() == original.resolve():
            continue
        link.symlink_to(original, target_is_directory=original.is_dir())
    sys.path.insert(0, str(runtime))
    # Only relocate the isolated run directory. Keep data, budget and checkpoint checks intact.
    if args.method == "feddpa":
        import train_feddpa as job
        job.ROOT = job.EXPECTED_ROOT = runtime
        job.CONTROL = control
    else:
        import common
        common.ROOT = common.EXPECTED_ROOT = runtime
        import train_baselines as job
    job.run(argparse.Namespace(profile=args.method, output_dir=str(output), device="cuda:0",
                               rounds=300, resume=args.resume, check_only=False))


if __name__ == "__main__":
    main()
