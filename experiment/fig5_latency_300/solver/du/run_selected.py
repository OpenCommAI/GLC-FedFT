"""Single DU-PDD configuration selected for Fig. 5, no ablation sweep."""
import torch
import train_stable as trainer

if __name__ == "__main__":
    trainer.TRIALS = [(0.000467, False)]
    trainer.HORIZONS = [trainer.STEPS]
    trainer.HASH_FILES.append("run_selected.py")
    # The callback turns on the original schedule and accepts this single run.
    trainer.run("DU-PDD", torch.device("cpu"), on_validation=lambda rows: True)
