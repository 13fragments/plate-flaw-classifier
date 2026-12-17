"""Train single seeds of the second model on the graphics processor of a Mac, from an exported training set.

Export on the server: python3 train_remaining_seeds.py export. Train on the Mac: python3 train_remaining_seeds.py 1 2
"""
import sys
import time

import numpy as np
import torch

from data_set import DATA
from train import ROUNDS, fit, to_input, training_set

FILE = DATA / "training_second.npz"

if __name__ == "__main__":
    if sys.argv[1] == "export":
        images, _, labels = training_set([f"train_{letter}" for letter in ROUNDS["second"]])
        np.savez(FILE, images=images, labels=labels)
        print("cutouts", len(labels), "stars", int(labels.sum()))
    else:
        file = np.load(FILE)
        data, target = to_input(file["images"]), torch.from_numpy(file["labels"].astype("float32"))
        for seed in map(int, sys.argv[1:]):
            start = time.time()
            weights = fit(data, target, seed, "mps", lambda m, epoch, loss, _: print("seed", seed, "epoch", epoch, "loss %.4f" % loss, round(time.time() - start), "s", flush=True))
            (DATA / "models" / "second").mkdir(parents=True, exist_ok=True)
            torch.save(weights, DATA / "models" / "second" / f"network_{seed}.pt")
