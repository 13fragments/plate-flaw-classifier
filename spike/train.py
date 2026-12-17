"""Train the small network with three seeds and the simple model. Only the development field gives scores here."""
import json
import sys
import time

import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import nn

from data_set import DATA, STAR, compare, fields, load_plate, star_weights

EPOCHS, BATCH, LIMIT = 12, 256, 8000
ROUNDS = {"first": "abcd", "second": "abcdefgh"}  # the training fields of each model


def network():
    def block(a, b, stride):
        return [nn.Conv2d(a, a, 3, stride, 1, groups=a, bias=False), nn.BatchNorm2d(a), nn.ReLU(), nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU()]
    return nn.Sequential(nn.Conv2d(1, 24, 3, 1, 1, bias=False), nn.BatchNorm2d(24), nn.ReLU(), *block(24, 48, 2), *block(48, 64, 1), *block(64, 96, 2), *block(96, 128, 2),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, 1))


def to_input(patches):
    return torch.from_numpy(patches.astype("float32") / 16)[:, None].to(memory_format=torch.channels_last)  # 5 times faster on a processor


def predict(model, patches):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(to_input(patches[i:i + 256])).numpy()[:, 0] for i in range(0, len(patches), 256)])


def training_set(names, seed=0):
    """Take the flaws of each plate, and as many stars with the same brightness distribution."""
    random, images, features, labels = np.random.default_rng(seed), [], [], []
    for name in names:
        for plate in fields()[name]["images"]:
            p = load_plate(plate)
            weight, usable = star_weights(p)
            if not usable.any():
                continue  # the plate shows another part of the sky than its entry in the archive says, so it has no labels
            flaw = np.flatnonzero(usable)
            flaw = random.choice(flaw, min(len(flaw), LIMIT), replace=False)
            star = random.choice(len(weight), min(len(flaw), int((weight > 0).sum())), replace=False, p=weight / weight.sum())
            take = np.concatenate([star, flaw])
            images.append(p["patches"][take]), features.append(p["features"][take]), labels.append(p["label"][take])
    return np.concatenate(images), np.concatenate(features), np.concatenate(labels)


def fit(data, target, seed, device="cpu", report=None):
    """Train one network and return its weights on the processor. Call the report function after each third epoch."""
    torch.manual_seed(seed)
    model, data, target = network().to(device, memory_format=torch.channels_last), data.to(device), target.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), 3e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, EPOCHS * (len(data) // BATCH))
    for epoch in range(EPOCHS):
        model.train()
        start, total = time.time(), 0.0
        for batch in torch.randperm(len(data))[:len(data) // BATCH * BATCH].split(BATCH):
            x = data[batch.to(device)]
            x = torch.rot90(x, int(torch.randint(4, (1,))), (2, 3))
            x = (x.flip(2) if torch.rand(1) < 0.5 else x).contiguous(memory_format=torch.channels_last)
            loss = nn.functional.binary_cross_entropy_with_logits(model(x)[:, 0], target[batch.to(device)])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item()
        if report and epoch % 3 == 2:
            report(model, epoch + 1, total / (len(data) // BATCH), start)
    return {k: v.cpu() for k, v in model.state_dict().items()}


if __name__ == "__main__":
    torch.set_num_threads(4)
    name = sys.argv[1]
    out = DATA / "models" / name
    out.mkdir(parents=True, exist_ok=True)
    images, features, labels = training_set([f"train_{letter}" for letter in ROUNDS[name]])
    development = [load_plate(p) for p in fields()["development"]["images"]]
    print("training cutouts", len(labels), "stars", int((labels == STAR).sum()), "parameters", sum(p.numel() for p in network().parameters()), flush=True)
    results = {}
    simple = HistGradientBoostingClassifier(random_state=0, max_iter=300).fit(features, labels)
    joblib.dump(simple, out / "simple.joblib")
    results["simple"] = compare(development, [simple.decision_function(p["features"]) for p in development])
    print("simple ratio %.3f" % results["simple"]["ratio"], flush=True)
    data, target = to_input(images), torch.from_numpy(labels.astype("float32"))
    for seed in range(3):
        def report(model, epoch, loss, start, seed=seed):
            results[f"network_{seed}"] = r = compare(development, [predict(model, p["patches"]) for p in development])
            print("seed", seed, "epoch", epoch, "loss %.4f" % loss, "ratio %.3f" % r["ratio"], round(time.time() - start), "s", flush=True)
        torch.save(fit(data, target, seed, report=report), out / f"network_{seed}.pt")
    (out / "development.json").write_text(json.dumps(results, indent=1))
