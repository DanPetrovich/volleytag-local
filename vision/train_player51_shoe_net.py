"""Train only on a private manifest of reviewed development frames and footwear labels."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from player51_shoe_net import FORMAT, SIZE, network, patch, predict


def prepare(manifest):
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty list of development frames")
    seen = set()
    xs, labels, times, sources, held = [], [], [], [], []
    for row in rows:
        path = manifest.parent/row["image"]
        if row["split"] not in ("train", "validation") or row.get("frozen_test"):
            raise ValueError("only development data allowed")
        image = cv2.imread(str(path))
        if image is None or not row["samples"]:
            raise ValueError("expected a readable, annotated frame")
        digest = hashlib.sha256(image).digest()
        if digest in seen:
            raise ValueError("duplicate training frame")
        seen.add(digest)
        for sample in row["samples"]:
            xs.append(patch(image, sample["box"]))
            labels.append(sample["label"])
            times.append(row["time_s"])
            sources.append(row["sequence"])
            held.append(row["split"] == "validation")
    return dict(x=np.asarray(xs), y=np.asarray(labels), time_s=np.asarray(times),
                source=np.asarray(sources), validation=np.asarray(held))


def validate(data):
    x, y = data["x"], data["y"]
    held, t, source = data["validation"], data["time_s"], data["source"]
    if (not len(x) or x.dtype != np.uint8 or x.shape != (len(x), SIZE[1], SIZE[0], 3)
            or any(v.shape != (len(x),) for v in (held, t, source, y))
            or held.dtype != np.bool_ or not np.isfinite(t).all() or t.min() < 0
            or not np.isin(y, [0, 1]).all()):
        raise ValueError("invalid footwear examples")
    for s in np.unique(source):
        train, val = (source == s) & ~held, (source == s) & held
        if any(len(np.unique(y[split])) != 2 for split in (train, val)):
            raise ValueError("supply positives and negatives in each development split")
        if t[val].min()-t[train].max() < 8:
            raise ValueError("validation must start at least 8 s after training in each sequence")


def augment(x):
    """Vary the camera response across patches while preserving local shoe shape."""
    n = len(x)

    def noise(channels=1):
        return torch.rand(n, channels, 1, 1)*2-1

    x = torch.where(noise() > 0, x.flip(3), x)
    warmth = noise()*.9 + .35
    x = x * (1 + noise()*.16 + noise(3)*.065) + noise()*.06
    x = x + noise(3)*.045 + warmth*torch.tensor([-.055, -.025, .135])[None, :, None, None]
    x = x + (x-x.mean(1, keepdim=True))*noise()*.30
    return (x + .012*torch.randn_like(x)).clamp(0, 1)


def fit(data, *, epochs, seed, full):
    validate(data)
    if epochs <= 0:
        raise ValueError("positive epoch count required")
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = network().to(memory_format=torch.channels_last)
    keep = np.ones(len(data["x"]), dtype=bool) if full else ~data["validation"]
    images = torch.from_numpy(data["x"][keep]).permute(0, 3, 1, 2).float()/255.
    labels = torch.from_numpy(data["y"][keep]).float()
    pos, neg = [torch.where(labels == label)[0] for label in (1, 0)]
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.0002)
    steps = max(4, (len(pos)+15)//16)
    for epoch in range(epochs):
        for _ in range(steps):
            indices = torch.cat([pool[torch.randint(len(pool), (n,))]
                                 for pool, n in ((pos, 32), (neg, 96))])
            batch = augment(images[indices])
            logits = model(batch.contiguous(memory_format=torch.channels_last))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels[indices])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
    return model.eval(), dict(positives=len(pos), negatives=len(neg), epochs=epochs, seed=seed,
                              full_development=full, parameters=sum(p.numel() for p in model.parameters()))


def validation_counts(model, data):
    """Crop classification at 0.5, independent of the player tracker's decision thresholds."""
    mask = data["validation"]
    expected = data["y"][mask] == 1
    predicted = np.asarray(predict(model, data["x"][mask])) >= .5
    return dict(tp=int((expected & predicted).sum()), tn=int((~expected & ~predicted).sum()),
                fp=int((~expected & predicted).sum()), fn=int((expected & ~predicted).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=23)
    parser.add_argument("--seed", type=int, default=51)
    parser.add_argument("--full-development", action="store_true",
                        help="Include development validation examples after the sanity check")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    data = prepare(args.manifest)
    start = time.monotonic()
    model, meta = fit(data, epochs=args.epochs, seed=args.seed, full=args.full_development)
    if not args.full_development:
        meta["validation_crops"] = validation_counts(model, data)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as handle:
        torch.save(dict(schema=FORMAT, weights=model.state_dict(), meta=meta), handle)
    print(json.dumps(dict(**meta, training_seconds=round(time.monotonic()-start, 2))))


if __name__ == "__main__":
    main()
