"""Train the optional jersey reader from reviewed local torso crops."""

import argparse
import json
from pathlib import Path

from player51_number import FORMAT, LABELS, SIZE, network, predict


def augment(gray, rng):
    import cv2
    import numpy as np

    result = np.empty_like(gray)
    for i, patch in enumerate(gray):
        m = cv2.getRotationMatrix2D((19.5, 17.5), rng.uniform(-12, 12), rng.uniform(.78, 1.18))
        m[:, 2] += rng.uniform(-3, 3, 2)
        m[0, 0] *= rng.uniform(.88, 1.12)
        x = cv2.warpAffine(patch, m, SIZE, borderMode=cv2.BORDER_REPLICATE)
        if rng.random() < .35:
            x = cv2.GaussianBlur(x, (3, 3), rng.uniform(.3, .9))
        x = x.astype("float32")*rng.uniform(.7, 1.4) + rng.uniform(-20, 20)
        result[i] = np.clip(x + rng.normal(0, 3, x.shape), 0, 255)
    return result


def train(x, y, epochs, seed=51, log=None):
    import numpy as np
    import torch

    if set(y.tolist()) != set(range(len(LABELS))):
        raise ValueError("all jersey classes required for training")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0002)
    weights = torch.tensor((len(y)/np.bincount(y))**.45, dtype=torch.float32)
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(y))
        for start in range(0, len(y), 64):
            ids = order[start:start+64]
            images = torch.from_numpy(augment(x[ids], rng)).float().unsqueeze(1)/255.
            scores = model(images)
            loss = torch.nn.functional.cross_entropy(scores, torch.from_numpy(y[ids]), weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        if log:
            log(model.eval(), epoch+1)
    return model.eval()


def prepare(manifest):
    """Read annotated frames or a private cache of patches from those frames."""
    import numpy as np

    if manifest.suffix == ".npz":
        with np.load(manifest, allow_pickle=False) as cache:
            return {k: cache[k] for k in ("x", "y", "validation", "time_s", "source", "frozen_test")}

    import cv2
    from player51_number import patch

    rows = json.loads(manifest.read_text(encoding="utf-8"))
    crops, labels, held, times, sources = [], [], [], [], []
    for row in rows:
        if row.get("frozen_test") or row["split"] not in ("train", "validation"):
            raise ValueError("use only development frames")
        frame = cv2.imread(str(manifest.parent/row["image"]))
        if frame is None or not row["samples"]:
            raise ValueError("expected an annotated image")
        for sample in row["samples"]:
            crops.append(patch(frame, sample["box"]))
            labels.append(LABELS.index(sample["label"]))
            held.append(row["split"] == "validation")
            times.append(row["time_s"])
            sources.append(row["sequence"])
    return dict(x=np.asarray(crops), y=np.asarray(labels), validation=np.asarray(held),
                time_s=np.asarray(times), source=np.asarray(sources), frozen_test=False)


def validate(data):
    import numpy as np

    x, y = data["x"], data["y"]
    held, t, source = data["validation"], data["time_s"], data["source"]
    if (np.any(data["frozen_test"]) or not len(x) or x.dtype != np.uint8
            or x.shape != (len(x), SIZE[1], SIZE[0])
            or any(v.shape != (len(x),) for v in (held, t, source, y))
            or held.dtype != np.bool_ or y.dtype.kind not in "iu"
            or not np.isfinite(t).all() or t.min() < 0
            or not np.isin(y, range(len(LABELS))).all()):
        raise ValueError("expected labeled development crops")
    if len({im.tobytes() for im in x}) != len(x):
        raise ValueError("duplicate torso crop")
    for s in np.unique(source):
        fit, test = (source == s) & ~held, (source == s) & held
        if any(len(np.unique(y[split])) != len(LABELS) for split in (fit, test)):
            raise ValueError("supply each jersey class in both development splits")
        if t[test].min()-t[fit].max() < 8:
            raise ValueError("separate development splits by at least 8 seconds")


def main():
    import cv2
    import numpy as np
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    data = prepare(args.manifest)
    validate(data)
    x, y, held = data["x"], data["y"].astype(np.int64), data["validation"]
    model = train(x[~held], y[~held], 40)
    scores = np.asarray(predict(model, x[held]))
    report = {}
    for index, name in enumerate(LABELS):
        positive = y[held] == index
        chosen = scores[:, index] >= .95
        report[name] = dict(positives=int(positive.sum()), hits=int((chosen & positive).sum()),
                            false_positives=int((chosen & ~positive).sum()))
    print(json.dumps(dict(training=int((~held).sum()), validation=int(held.sum()), scores=report)))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as handle:
        torch.save(dict(schema=FORMAT, labels=LABELS, weights=model.state_dict()), handle)


if __name__ == "__main__":
    main()
