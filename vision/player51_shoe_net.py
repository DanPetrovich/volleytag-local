"""Small convolutional classifier for visible orange footwear. No identity or location features."""

from pathlib import Path

SIZE = (40, 20)
FORMAT = "volleytag.player51-footwear.v1"


def patch(frame, box):
    """Resize the lower legs, feet and a narrow strip of floor, in BGR order."""
    import cv2
    import numpy as np

    x, y, right, bottom = box
    height, width = frame.shape[:2]
    if not (0 <= x < right <= width and 0 <= y < bottom <= height):
        raise ValueError("invalid box for frame dimensions")
    h = bottom-y
    mid = (x+right)/2
    radius = max(.30*h, (right-x)/2+.05*h)
    left = max(0, int(mid-radius))
    end = min(width, int(mid+radius)+1)
    top = max(0, int(bottom-.225*h))
    stop = min(height, int(bottom+.075*h)+1)
    crop = frame[top:stop, left:end]
    interp = cv2.INTER_AREA if crop.shape[0] > SIZE[1] else cv2.INTER_LINEAR
    return np.ascontiguousarray(cv2.resize(crop, SIZE, interpolation=interp))


def network():
    import torch
    from torch import nn

    class Footwear(nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            channels = 7
            for n in (12, 20, 32):
                layers.extend([nn.Conv2d(channels, n, 3, padding=1, bias=False),
                               nn.BatchNorm2d(n), nn.SiLU(), nn.MaxPool2d(2)])
                channels = n
            self.features = nn.Sequential(*layers)
            self.head = nn.Sequential(nn.Dropout(.2), nn.Linear(64, 1))

        def forward(self, bgr):
            b, g, r = bgr.unbind(1)
            chroma = torch.stack((r-g, g-b), dim=1)
            relative = chroma - chroma.mean(dim=(2, 3), keepdim=True)
            z = torch.cat(((bgr-.5)*2, chroma*4, relative*6), dim=1)
            z = self.features(z)
            pooled = torch.cat((z.amax((2, 3)), z.mean((2, 3))), dim=1)
            return self.head(pooled).flatten()

    return Footwear()


def load_model(path):
    import torch

    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    if checkpoint.get("schema") != FORMAT:
        raise ValueError("expected player 51 footwear weights")
    model = network()
    model.load_state_dict(checkpoint["weights"], strict=True)
    return model.eval()


def predict(model, crops):
    import numpy as np
    import torch

    if not len(crops):
        return []
    x = np.asarray(crops)
    if x.dtype != np.uint8 or x.shape[1:] != (SIZE[1], SIZE[0], 3):
        raise ValueError("expected a batch of uint8 footwear crops")
    with torch.inference_mode():
        tensors = torch.from_numpy(x).permute(0, 3, 1, 2).split(256)
        return torch.cat([model(t.float()/255.).sigmoid() for t in tensors]).tolist()


def rescore(model, frame, observations):
    """Keep the original candidate order, geometry and detector confidence."""
    scores = predict(model, [patch(frame, row["box"]) for row in observations])
    return [dict(row, shoe=score) for row, score in zip(observations, scores, strict=True)]
