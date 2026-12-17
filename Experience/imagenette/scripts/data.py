"""Fixed clean-label Imagenette splits and paired 256/32 views."""
import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
DATA = ROOT / "data" / "imagenette2-320"
MANIFEST = ROOT / "manifests" / "split.json"


class Images(Dataset):
    def __init__(self, split="train", size=256):
        if size not in (32, 64, 256):
            raise ValueError("This experiment supports paired 32, 64 and 256 pixel views")
        self.rows = json.loads(MANIFEST.read_text())["splits"][split]
        self.size = size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(DATA / row["path"]) as im:
            im = TF.resize(im.convert("RGB"), 256, InterpolationMode.BICUBIC)
            im = TF.center_crop(im, [256, 256])
            if self.size != 256:
                im = TF.resize(im, [self.size, self.size], InterpolationMode.BICUBIC)
            x = TF.to_tensor(im) * 2 - 1
        return x, row["label"]
