"""Download with torchvision's published MD5; audit files and freeze splits."""
import hashlib
import json
import random
from collections import Counter

from PIL import Image
from torchvision.datasets import Imagenette
from torchvision.utils import save_image

from data import ROOT, DATA, MANIFEST, Images


def main():
    (ROOT / "data").mkdir(exist_ok=True)
    source = Imagenette(str(ROOT / "data"), size="320px", download=not DATA.exists())
    splits = {"train": [], "validation": [], "test": []}
    rng = random.Random(42)
    seen = {}
    duplicates = []
    sizes = []
    for label, wnid in enumerate(source.wnids):
        paths = sorted((DATA / "train" / wnid).glob("*.JPEG"))
        rng.shuffle(paths)
        nval = round(len(paths) * .1)
        groups = [("validation", paths[:nval]), ("train", paths[nval:]),
                  ("test", sorted((DATA / "val" / wnid).glob("*.JPEG")))]
        for split, files in groups:
            for path in files:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                rel = str(path.relative_to(DATA))
                if digest in seen:
                    duplicates.append([seen[digest], [split, rel]])
                seen[digest] = [split, rel]
                with Image.open(path) as im:
                    im.load()
                    sizes.append(im.size)
                splits[split].append(dict(path=rel, label=label, sha256=digest))
    # Fail rather than silently evaluate cross-split identical files.
    cross = [d for d in duplicates if d[0][0] != d[1][0]]
    if cross:
        (ROOT / "manifests" / "duplicates.json").write_text(json.dumps(cross, indent=2))
        raise RuntimeError("Cross-split duplicate files found; inspect duplicates.json")
    manifest = dict(dataset="imagenette2-320", source_url=source._ARCHIVES["320px"][0],
                    archive_md5=source._ARCHIVES["320px"][1], split_seed=42,
                    classes=[dict(wnid=w, name=source.classes[i][0])
                             for i, w in enumerate(source.wnids)],
                    protocol="official train -> stratified 90/10 train/validation; official val -> held-out test",
                    transform="RGB; bicubic shorter edge 256; center crop 256; paired 32 bicubic from same crop",
                    splits=splits)
    encoded = json.dumps(manifest, indent=2) + "\n"
    if MANIFEST.exists() and MANIFEST.read_text() != encoded:
        raise RuntimeError("Existing manifest differs; refusing to replace frozen splits")
    MANIFEST.write_text(encoded)
    audit = dict(counts={s: len(rows) for s, rows in splits.items()},
                 per_class={s: dict(Counter(r["label"] for r in rows)) for s, rows in splits.items()},
                 min_short_side=min(min(s) for s in sizes), decoded_images=len(sizes),
                 duplicate_files=duplicates,
                 manifest_sha256=hashlib.sha256(encoded.encode()).hexdigest())
    (ROOT / "manifests" / "audit.json").write_text(json.dumps(audit, indent=2))
    ds = Images()
    indices = [next(i for i, row in enumerate(ds.rows) if row["label"] == c) for c in range(10)]
    save_image([ds[i][0] for i in indices], ROOT / "results" / "real_256.png",
               nrow=5, normalize=True, value_range=(-1, 1))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
