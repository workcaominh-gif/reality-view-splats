"""Extract a nuScenes subset with ALL SIX cameras (keyframes only) from the keyframe tarballs already on Drive. CPU only. Same method as eval/fcw/e2e/nusc_subset.py,
which keeps only CAM_FRONT + LIDAR_TOP; the painter needs CAM_FRONT, CAM_FRONT_LEFT, CAM_FRONT_RIGHT, CAM_BACK_LEFT, CAM_BACK_RIGHT, CAM_BACK and no lidar.

  python -m painter.nusc6_subset --meta DIR/v1.0-trainval --blobs DRIVE/nuscenes/raw --out work/nusc6 --train-scenes 100 --val-scenes 30

Scenes: official nuScenes train / val split (nuscenes-devkit `splits`, by scene NAME), val scenes are taken ONLY from the official val list, train scenes only from the official train list,
evenly spaced. Writes split.json {"train": [...], "val": [...]} and asserts the two lists are disjoint. Expected size: (100 + 30) scenes x ~40 keyframes x 6 x ~0.2 MB ~ 6 GB.
Sweeps are not in the keyframe tarballs: the painter works on 2 Hz keyframes only (README, assumption 3)."""
import argparse
import json
import shutil
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .geom import CAMS


def official_split(which):
    from nuscenes.utils import splits           # pip install nuscenes-devkit (code only)
    return list({"train": splits.train, "val": splits.val}[which])


def pick_scenes(names_in_meta, train_n, val_n, split=None):
    tr_all = sorted(n for n in (split["train"] if split else official_split("train")) if n in names_in_meta)
    va_all = sorted(n for n in (split["val"] if split else official_split("val")) if n in names_in_meta)
    tr = tr_all[::max(len(tr_all) // max(train_n, 1), 1)][:train_n]
    va = va_all[::max(len(va_all) // max(val_n, 1), 1)][:val_n]
    assert not (set(tr) & set(va)), f"train/val scene overlap: {sorted(set(tr) & set(va))[:5]}"
    return tr, va


def wanted_files(meta, train_n, val_n):
    L = lambda n: json.load(open(Path(meta) / f"{n}.json"))  # noqa: E731
    scenes = {x["name"]: x for x in L("scene")}
    tr, va = pick_scenes(set(scenes), train_n, val_n)
    keep = {scenes[n]["token"] for n in va + tr}
    samples = {x["token"] for x in L("sample") if x["scene_token"] in keep}
    want = set()
    for x in L("sample_data"):
        if x["sample_token"] in samples and x["is_key_frame"] and any(f"/{c}/" in x["filename"] for c in CAMS):
            want.add(x["filename"])
    return want, tr, va


def _one(args):
    tgz, want, root = args
    n = 0
    with tarfile.open(tgz, "r|gz") as tf:
        for m in tf:
            name = m.name[2:] if m.name.startswith("./") else m.name
            if m.isfile() and name in want:
                m.name = name
                tf.extract(m, root)
                n += 1
    return Path(tgz).name, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--blobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-scenes", type=int, default=100)
    ap.add_argument("--val-scenes", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    want, tr, va = wanted_files(a.meta, a.train_scenes, a.val_scenes)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(a.meta, out / Path(a.meta).name, dirs_exist_ok=True)
    json.dump(dict(train=tr, val=va), open(out / "split.json", "w"))
    todo = {f for f in want if not (out / f).exists()}
    print(f"{len(va)} val + {len(tr)} train scenes, {len(want)} 6-camera files wanted, {len(todo)} missing", flush=True)
    tgzs = sorted(Path(a.blobs).glob("*.tgz")) + sorted(Path(a.blobs).glob("*.tar.gz"))
    if todo and not tgzs:
        raise SystemExit(f"no tarballs in {a.blobs}")
    with ProcessPoolExecutor(min(a.jobs, max(len(tgzs), 1))) as ex:
        for nm, n in ex.map(_one, [(t, todo, str(out)) for t in tgzs]):
            print(f"  {nm}: {n} extracted", flush=True)
    left = [f for f in want if not (out / f).exists()]
    print(f"done, {len(left)} files still missing" + (" (a blob is not on Drive yet?)" if left else ""))


if __name__ == "__main__":
    main()
