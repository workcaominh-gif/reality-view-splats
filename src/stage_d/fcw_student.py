"""FCW student: our own small video model in the size class of BADAS-2.0 Flash-Lite (about 22 M parameters).

Backbone: VideoMAEv2 ViT-S distilled from ViT-g (OpenGVLab/VideoMAE2, distill/vit_s_k710_dl_from_giant.pth).
Recipe (BADAS, arXiv 2510.14876, scaled to our data): raw RGB frames, 16 frames at 8 fps, 224 px, fine-tuned end to end,
a window is "yes" when it ends within 1.5 s before the collision, "no" when it ends 2.5 s or more before it or
anywhere in normal driving; positives drawn twice; flip + photometric augmentation; AdamW with layer-wise learning-rate
decay, warm-up, cosine schedule, gradient clipping at 5.
Scored like every other system: the risk at the end of each official Nexar test clip, with Nexar's own solution.csv.

DEVIATIONS: the picture is squashed to 224 x 224 (whole field of view kept) instead of centre-cropped;
BADAS's attentive probe + MLP head is replaced by VideoMAE's mean pooling + one linear layer.
This file is our own implementation; only the network definition (modeling_finetune.py) is VideoMAEv2's.
"""

import hashlib
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FPS, SIZE, FRAMES = 8, 224, 16
T_TRAIN, T_TEST = 40, 24  # Frames cached per clip: 5 s for training clips, 3 s for test clips.
WINDOW, SAFE = 1.5, 2.5  # Seconds before the collision: label 1 inside WINDOW, label 0 beyond SAFE.
# Warning horizon for a run (17/11/2026: the app should warn ~3 s ahead): FCW_WINDOW=3 FCW_SAFE=4.5 label every window
# ending within 3 s of the collision "yes"; FCW_CUTS lists the cuts validation averages AP over (epoch selection).
WINDOW, SAFE = float(os.environ.get("FCW_WINDOW", WINDOW)), float(os.environ.get("FCW_SAFE", SAFE))
CUTS = tuple(float(x) for x in os.environ.get("FCW_CUTS", "0.5,1.0,1.5").split(","))
# FCW_ALERT=1 (20/11/2026): label each crash clip from Nexar's human "danger visible" time (time_of_alert) instead of a
# fixed window: "yes" from the alert to the crash, "no" up to ALERT_GAP seconds before the alert, the gap in between
# left out (the exact moment is uncertain). Clips without an alert time (VN) keep WINDOW / SAFE.
USE_ALERT, ALERT_GAP = os.environ.get("FCW_ALERT", "0") == "1", float(os.environ.get("FCW_ALERT_GAP", "1.0"))
LEAD_THRESHOLDS = (0.7, 0.9)  # warning lead time is reported at these risks (the app's old and current warning bars)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 1, 1, 3)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 1, 1, 3)


# ----------------------------------------------------------------------------- data


def _num(v):
    try:
        v = float(v)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def train_rows(data_dir, split, negative_windows=2):
    """One row per cached clip. Collision videos: the 5 s that end at the collision.
    Normal videos: `negative_windows` 5 s windows at positions fixed by the video's id."""
    import pandas as pd

    rows = []
    for label, name in ((1, "positive"), (0, "negative")):
        folder = Path(data_dir) / "train" / name
        meta = pd.read_csv(folder / "metadata.csv")
        column = "file_name" if "file_name" in meta.columns else meta.columns[0]
        for r in meta.to_dict("records"):
            vid = Path(str(r[column])).stem
            event, alert = _num(r.get("time_of_event")), _num(r.get("time_of_alert"))
            for index in range(1 if label else negative_windows):
                rows.append(
                    dict(
                        id=vid,
                        index=index,
                        path=str(folder / str(r[column])),
                        label=label,
                        split=split[vid],
                        end=event if label else ("window", index, negative_windows),
                        n=T_TRAIN,
                        alert=None if not label or alert is None else alert - event,
                    )
                )
    return rows


def test_rows(data_dir):
    rows = []
    for part in ("test-public", "test-private"):
        for label, name in ((1, "positive"), (0, "negative")):
            for p in sorted((Path(data_dir) / part / name).glob("*.mp4")):
                rows.append(
                    dict(id=p.stem, index=0, path=str(p), label=label, split=part, end=None, n=T_TEST, alert=None)
                )
    return rows


def decode_rgb(path, end, n):
    """`n` frames at 8 fps ending at `end` (seconds; None = the end of the video; ("window", i, count) = a
    window of normal driving in the i-th part of the video), each squashed to 224 x 224 RGB.
    Returns (frames uint8 n x 224 x 224 x 3, seconds before the clip's end) or None."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if isinstance(end, tuple):
        _, index, count = end
        rng = random.Random(int(hashlib.sha256(f"{Path(path).stem}:{index}".encode()).hexdigest()[:8], 16))
        duration = total / fps
        lo, hi = max(n / FPS + 0.3, index * duration / count), (index + 1) * duration / count - 0.2
        end = rng.uniform(lo, hi) if hi > lo else duration - 0.2
    last = total - 1 if end is None else max(0, min(total - 1, int(round(end * fps))))
    want = sorted({int(round(last - k * fps / FPS)) for k in range(n) if last - k * fps / FPS >= 0})
    if len(want) < FRAMES:
        cap.release()
        return None
    wanted, frames, times = set(want), [], []
    cap.set(cv2.CAP_PROP_POS_FRAMES, want[0])
    at = want[0]
    while at <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if at in wanted:
            frames.append(
                cv2.cvtColor(cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            )
            times.append((at - last) / fps)
        at += 1
    cap.release()
    if len(frames) < FRAMES:
        return None
    return np.stack(frames), times


def build_cache(rows, cache_dir, workers=4, log=print):
    """One .npy and one .json per clip. Skips clips already done."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    def name(r):
        return f"{r['split']}_{r['id']}_{r['index']}"

    tasks = [r for r in rows if not (cache_dir / (name(r) + ".json")).exists()]
    log(f"clips to cache: {len(tasks)}")
    started, done = time.time(), 0
    with ThreadPoolExecutor(workers) as pool:
        for s in range(0, len(tasks), 64):
            chunk = tasks[s : s + 64]
            for r, got in zip(chunk, pool.map(lambda r: decode_rgb(r["path"], r["end"], r["n"]), chunk)):
                done += 1
                meta = dict(
                    id=r["id"], index=r["index"], label=r["label"], split=r["split"], alert=r["alert"], frames=0
                )
                if got is not None:
                    np.save(cache_dir / (name(r) + ".npy"), got[0])
                    meta.update(frames=len(got[1]), times=got[1])
                (cache_dir / (name(r) + ".json")).write_text(json.dumps(meta))
            if done % 320 == 0 or done == len(tasks):
                rate = done / (time.time() - started)
                log(
                    f"{done}/{len(tasks)} clips, {rate:.1f} clips/s, {(len(tasks) - done) / max(rate, 1e-9) / 60:.0f} min left"
                )


def load_cache(cache_dir, part):
    clips = []
    for path in sorted(Path(cache_dir).glob(f"{part}_*.json")):
        meta = json.loads(path.read_text())
        if meta["frames"] >= FRAMES:
            meta["array"] = str(path.with_suffix(".npy"))
            clips.append(meta)
    return clips


# ----------------------------------------------------------------------------- model


class Student(nn.Module):
    """VideoMAEv2 ViT-S, one output: the risk that a collision is about to happen."""

    def __init__(self, weights=None, code_dir="work", drop_path=0.1):
        super().__init__()
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
        import modeling_finetune as M

        self.net = M.vit_small_patch16_224(
            num_classes=1,
            all_frames=FRAMES,
            tubelet_size=2,
            drop_path_rate=drop_path,
            use_mean_pooling=True,
            init_scale=0.001,
        )
        self.loaded = 0
        if weights:
            state = torch.load(weights, map_location="cpu", weights_only=False)
            for k in ("module", "model", "state_dict"):
                if isinstance(state, dict) and k in state:
                    state = state[k]
            own = self.net.state_dict()
            keep = {k: v for k, v in state.items() if k in own and v.shape == own[k].shape}
            self.net.load_state_dict(keep, strict=False)
            self.loaded = len(keep)
            self.missing = sorted(set(own) - set(keep))

    def features(self, x):
        return self.net.forward_features(x)

    def forward(self, x):  # x: B x 3 x 16 x 224 x 224
        return self.net(x).reshape(-1)

    def groups(self, lr, decay=0.75, weight_decay=0.05):
        """Layer-wise learning-rate decay: the head learns at `lr`, each earlier layer `decay` times slower."""
        depth = len(self.net.blocks) + 1
        out = {}
        for name, p in self.net.named_parameters():
            layer = (
                0
                if name.startswith(("patch_embed", "pos_embed", "cls_token"))
                else int(name.split(".")[1]) + 1
                if name.startswith("blocks.")
                else depth
            )
            wd = 0.0 if p.ndim == 1 else weight_decay
            g = out.setdefault((layer, wd), dict(params=[], lr=lr * decay ** (depth - layer), weight_decay=wd))
            g["params"].append(p)
        return list(out.values())


def photometric(x):
    """x in [0, 1], first dimension = sample: brightness, contrast, gamma, noise; one draw per sample."""
    shape = [x.shape[0]] + [1] * (x.dim() - 1)

    def draw(lo, hi):
        return torch.empty(shape, device=x.device).uniform_(lo, hi)

    def on():
        return (torch.rand(shape, device=x.device) < 0.5).float()

    x = x * (1 + on() * (draw(0.7, 1.3) - 1))
    mean = x.mean(dim=tuple(range(1, x.dim())), keepdim=True)
    x = (x - mean) * (1 + on() * (draw(0.7, 1.3) - 1)) + mean
    x = x.clamp(1e-4, 1) ** (1 + on() * (draw(0.7, 1.5) - 1))
    return (x + on() * draw(0, 0.03) * torch.randn_like(x)).clamp(0, 1)


def prep(x, train=False):
    """uint8 B x 16 x 224 x 224 x 3 (on the device) -> float B x 3 x 16 x 224 x 224."""
    x = x.float() / 255
    if train:
        flip = torch.rand(x.shape[0], device=x.device) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1, 1), torch.flip(x, dims=[3]), x)
        x = photometric(x)
    return ((x - MEAN.to(x.device)) / STD.to(x.device)).permute(0, 4, 1, 2, 3)


def _window(array, end):
    return array[[max(0, end - FRAMES + 1 + j) for j in range(FRAMES)]]


# ----------------------------------------------------------------------------- scoring


@torch.no_grad()
def score_windows(model, items, device, batch=32):
    """items: [(clip, end frame index)] -> risk (0..1) for each."""
    model.eval()
    arrays, out = {}, []
    for s in range(0, len(items), batch):
        part = items[s : s + batch]
        x = np.stack([_window(arrays.setdefault(c["array"], np.load(c["array"], mmap_mode="r")), e) for c, e in part])
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out.append(torch.sigmoid(model(prep(torch.from_numpy(x).to(device))).float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def _frame_at(clip, seconds_before):
    return int(np.argmin(np.abs(np.asarray(clip["times"]) + seconds_before)))


def validate(model, clips, device):
    """Same shape as the official test: a collision clip cut 0.5, 1.0 and 1.5 s before the collision against
    normal-driving clips; average precision for each cut, then the mean."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    neg = score_windows(model, [(c, c["frames"] - 1) for c in clips if c["label"] == 0], device)
    out, every = {}, []
    for cut in sorted(set(CUTS) | {0.5, 1.0, 1.5}):
        pos = score_windows(model, [(c, _frame_at(c, cut)) for c in clips if c["label"] == 1], device)
        y, s = np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]
        out[f"AP@{cut}"] = float(average_precision_score(y, s))
        if cut in CUTS:
            every.append((y, s))
    out["mAP"] = float(np.mean([out[f"AP@{c}"] for c in CUTS]))           # selection: mean over this run's cuts
    out["mAP_nexar"] = float(np.mean([out[f"AP@{c}"] for c in (0.5, 1.0, 1.5)]))  # the benchmark's own cuts
    out["AUC"] = float(np.mean([roc_auc_score(y, s) for y, s in every]))
    out.update(lead_times(model, clips, device))
    return out


def lead_times(model, clips, device, thresholds=LEAD_THRESHOLDS):
    """How early a collision clip is warned: for each risk threshold, the median over collision clips of the seconds
    before the collision of the first window at or above it (0 when never), and the share warned 2.5 s or more ahead."""
    crash = [c for c in clips if c["label"] == 1]
    items = [(c, e) for c in crash for e in range(FRAMES - 1, c["frames"])]
    if not items:
        return {}
    risk = score_windows(model, items, device)
    out, k = {}, 0
    firsts = {thr: [] for thr in thresholds}
    for c in crash:
        n = c["frames"] - (FRAMES - 1)
        r, t = risk[k:k + n], np.asarray(c["times"][FRAMES - 1:c["frames"]]); k += n
        for thr in thresholds:
            hit = np.nonzero(r >= thr)[0]
            firsts[thr].append(float(-t[hit[0]]) if len(hit) else 0.0)
    for thr, v in firsts.items():
        out[f"lead@{thr}"] = float(np.median(v))
        out[f"warned>=2.5s@{thr}"] = float(np.mean([x >= 2.5 for x in v]))
    # the price of that lead: on normal-driving clips, the share of clips with any window at or above the threshold
    # (a warning somewhere in the clip) and the share of windows at or above it
    normal = [c for c in clips if c["label"] == 0]
    nitems = [(c, e) for c in normal for e in range(FRAMES - 1, c["frames"])]
    if nitems:
        nrisk, k, peaks = score_windows(model, nitems, device), 0, []
        for c in normal:
            n = c["frames"] - (FRAMES - 1); peaks.append(float(nrisk[k:k + n].max())); k += n
        for thr in thresholds:
            out[f"fa_clip@{thr}"] = float(np.mean([p >= thr for p in peaks]))
            out[f"fa_win@{thr}"] = float(np.mean(nrisk >= thr))
    return out


def official(scores, solution_csv):
    """scores: {video id: risk}. Nexar's rule (evaluate_submission.py): mean AP over the groups in solution.csv,
    public and private apart; plus AP, AUC and false-alarm numbers over all clips."""
    import pandas as pd
    from sklearn.metrics import average_precision_score, roc_auc_score

    sol = pd.read_csv(solution_csv)
    sol["score"] = sol.id.map(lambda i: scores.get(f"{int(i):05d}", 0.0))
    out = {}
    for usage in ("Public", "Private"):
        part = sol[sol.Usage == usage]
        out[f"official {usage.lower()} mAP"] = float(
            np.mean([average_precision_score(g.target, g.score) for _, g in part.groupby("group")])
        )
    pos, neg = sol[sol.target == 1].score.values, sol[sol.target == 0].score.values
    out["all AP"] = float(average_precision_score(sol.target, sol.score))
    out["all AUC"] = float(roc_auc_score(sol.target, sol.score))
    out["FA rate @80% recall"] = float((neg >= np.quantile(pos, 0.2)).mean())
    out["recall @5% FA"] = float((pos > np.quantile(neg, 0.95)).mean())
    out["missing clips"] = int(sum(f"{int(i):05d}" not in scores for i in sol.id))
    return out


def score_test(model, clips, device):
    values = score_windows(model, [(c, c["frames"] - 1) for c in clips], device)
    return {c["id"]: float(v) for c, v in zip(clips, values)}


# ----------------------------------------------------------------------------- training


def _plan(clips):
    """(clip, candidate end frames, label, draws per epoch)."""
    plan = []
    for c in clips:
        ends, t = range(FRAMES - 1, c["frames"]), c["times"]
        if c["label"] == 0:
            plan.append((c, list(ends), 0.0, 1))
            continue
        if USE_ALERT and c.get("alert") is not None:  # alert = seconds of the alert relative to the crash (negative)
            late = [e for e in ends if t[e] >= c["alert"]]
            early = [e for e in ends if t[e] <= c["alert"] - ALERT_GAP]
        else:
            late = [e for e in ends if t[e] >= -WINDOW]
            early = [e for e in ends if t[e] <= -SAFE]
        if late:
            plan.append((c, late, 1.0, 2))
        if early:
            plan.append((c, early, 0.0, 1))
    return plan


def train_student(
    model,
    clips,
    val_clips,
    device,
    out,
    name,
    epochs=20,
    batch=16,
    lr=3e-4,
    warmup=2,
    log=print,
    soft=None,
    alpha=0.6,
    temperature=4.0,
):
    """Keeps the epoch with the best validation mAP in {out}/{name}.pt. Skips a finished run.
    `soft` (optional): {(clip id, clip index, end frame): teacher probability} for distillation;
    then loss = (1 - alpha) * BCE(hard) + alpha * T^2 * KL(teacher || student) at temperature T,
    and the last quarter of the steps use the hard labels only (BADAS-2.0's schedule)."""
    weights, done = Path(out) / f"{name}.pt", Path(out) / f"{name}.json"
    if weights.exists() and done.exists():
        model.load_state_dict(torch.load(weights, map_location=device))
        best = json.loads(done.read_text())
        log(f"{name}: already trained, best epoch {best['epoch']} val mAP {best['score']:.4f}")
        return best
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    plan = _plan(clips)
    if soft is not None:  # Draw only the windows the teacher scored (clips it did not score keep all their windows).

        def scored(c, ends):
            return [e for e in ends if (c["id"], c["index"], e) in soft] or ends

        plan = [(c, scored(c, ends), y, draws) for c, ends, y, draws in plan]
        covered = sum((c["id"], c["index"], e) in soft for c, ends, _, _ in plan for e in ends)
        log(f"{name}: teacher labels cover {covered} of {sum(len(p[1]) for p in plan)} candidate windows")
    arrays = {c["array"]: np.load(c["array"], mmap_mode="r") for c in clips}
    opt = torch.optim.AdamW(model.groups(lr))
    steps_epoch = math.ceil(sum(p[3] for p in plan) / batch)
    total = epochs * steps_epoch
    peak = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    best, step, started = {"score": -1.0, "epoch": 0}, 0, time.time()
    for epoch in range(epochs):
        model.train()
        samples = [(c, random.choice(ends), y) for c, ends, y, draws in plan for _ in range(draws)]
        random.shuffle(samples)
        running = 0.0
        for s in range(0, len(samples), batch):
            part = samples[s : s + batch]
            scale = (
                (step + 1) / (warmup * steps_epoch)
                if step < warmup * steps_epoch
                else 0.5
                * (1 + math.cos(math.pi * (step - warmup * steps_epoch) / max(1, total - warmup * steps_epoch)))
            )
            for g, p in zip(opt.param_groups, peak):
                g["lr"] = p * max(scale, 0.01)
            x = torch.from_numpy(np.stack([_window(arrays[c["array"]], e) for c, e, _ in part])).to(device)
            y = torch.tensor([v for _, _, v in part], device=device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                z = model(prep(x, True)).float()
                loss = F.binary_cross_entropy_with_logits(z, y)
                if soft is not None and step < 0.75 * total:
                    p_t = torch.tensor(
                        [soft.get((c["id"], c["index"], e), v) for c, e, v in part], device=device
                    ).clamp(1e-4, 1 - 1e-4)
                    z_t = torch.log(p_t) - torch.log1p(-p_t)
                    q_t, q_s = torch.sigmoid(z_t / temperature), torch.sigmoid(z / temperature)
                    kl = q_t * (torch.log(q_t) - torch.log(q_s.clamp(1e-6))) + (1 - q_t) * (
                        torch.log1p(-q_t) - torch.log((1 - q_s).clamp(1e-6))
                    )
                    loss = (1 - alpha) * loss + alpha * temperature**2 * kl.mean()
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            running += loss.item() * len(part)
            step += 1
        m = validate(model, val_clips, device)
        log(
            f"{name} epoch {epoch + 1}/{epochs} loss {running / len(samples):.4f}  val mAP {m['mAP']:.4f} AUC {m['AUC']:.4f}"
            f"  ({(time.time() - started) / 60:.1f} min)"
        )
        if m["mAP"] > best["score"]:
            best.update(score=m["mAP"], epoch=epoch + 1, val=m)
            torch.save(model.state_dict(), weights)
    best["minutes"] = round((time.time() - started) / 60, 1)
    model.load_state_dict(torch.load(weights, map_location=device))
    done.write_text(json.dumps(best))
    log(f"{name}: best epoch {best['epoch']} val mAP {best['score']:.4f} ({best['minutes']} min)")
    return best


def footprint(model):
    device = next(model.parameters()).device
    model.cpu().eval()
    x, times = torch.zeros(1, 3, FRAMES, SIZE, SIZE), []
    with torch.no_grad():
        for _ in range(4):
            t = time.perf_counter()
            model(x)
            times.append(time.perf_counter() - t)
    model.to(device)
    return dict(
        parameters_m=round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        cpu_ms_per_window=round(float(np.median(times[1:])) * 1000, 1),
    )
