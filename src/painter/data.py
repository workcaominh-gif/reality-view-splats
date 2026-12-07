"""Painter data: nuScenes 6-camera keyframes -> samples (front history, bank of past front frames, target camera / pose / image), plus a synthetic source for smoke tests.

Sample (all numpy, collated by the default torch collate):
  tok      [G,196,384] f32   frozen R3h trunk tokens of the front clip ending at t (cached by precompute.py; G = 8 / trunk_tpool time groups)
  cur      [4,h,w]           TAESD latent (normalised) of the current front frame;  Tcur [4,4] its pose in ego_t;  Kf [3,3] front K (image px)
  tgt      [4,h,w]           latent of the target camera's image at t;  Ttgt [4,4];  Ktgt [3,3];  cam int (index into geom.CAMS)
  bank     [M,4,h,w]         latents of the last M front keyframes before t (index 0 = newest, 0.5 s old);  bank_T [M,4,4] poses in ego_t (ORACLE dataset ego poses);  bank_valid [M];  bank_age [M] s
  orc      [4,h,w]           latent of the TARGET camera at the previous keyframe (only used by --mem oracle);  orc_T [4,4];  orc_valid
  dcur [h,w], bank_depth [M,h,w]   ONLY with --canvas depth: G2 forward depth (m) of the current / bank front frames on the latent grid (geom.depth_to_latent), 0 = no depth
  emask [h,w] f32 (1 = loss counts that latent cell; real cameras: all ones), elev int (1 = target is an elevated pseudo-target: no neighbour, no oracle frame, tgt_rgb is zeros; --elev-p > 0 only)
  si, kf   ints              scene / keyframe index (for loading images in evaluate.py);  tgt_rgb uint8 [H,W,3] only when load_rgb
Split: scenes are split by NAME using the official nuScenes train / val lists; `assert_disjoint` fails loudly on any overlap.
Keyframes only (2 Hz): the trunk clip is built like e2e/data.py (16 frames at 8 fps, nearest available frame) so it is a slideshow of ~4 distinct pictures. See README."""
import json
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from . import colour as CL
from . import geom as G

NAMES = G.CAMS
ELEV_MIN_VALID = 0.10                    # an elevated pseudo-target with fewer valid latent cells is never used (training: the sample falls back to a real camera)
RING = [0, 1, 3, 5, 4, 2]                # CAMS indices in physical ring order: FRONT, FRONT_LEFT, BACK_LEFT, BACK, BACK_RIGHT, FRONT_RIGHT


def nbr_cam(cam, side):
    """adjacent camera of `cam` in the ring: side +1 / -1 (the two neighbours; which is left / right depends on the direction, both are used)"""
    return RING[(RING.index(cam) + side) % 6]


def draw_side(rng, p):
    """0 = no neighbour; else +1 / -1 with probability p (the side is a fair coin)"""
    return 0 if rng.random() >= p else (1 if rng.random() < 0.5 else -1)


def nbr_empty(h, w):
    return dict(nbr=np.zeros((1, 4, h, w), np.float32), nbr_T=np.eye(4, dtype=np.float32)[None].copy(), nbr_K=np.eye(3, dtype=np.float32)[None].copy(), nbr_ok=np.zeros(1, bool))


def assert_disjoint(train_names, val_names):
    both = set(train_names) & set(val_names)
    if both:
        raise SystemExit(f"FATAL: {len(both)} scenes are in both the train and the val split: {sorted(both)[:5]}")
    return True


def load_img(path, H, W, native=False):
    import cv2
    im = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    if native:
        return im
    s, x0, y0 = G.resize_crop_params(H, W)
    nh, nw = int(round(G.SRC_H * s)), int(round(G.SRC_W * s))
    im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    x0, y0 = int(round(x0)), int(round(y0))
    return im[y0:y0 + H, x0:x0 + W]


def g2_frame(native):
    """the 224 x 384 "hr frame" of eval/fcw/e2e/data.py NuscDS.load_img: resize to 224 high, centre crop 384 wide (geometry frame of the G2 depth grid, see geom.g2_crop)"""
    import cv2
    h, w = native.shape[:2]
    s = 224.0 / h
    nw = int(round(w * s))
    im = cv2.resize(native, (nw, 224), interpolation=cv2.INTER_AREA)
    x0 = (nw - 384) // 2
    return im[:, x0:x0 + 384]


def trunk_frame(native):
    """exactly eval/fcw/e2e/data.py: resize to 224 high, centre crop 384 wide, squash to 224 x 224"""
    import cv2
    return cv2.resize(g2_frame(native), (224, 224), interpolation=cv2.INTER_AREA)


def cv2_squash(hr):
    """224 x 384 hr frame -> 224 x 224 trunk frame (e2e/data.py squash)"""
    import cv2
    return cv2.resize(hr, (224, 224), interpolation=cv2.INTER_AREA)


def trunk_indices(ts, i, fps=8.0):
    """indices of the 16 keyframes (nearest to t_i - k / fps, k = 15..0) of the trunk clip of keyframe i"""
    out = []
    for k in range(15, -1, -1):
        out.append(int(np.argmin(np.abs(ts - (ts[i] - k / fps)))))
    return out


def load_scenes(root, version, names, H, W):
    """-> list of dicts: name, n, files [n][6], c2g [n,6,4,4], K [6,3,3] (painter-resolution), ts [n] (s), ego [n,4,4] (front ego pose), Kn [6,3,3] NATIVE (900 x 1600) intrinsics. Scenes with a missing image are skipped (printed)."""
    root = Path(root)
    tab = root / version
    L = lambda n: json.load(open(tab / f"{n}.json"))  # noqa: E731
    names = set(names)
    sc = {x["token"]: x for x in L("scene") if x["name"] in names}
    sample = {x["token"]: x for x in L("sample") if x["scene_token"] in sc}
    sd = {}
    for x in L("sample_data"):
        if x["sample_token"] in sample and x["is_key_frame"]:
            sd[(x["sample_token"], x["filename"].split("/")[1])] = x
    ego = {x["token"]: x for x in L("ego_pose")}
    cal = {x["token"]: x for x in L("calibrated_sensor")}
    out, skipped = [], []
    for stok, scn in sc.items():
        toks, tk = [], scn["first_sample_token"]
        while tk:
            toks.append(tk)
            tk = sample[tk]["next"]
        files, c2g, ts, egof, lid, lname = [], [], [], [], [], []
        Ks = None
        Kn = []
        ok = True
        for tk in toks:
            row, mats = [], []
            for c in NAMES:
                r = sd.get((tk, c))
                if r is None or not (root / r["filename"]).exists():
                    ok = False
                    break
                e, cb = ego[r["ego_pose_token"]], cal[r["calibrated_sensor_token"]]
                mats.append(G.make_T(G.quat_to_R(e["rotation"]), e["translation"]) @ G.make_T(G.quat_to_R(cb["rotation"]), cb["translation"]))
                row.append(r["filename"])
                if Ks is None or len(Ks) < 6:
                    Ks = (Ks or []) + [G.scale_K(cb["camera_intrinsic"], H, W)]
                    Kn.append(np.array(cb["camera_intrinsic"], np.float64))
            if not ok:
                break
            rl = sd.get((tk, "LIDAR_TOP"))                  # occupancy GT frame: LIDAR_TOP at its own timestamp (lidar -> global)
            if rl is not None:
                el, cl = ego[rl["ego_pose_token"]], cal[rl["calibrated_sensor_token"]]
                lid.append(G.make_T(G.quat_to_R(el["rotation"]), el["translation"]) @ G.make_T(G.quat_to_R(cl["rotation"]), cl["translation"]))
                lname.append(os.path.basename(rl["filename"]) + ".npy")
            files.append(row)
            c2g.append(np.stack(mats))
            r0 = sd[(tk, NAMES[0])]
            ts.append(r0["timestamp"] * 1e-6)
            e0 = ego[r0["ego_pose_token"]]
            egof.append(G.make_T(G.quat_to_R(e0["rotation"]), e0["translation"]))
        if not ok:
            skipped.append(scn["name"])
            continue
        out.append(dict(name=scn["name"], n=len(toks), files=files, c2g=np.stack(c2g).astype(np.float64), K=np.stack(Ks[:6]).astype(np.float32), Kn=np.stack(Kn[:6]), ts=np.array(ts), ego=np.stack(egof),
                        lid=np.stack(lid) if len(lid) == len(toks) else None, lid_name=lname if len(lid) == len(toks) else None))
    if skipped:
        print(f"[data] {len(skipped)} scenes skipped (a camera image missing): {skipped[:5]}", flush=True)
    return sorted(out, key=lambda s: s["name"])


class PainterDS(Dataset):
    def __init__(self, scenes, cache, cfg, train=True, load_rgb=False):
        self.scenes, self.cache, self.cfg, self.train, self.load_rgb = scenes, Path(cache), cfg, train, load_rgb
        self.H, self.W = cfg.hw
        self.h, self.w = cfg.lat_hw
        st = json.load(open(self.cache / "stats.json"))
        self.mean = np.array(st["mean"], np.float32).reshape(4, 1, 1)
        self.std = np.array(st["std"], np.float32).reshape(4, 1, 1)
        base = [(si, kf) for si, s in enumerate(scenes) for kf in range(cfg.min_kf, s["n"])]
        if train:
            self.index = base
        else:
            pairs = [(si, kf, c) for (si, kf) in base for c in range(6)]
            self.index = pairs[::cfg.val_stride]
        self._lru = OrderedDict()
        self.rng = np.random.default_rng(cfg.seed)
        self.depth = cfg.canvas == "depth"
        if self.depth:
            self._check_depth_cache()
        if cfg.occ_cond != "none":
            self._check_occ_cache()
        self.cm = cfg.colour_match
        if self.cm:
            self._check_colour_cache()
        self.use_elev = bool(train and cfg.elev_p > 0)
        self._elru = OrderedDict()
        if self.use_elev or (not train and cfg.elev_eval):
            self.have_elev = self._check_elev_cache(required=self.use_elev)
        else:
            self.have_elev = False
        self.elev_index = []
        if self.have_elev and not train:
            self.elev_index = self._elev_index()

    def _occ_file(self):
        return "occ_pred.npy" if self.cfg.occ_cond == "pred" else ("occ_gt.npy" if self.cfg.occ_vis == "full" else "occ_acc.npy")

    def _check_occ_cache(self):
        """--occ-cond gt|pred: fail loudly when the occupancy pass has not been run on this cache / a scene has no lidar pose"""
        f = self._occ_file()
        miss = [s["name"] for s in self.scenes if not (self.cache / s["name"] / f).exists()]
        if miss:
            raise SystemExit(f"FATAL: --occ-cond {self.cfg.occ_cond}: {len(miss)} scenes have no {f} in {self.cache} (e.g. {miss[:3]}): run `precompute --only occ ...` first (see README)")
        if any(s["lid"] is None for s in self.scenes):
            raise SystemExit("FATAL: --occ-cond: a scene has no LIDAR_TOP keyframe in the metadata")

    def _occ(self, si, kf):
        if not hasattr(self, "_olru"):
            self._olru = OrderedDict()
        if si not in self._olru:
            self._olru[si] = np.load(self.cache / self.scenes[si]["name"] / self._occ_file(), mmap_mode="r")
            while len(self._olru) > 4:
                self._olru.popitem(last=False)
        s = self.scenes[si]
        return np.array(self._olru[si][kf], np.uint8), (np.linalg.inv(s["ego"][kf]) @ s["lid"][kf]).astype(np.float32)

    def _check_colour_cache(self):
        """--colour-match true: fail loudly when the colour pass has not been run on this cache"""
        if not (self.cache / "colour_meta.json").exists():
            raise SystemExit(f"FATAL: --colour-match true but {self.cache / 'colour_meta.json'} is missing: run `python -m painter.precompute --only colour ...` first")
        miss = [s["name"] for s in self.scenes if not all((self.cache / s["name"] / f).exists() for f in ("lat_cm.npy", "colour.npy", "colour_done"))]
        if miss:
            raise SystemExit(f"FATAL: --colour-match true: {len(miss)} scenes have no lat_cm.npy / colour.npy in {self.cache} (e.g. {miss[:3]}): run precompute --only colour")

    def _check_elev_cache(self, required):
        """--elev-p > 0 in training: fail loudly when the elevated pass has not been run; evaluation: just report False"""
        from . import elev as EL
        miss = [s["name"] for s in self.scenes if not all((self.cache / s["name"] / f).exists() for f in EL.FILES + ("elev_done",))]
        if miss:
            if required:
                raise SystemExit(f"FATAL: --elev-p {self.cfg.elev_p} but {len(miss)} scenes have no elevated pseudo-targets in {self.cache} (e.g. {miss[:3]}): run `precompute --only elev ...` first (or train with --elev-p 0)")
            print(f"[data] elevated cache missing for {len(miss)} scenes: elevated evaluation skipped", flush=True)
            return False
        return True

    def _elev_arrays(self, si):
        if si not in self._elru:
            d = self.cache / self.scenes[si]["name"]
            self._elru[si] = tuple(np.load(d / f, mmap_mode="r") for f in ("elev_lat.npy", "elev_mask.npy", "elev_T.npy", "elev_K.npy", "elev_cam.npy"))
            while len(self._elru) > 8:
                self._elru.popitem(last=False)
        return self._elru[si]

    def _elev_index(self):
        """(si, kf, p) of every ELEVATED (not the level sanity pose) pseudo-target with >= ELEV_MIN_VALID valid latent cells; val: every val_stride-th"""
        out = []
        for si, s in enumerate(self.scenes):
            lat, mask, T, K, cam = self._elev_arrays(si)
            for kf in range(self.cfg.min_kf, s["n"]):
                for p in range(cam.shape[1]):
                    if cam[kf, p] == -1 and float(np.asarray(mask[kf, p]).mean()) >= ELEV_MIN_VALID:
                        out.append((si, kf, p))
        return out if self.train else out[::self.cfg.val_stride]

    def _check_depth_cache(self):
        """--canvas depth: fail loudly when the depth cache is missing / was built from another G2 checkpoint"""
        import hashlib
        mp = self.cache / "depth_meta.json"
        if not mp.exists():
            raise SystemExit(f"FATAL: --canvas depth but {mp} is missing: run `python -m painter.precompute --only depth --g2-ckpt PATH ...` first")
        meta = json.load(open(mp))
        if not self.cfg.smoke and self.cfg.g2_ckpt:
            h = hashlib.sha1()
            with open(self.cfg.g2_ckpt, "rb") as f:
                for blk in iter(lambda: f.read(1 << 22), b""):
                    h.update(blk)
            if h.hexdigest() != meta["g2_ckpt_sha1"]:
                raise SystemExit(f"FATAL: --g2-ckpt {self.cfg.g2_ckpt} (sha1 {h.hexdigest()[:12]}) is not the checkpoint the depth cache was built from ({meta['g2_ckpt_sha1'][:12]})")
        miss = [s["name"] for s in self.scenes if not (self.cache / s["name"] / "depth.npy").exists() or not (self.cache / s["name"] / "depth_done").exists()]
        if miss:
            raise SystemExit(f"FATAL: --canvas depth: {len(miss)} scenes have no depth.npy in {self.cache} (e.g. {miss[:3]}): run precompute --only depth")

    def __len__(self):
        return len(self.index)

    def _arrays(self, si):
        if si not in self._lru:
            d = self.cache / self.scenes[si]["name"]
            self._lru[si] = (np.load(d / ("lat_cm.npy" if self.cm else "lat.npy"), mmap_mode="r"), np.load(d / "tok.npy", mmap_mode="r"), np.load(d / "depth.npy", mmap_mode="r") if self.depth else None,
                             np.load(d / "colour.npy") if self.cm else None)
            while len(self._lru) > 8:
                self._lru.popitem(last=False)
        return self._lru[si]

    def future_path(self, si, kf, horizon):
        """GROUND-TRUTH future ego positions in the ego frame at keyframe kf: [m,4] rows (t, x, y, z), t = 0 .. <= horizon (+ one keyframe) s, from the dataset ego poses"""
        s = self.scenes[si]
        Einv = np.linalg.inv(s["ego"][kf])
        rows = []
        for j in range(kf, s["n"]):
            t = float(s["ts"][j] - s["ts"][kf])
            rows.append([t, *(Einv @ s["ego"][j])[:3, 3]])
            if t > horizon:
                break
        return np.array(rows, np.float64)

    def nlat(self, x):
        return ((np.asarray(x, np.float32) - self.mean) / self.std).astype(np.float32)

    def front_rgb(self, si, kf):
        return load_img(Path(self.cfg.nusc_root) / self.scenes[si]["files"][kf][0], self.H, self.W)

    def __getitem__(self, i):
        side = 0
        if self.train:
            si, kf = self.index[i]
            if self.use_elev and np.random.random() < self.cfg.elev_p:
                cand = [p for p in range(self._elev_arrays(si)[4].shape[1]) if self._elev_ok(si, kf, p)]
                if cand:
                    return self.item_elev(si, kf, int(cand[np.random.randint(len(cand))]))
            cam = int(np.random.randint(6))              # worker-local numpy RNG (seeded per worker in make_loader)
            if self.cfg.type_ch:
                side = draw_side(np.random, self.cfg.nbr_p)
        else:
            si, kf, cam = self.index[i]
            if self.cfg.type_ch and self.cfg.eval_nbr:
                side = 1 if (si + kf + cam) % 2 == 0 else -1          # deterministic
        return self.item(si, kf, cam, side)

    def _elev_ok(self, si, kf, p):
        _, mask, _, _, cam = self._elev_arrays(si)
        return cam[kf, p] == -1 and float(np.asarray(mask[kf, p]).mean()) >= ELEV_MIN_VALID

    def item_elev(self, si, kf, p):
        """same conditioning as `item` (front history, canvas from it) but the target is elevated pseudo-target p of keyframe kf: pose / K / latent from the elev cache, emask = valid latent cells, no neighbour, no oracle frame, elev = 1"""
        d = self.item(si, kf, 0, 0, _load_rgb=False)
        lat, mask, T, K, _cam = self._elev_arrays(si)
        d["tgt"] = self.nlat(lat[kf, p])
        d["Ttgt"] = np.array(T[kf, p], np.float32)
        d["Ktgt"] = np.array(K[kf, p], np.float32)
        d["emask"] = np.array(mask[kf, p], np.float32)
        d["elev"] = 1
        d["cam"] = -1
        d["orc"] = np.zeros_like(d["orc"]); d["orc_valid"] = np.bool_(False)
        d["tgt_rgb"] = np.zeros((self.H, self.W, 3), np.uint8)
        if self.cm:
            d["tgt_rgb_raw"] = d["tgt_rgb"]
        return d

    def item(self, si, kf, cam, nbr_side=0, _load_rgb=True):
        """nbr_side 0 = no neighbour in the canvas, +1 / -1 = the adjacent camera in ring order (its REAL latent at t; colour-matched when --colour-match). Only with cfg.type_ch."""
        s = self.scenes[si]
        lat, tok, dep, col = self._arrays(si)
        M = self.cfg.mem_frames
        Einv = np.linalg.inv(s["ego"][kf])
        rel = lambda j, c: (Einv @ s["c2g"][j, c]).astype(np.float32)  # noqa: E731
        bank = np.zeros((M, 4, self.h, self.w), np.float32)
        bank_T = np.tile(np.eye(4, dtype=np.float32), (M, 1, 1))
        valid = np.zeros(M, bool)
        age = np.zeros(M, np.float32)
        for m in range(M):
            j = kf - 1 - m
            if j < 0:
                break
            bank[m] = self.nlat(lat[j, 0])
            bank_T[m] = rel(j, 0)
            valid[m] = True
            age[m] = s["ts"][kf] - s["ts"][j]
        d = dict(tok=np.asarray(tok[kf], np.float32), cur=self.nlat(lat[kf, 0]), Tcur=rel(kf, 0), Kf=s["K"][0], tgt=self.nlat(lat[kf, cam]), Ttgt=rel(kf, cam), Ktgt=s["K"][cam],
                 cam=cam, bank=bank, bank_T=bank_T, bank_valid=valid, bank_age=age, orc=self.nlat(lat[kf - 1, cam]), orc_T=rel(kf - 1, cam), orc_valid=np.bool_(True), si=si, kf=kf)
        if self.depth:
            js = [kf] + [kf - 1 - m for m in range(M) if valid[m]]
            dl = G.depth_to_latent(np.asarray(dep[js], np.float32), self.H, self.W).numpy()
            d["dcur"] = dl[0]
            d["bank_depth"] = np.zeros((M, self.h, self.w), np.float32)
            d["bank_depth"][:len(js) - 1] = dl[1:]
        if self.cfg.type_ch:
            d.update(nbr_empty(self.h, self.w))
            if nbr_side != 0:
                nc = nbr_cam(cam, nbr_side)
                d["nbr"] = self.nlat(lat[kf, nc])[None]
                d["nbr_T"] = rel(kf, nc)[None]
                d["nbr_K"] = s["K"][nc][None].astype(np.float32)
                d["nbr_ok"] = np.ones(1, bool)
        d["emask"] = np.ones((self.h, self.w), np.float32)
        d["elev"] = 0
        if self.cfg.occ_cond != "none":
            d["occ"], d["occ_T"] = self._occ(si, kf)
        if self.load_rgb and _load_rgb:
            rgb = load_img(Path(self.cfg.nusc_root) / s["files"][kf][cam], self.H, self.W)
            if self.cm:
                d["tgt_rgb_raw"] = rgb
                rgb = CL.apply_colour(rgb, col[kf, cam, 0], col[kf, cam, 1])
            d["tgt_rgb"] = rgb
        return d


class SyntheticDS(Dataset):
    """Straight drive at 10 m/s with the synthetic rig; random smooth latents. Only for smoke tests (no real data, no claims). Batch format identical to PainterDS."""

    def __init__(self, cfg, n=32, train=True):
        self.cfg, self.n = cfg, n
        self.h, self.w = cfg.lat_hw
        self.H, self.W = cfg.hw
        self.rig = G.synthetic_rig()
        self.K = np.array([[1266.0, 0, 800], [0, 1266.0, 450], [0, 0, 1]])
        self.Kp = G.scale_K(self.K, self.H, self.W).astype(np.float32)
        self.train = train
        self.index = [(0, k, c) for k in range(max(n // 6, 1)) for c in range(6)]
        self.have_elev = bool(cfg.elev_eval)
        self.elev_index = [(0, k, p) for k in range(2) for p in range(max(cfg.elev_poses, 1))] if self.have_elev and not train else []

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        side = draw_side(np.random.default_rng(10_000 + i), self.cfg.nbr_p) if (self.train and self.cfg.type_ch) else 0
        if self.train and self.cfg.elev_p > 0 and np.random.default_rng(20_000 + i).random() < self.cfg.elev_p:
            return self.item_elev(0, i, i % max(self.cfg.elev_poses, 1))
        return self.item(0, i, int(np.random.default_rng(i).integers(6)) if self.train else i % 6, side)

    def item_elev(self, si, i, p):
        """synthetic elevated pseudo-target: chase pose p, random latent, mask = random blob covering ~half the cells (smoke only)"""
        from . import chase as CH
        d = self.item(si, i, 0, 0)
        rng = np.random.default_rng(777 + i * 31 + p)
        T = CH.chase_pose(rng.uniform(0, 360), rng.uniform(5, 9), rng.uniform(2.4, 4.5), rng.uniform(8, 16), CH.pivot_x(self.cfg))
        m = np.zeros((self.h, self.w), np.float32)
        m[: max(self.h // 2, 1), : max(self.w * 2 // 3, 1)] = 1.0
        d.update(tgt=rng.standard_normal((4, self.h, self.w)).astype(np.float32), Ttgt=T.astype(np.float32), emask=m, elev=1, cam=-1, orc_valid=np.bool_(False), tgt_rgb=np.zeros((self.H, self.W, 3), np.uint8))
        return d

    def item(self, si, i, cam, nbr_side=0):
        rng = np.random.default_rng(i)
        M, h, w = self.cfg.mem_frames, self.h, self.w
        pose = lambda age, c: (lambda T: T)(self._ego(-10.0 * age) @ self.rig[c])  # noqa: E731
        z = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
        d = dict(tok=z(max(8 // self.cfg.trunk_tpool, 1), 196, 384) * 0.1, cur=z(4, h, w), Tcur=self.rig[0].astype(np.float32), Kf=self.Kp, tgt=z(4, h, w), Ttgt=self.rig[cam].astype(np.float32), Ktgt=self.Kp,
                 cam=cam, bank=z(M, 4, h, w), bank_T=np.stack([pose(0.5 * (m + 1), 0) for m in range(M)]).astype(np.float32), bank_valid=np.ones(M, bool),
                 bank_age=np.array([0.5 * (m + 1) for m in range(M)], np.float32), orc=z(4, h, w), orc_T=pose(0.5, cam).astype(np.float32), orc_valid=np.bool_(True), si=0, kf=i)
        d["tgt_rgb"] = (rng.random((self.H, self.W, 3)) * 255).astype(np.uint8)
        if self.cfg.occ_cond != "none":
            d["occ"], d["occ_T"] = self.occ_synth()
        d["emask"] = np.ones((h, w), np.float32)
        d["elev"] = 0
        if self.cfg.colour_match:
            d["tgt_rgb_raw"] = (d["tgt_rgb"] * 0.8).astype(np.uint8)
        if self.cfg.type_ch:
            d.update(nbr_empty(h, w))
            if nbr_side != 0:
                nc = nbr_cam(cam, nbr_side)
                d["nbr"] = z(1, 4, h, w); d["nbr_T"] = self.rig[nc][None].astype(np.float32); d["nbr_K"] = self.Kp[None].astype(np.float32); d["nbr_ok"] = np.ones(1, bool)
        if self.cfg.canvas == "depth":                                       # smooth fake depth 4 .. 30 m (random cells without depth)
            dd = lambda: (4.0 + 26.0 * rng.random((h, w))).astype(np.float32) * (rng.random((h, w)) > 0.05)  # noqa: E731
            d["dcur"] = dd()
            d["bank_depth"] = np.stack([dd() for _ in range(M)])
        return d

    _OCC = None

    def occ_synth(self):
        """a ground plane (ego z = 0) + two boxes (a car ahead, a truck behind-left) voxelised in a LIDAR-like frame (yaw -90 deg, offset (1, 0, 2) m), so the lidar -> ego_t transform is exercised"""
        from . import occ_cond as OC
        if SyntheticDS._OCC is None:
            T = OC.synth_T_g2e()
            SyntheticDS._OCC = (OC.voxelise_world(OC.SYNTH_BOXES, 0.0, T).numpy(), T.astype(np.float32))
        return SyntheticDS._OCC[0].copy(), SyntheticDS._OCC[1].copy()

    def future_path(self, si, kf, horizon):
        """synthetic straight drive at 10 m/s, keyframes 0.5 s apart"""
        n = int(horizon / 0.5) + 2
        return np.array([[0.5 * m, 5.0 * m, 0.0, 0.0] for m in range(n)])

    @staticmethod
    def _ego(x):
        T = np.eye(4)
        T[0, 3] = x
        return T

    def front_rgb(self, si, kf):
        return (np.random.default_rng(abs(int(kf))).random((self.H, self.W, 3)) * 255).astype(np.uint8)


def make_loader(ds, batch, workers, shuffle=True, drop_last=True, seed=0):
    def winit(w):
        np.random.seed((seed * 1000 + w) % (2 ** 31))
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers, drop_last=drop_last, worker_init_fn=winit, generator=g, persistent_workers=workers > 0,
                      pin_memory=torch.cuda.is_available())


def to_device(b, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


def build(cfg, split):
    """-> dataset for 'train' | 'val'. smoke -> synthetic. Asserts that the train and val scene lists are disjoint (reads both from --nusc-split)."""
    if cfg.pano_gen:
        from . import panogen
        return panogen.build(cfg, split)
    if cfg.smoke and not cfg.cache:
        return SyntheticDS(cfg, 32 if split == "train" else 12, train=split == "train")
    sp = json.load(open(cfg.nusc_split))
    assert_disjoint(sp["train"], sp["val"])
    scenes = load_scenes(cfg.nusc_root, cfg.nusc_version, sp[split], *cfg.hw)
    assert not ({s["name"] for s in scenes} & set(sp["val" if split == "train" else "train"])), "scene leak"
    if not scenes:
        raise SystemExit(f"no {split} scenes with all 6 cameras under {cfg.nusc_root}")
    return PainterDS(scenes, cfg.cache, cfg, train=split == "train", load_rgb=True)
