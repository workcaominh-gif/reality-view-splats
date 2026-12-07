"""CPU checks of the occupancy layout condition (occ_cond.py).   PYTHONPATH=. python -m painter.smoke_occ"""
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from . import geom as G
from . import occ_cond as OC
from . import panoimg as PI
from .smoke import _small, ok

R_CAM = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])                  # camera (OpenCV) -> ego: cam z = ego x forward
O_CAM = np.array([1.5, 0.0, 1.5])
T_CAM = np.eye(4); T_CAM[:3, :3] = R_CAM; T_CAM[:3, 3] = O_CAM
GRID_T = OC.synth_T_g2e()


def analytic(o, d, max_t=45.0):
    """ground (class 11) + SYNTH_BOXES, first hit: cls [N], t [N] (0 / inf where nothing within max_t)"""
    tg = np.where(d[:, 2] < -1e-6, -o[2] / np.minimum(d[:, 2], -1e-9), np.inf)
    best, cls = tg.copy(), np.where(np.isfinite(tg), 11, 0)
    for c, ctr, half in OC.SYNTH_BOXES:
        tb = OC.ray_box(o, d, ctr, half)
        m = tb < best
        best, cls = np.where(m, tb, best), np.where(m, c, cls)
    cls = np.where(best <= max_t, cls, 0)
    return cls, best


def compare(name, dirs, o, grid, T=GRID_T):
    cls, dist, valid = OC.render_rays(grid[None], torch.as_tensor(T, dtype=torch.float32)[None], torch.as_tensor(o, dtype=torch.float32)[None], dirs[None], 60.0, 0.1)
    ac, at = analytic(o, dirs.T.numpy())
    far = (at > 45.0) & (at < 80.0)                                              # edge of the grid / range: ambiguous, skipped
    sel = ~far
    c = cls[0].numpy()
    same = (c[sel] == ac[sel]).mean()
    hit = sel & (ac > 0) & (c == ac)
    derr = float(np.abs(dist[0].numpy()[hit] - at[hit]).max()) if hit.any() else 0.0
    ok(f"{name}: class matches the analytic first hit on {100 * same:.2f}% of {int(sel.sum())} rays, max distance error {derr:.3f} m", same >= 0.985 and derr <= 0.21, f"classes seen {sorted(set(ac[sel].tolist()))}")
    return cls, dist, valid


def test_palette_and_render():
    P = OC.PALETTE[1:17]
    dm = torch.cdist(P, P) + torch.eye(16) * 9
    ok("palette: 16 classes, all rows non-zero, distinct (min pairwise distance %.2f)" % float(dm.min()), bool((P.abs().sum(1) > 0).all()) and float(dm.min()) >= 0.09)
    grid = OC.voxelise_world(OC.SYNTH_BOXES, 0.0, GRID_T)
    ok("synthetic grid: ground voxels, car, truck, vegetation present", {11, 4, 10, 16} <= set(np.unique(grid.numpy()).tolist()))
    pm = G.plucker_map(G.latent_K(torch.tensor(G.scale_K(np.array([[1266.0, 0, 800], [0, 1266.0, 450], [0, 0, 1]]), 288, 512), dtype=torch.float32))[None], torch.tensor(T_CAM, dtype=torch.float32)[None], 36, 64)
    compare("pinhole view (36 x 64 latent cells, camera looking at the car)", pm[0, :3].reshape(3, -1), O_CAM, grid)
    d = PI.pano_dirs(32, 256).reshape(3, -1)
    cls, dist, valid = compare("panorama 32 x 256 (all 360 deg incl. behind the car)", d, O_CAM, grid)
    th = torch.atan2(d[1], d[0]).numpy()
    back = (np.abs(th) > 2.6) & (cls[0].numpy() > 0)
    ok("panorama: the truck behind-left is rendered behind the car (class 10 in columns with |yaw| > 150 deg)", bool((cls[0].numpy()[back] == 10).any()))
    ch = OC.encode(cls, dist, valid, 60.0)
    ok("encoding: 6 channels, distance in [0, 1], valid in {0, 1}, no-hit rays are all-zero class", ch.shape[1] == 6 and float(ch[:, 4].min()) >= 0 and float(ch[:, 4].max()) <= 1 and bool((ch[:, :4][:, :, cls[0] == 0] == 0).all()))
    emb = OC.cond_from_batch(_small(arch="sdturbo", obj="gan1", canvas="flat", occ_cond="gt"), dict(occ=grid[None], occ_T=torch.tensor(GRID_T, dtype=torch.float32)[None], Ktgt=torch.tensor(G.scale_K(np.array([[1266.0, 0, 800], [0, 1266.0, 450], [0, 0, 1]]), 96, 160), dtype=torch.float32)[None], Ttgt=torch.tensor(T_CAM, dtype=torch.float32)[None]), "pinhole")
    ok("cond_from_batch: [B, 6, 12, 20] at latent resolution", tuple(emb.shape) == (1, 6, 12, 20))
    unk = torch.full(OC.GRID, OC.UNK, dtype=torch.uint8)
    c2, d2, v2 = OC.render_rays(unk[None], torch.tensor(GRID_T, dtype=torch.float32)[None], torch.tensor(O_CAM, dtype=torch.float32)[None], d[None], 60.0, 0.1)
    ok("unobserved grid: every ray invalid, class none", not bool(v2.any()) and not bool(c2.any()))


def test_frame_convention():
    """the same world seen from two egos (B = A rotated by 90 deg and moved by (5, -3, 0)) with each its own grid and T_g2e: the same global rays give the same render"""
    RB = np.array([[0, -1.0, 0], [1, 0, 0], [0, 0, 1]]); tB = np.array([5.0, -3.0, 0.0])
    TB2A = np.eye(4); TB2A[:3, :3] = RB; TB2A[:3, 3] = tB
    gA = OC.voxelise_world(OC.SYNTH_BOXES, 0.0, GRID_T)
    gB = OC.voxelise_world(OC.SYNTH_BOXES, 0.0, TB2A @ GRID_T)                   # grid B -> ego B -> ego A (= world)
    d = PI.pano_dirs(16, 128).reshape(3, -1)
    oA = O_CAM
    oB = RB.T @ (oA - tB)
    dB = torch.as_tensor(RB.T, dtype=torch.float32) @ d
    TA = torch.tensor(GRID_T, dtype=torch.float32)[None]
    a = OC.render_rays(gA[None], TA, torch.tensor(oA, dtype=torch.float32)[None], d[None])
    b = OC.render_rays(gB[None], TA, torch.tensor(oB, dtype=torch.float32)[None], dB[None])
    same = (a[0] == b[0]).float().mean()
    de = float((a[1] - b[1])[(a[0] > 0) & (b[0] > 0)].abs().max())
    ok(f"frame convention: rotated / translated ego, same world, same global rays -> same render ({100 * float(same):.2f}% same class, max dist diff {de:.3f} m)", float(same) > 0.99 and de < 0.21)


def _idx(g):
    return tuple(int(np.floor((g[i] - OC.PC_MIN[i]) / OC.VOX)) for i in range(3))


def test_accumulate():
    boxes = [(4, (20.0, 3.0, 0.75), (1.0, 1.0, 0.75)), (10, (35.0, -3.0, 1.0), (1.0, 1.0, 1.0))]
    frames, T, ts = [], [], []
    for j, x in enumerate(range(0, 55, 5)):                                       # drive forward 5 m / s past both objects
        E = np.eye(4); E[0, 3] = float(x)
        g2w = E @ GRID_T
        g = OC.voxelise_world(boxes, 0.0, g2w)
        wed = OC.front_wedge_mask(GRID_T, T_CAM)
        gm = torch.where(wed, g, torch.full_like(g, OC.UNK))
        frames.append(dict(grid=gm, g2w=g2w, t=float(j))); T.append(g2w); ts.append(float(j))
    cur = frames[-1]
    now = OC.accumulate([cur], cur["g2w"], cur["t"])[0]
    acc, age = OC.accumulate(frames, cur["g2w"], cur["t"], hist_s=12.0)
    RT = GRID_T[:3, :3]
    def vox(world_rel_ego):                                                        # ego_t point -> voxel index of the current grid
        return _idx(RT.T @ (np.array(world_rel_ego) - GRID_T[:3, 3]))
    i1, i2 = vox((20 - 50, 3, 0.75)), vox((35 - 50, -3, 1.0))                     # the two objects, now 30 m and 15 m BEHIND the car
    ok("accumulate: the car passed 30 m ago is in the accumulated grid behind the car (class 4), the truck 15 m behind (class 10)", int(acc[i1]) == 4 and int(acc[i2]) == 10, f"{int(acc[i1])} {int(acc[i2])}")
    ok("accumulate: with only the current frame the same voxels are unknown (the wedge sees nothing behind)", int(now[i1]) == OC.UNK and int(now[i2]) == OC.UNK)
    ok("accumulate: age of the remembered car = time since it was seen (> 0 s), -1 where never observed", float(age[i1]) > 0 and float(age[vox((-45, 40, 0.5))]) == -1.0, f"age {float(age[i1]):.1f} s")
    short = OC.accumulate(frames, cur["g2w"], cur["t"], hist_s=2.0)[0]
    ok("accumulate: observations older than hist_s are forgotten (2 s window forgets the car)", int(short[i1]) == OC.UNK)
    c = OC.grid_centres()[..., :2].norm(dim=-1) <= 50
    fr_now, fr_acc = float(((now != OC.UNK) & c).sum() / c.sum()), float(((acc != OC.UNK) & c).sum() / c.sum())
    print(f"   visible fraction of the 50 m disc (synthetic straight drive, 5 m / s, 64 deg cone): current frame {100 * fr_now:.1f}%, accumulated over 12 s {100 * fr_acc:.1f}%", flush=True)
    ok("accumulate: the accumulated area is larger than the current wedge", fr_acc > fr_now)


def _flags(pano):
    f = ["--arch", "sdturbo", "--obj", "gan1", "--canvas", "depth", "--cv-conf", "true", "--g2-ckpt", "x.pt", "--occ-cond", "gt", "--w-layout", "0.5"]
    return f + (["--pano-gen", "true", "--pg-hw", "8x64", "--pg-crop", "16", "--pg-margin", "2"] if pano else ["--nbr-p", "0.5"])


def test_end_to_end():
    from . import evaluate as E
    from . import model as M
    from . import runtime as RT
    from . import train as T
    from . import yaw_video as Y
    from .config import parse
    for pano in (False, True):
        tag = "pano" if pano else "view"
        tmp = Path(tempfile.mkdtemp(prefix="painter_occ_"))
        FL = _flags(pano)
        base = ["--smoke", "true", "--out", str(tmp / "run"), "--ckpt-mirror", str(tmp / "mirror"), "--gan-start", "2", "--arm", "occ" + tag] + FL
        ok(f"[{tag}] train --occ-cond gt --w-layout 0.5: 4 steps", T.main(base + ["--steps", "4"]) == 0)
        ck = torch.load(tmp / "run" / "latest.pt", weights_only=False)
        ok(f"[{tag}] checkpoint remembers occ_cond", ck["cfg"]["occ_cond"] == "gt")
        ev = ["--smoke", "true", "--out", str(tmp / "ev"), "--arm", "occ" + tag, "--ckpt", str(tmp / "run" / "latest.pt"), "--res", "96x160"] + FL
        ok(f"[{tag}] evaluate", E.main(ev + (["--sheets", "1"] if pano else ["--batch", "4", "--sheets", "1"])) == 0)
        try:
            Y.main(ev + ["--vid-name", "occ" + tag]); okk = True
        except Exception as e:                                          # noqa: BLE001
            import traceback; traceback.print_exc(); okk = False
        ok(f"[{tag}] yaw_video", okk)
        cfg_off, _ = parse(["--smoke", "true", "--res", "96x160"] + _flags(pano)[:6 + 2 * 2][:0] + [x for i, x in enumerate(FL) if not (FL[i] in ("--occ-cond", "--w-layout") or (i > 0 and FL[i - 1] in ("--occ-cond", "--w-layout")))])
        try:
            RT.load_into(M.build_net(cfg_off), {}, ck["cfg"], cfg_off, "x.pt"); loud = False
        except SystemExit as e:
            loud = "occ-cond" in str(e)
        ok(f"[{tag}] loading an --occ-cond gt checkpoint without the flag fails loudly", loud)
        shutil.rmtree(tmp)
    try:
        parse(["--occ-cond", "gt", "--arch", "small"]); loud = False
    except SystemExit as e:
        loud = "sdturbo" in str(e)
    ok("--occ-cond with --arch small refused", loud)


if __name__ == "__main__":
    torch.set_num_threads(4)
    test_palette_and_render()
    test_frame_convention()
    test_accumulate()
    test_end_to_end()
    print("ALL OCC CHECKS PASSED")
