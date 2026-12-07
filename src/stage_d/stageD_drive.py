"""Stage D batch driver for the 5 fixed drives (Colab). Every step has a time cap; results are mirrored to Drive.

  python stageD_drive.py fit dense_city highway ...     # GPU A: data prep + stageD_fit.py, work files -> Drive v8/stageD/work_<tag>/
  python stageD_drive.py gen dense_city highway ... [--wait 7200] [--ref any] [--name v2]
                                                        # GPU B: waits for the Drive work files, stageD_gen.py, stageD_report.py -> Drive v8/stageD/
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
G = "data/world_gt"
DRV = G + "/v8/stageD"
LOC = "work/stageD"
DRIVES = dict(dense_city="9243656068381062947", highway="2506799708748258165", hard_brake="902001779062034993",
              cut_in="7799643635310185714", night="11901761444769610243")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def prep(tag):
    """copy the drive's full shard (+HR sidecars) to local disk; returns the local stem"""
    seg = DRIVES[tag]
    best = None
    for ann in glob.glob(f"{G}/full/waymo_val*/{seg}_*.ann.npz"):
        z = np.load(ann, allow_pickle=False)
        if not {"depth_all", "objx", "cam_ext"} <= set(z.files):
            continue
        st = ann[:-len(".ann.npz")]
        rank = (os.path.exists(st + ".hr.npz"), len(glob.glob(st + ".hr*.jpg")))
        if best is None or rank > best[0]:
            best = (rank, st)
    assert best, f"no full shard for {tag}"
    st = best[1]
    os.makedirs(f"{LOC}/data", exist_ok=True)
    dst = f"{LOC}/data/" + os.path.basename(st)
    for f in glob.glob(st + ".*"):
        d = dst + f[len(st):]
        if not os.path.exists(d) or os.path.getsize(d) != os.path.getsize(f):
            shutil.copy(f, d)
    log(tag, "data", st, "->", dst)
    return dst


def run(cmd, cap, logf):
    log("run", cmd)
    with open(logf, "a") as fh:
        r = subprocess.run(f"timeout {cap} {cmd}", shell=True, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE)
    log("exit", r.returncode, logf)
    return r.returncode


def do_fit(tag, a):
    stem = prep(tag)
    work = f"{LOC}/work_{tag}"
    dw = f"{DRV}/work_{tag}"
    if os.path.exists(f"{dw}/movers.pt") and not a.force:
        log(tag, "fit already on Drive, skip")
        return
    if tag == "dense_city" and os.path.exists(f"{LOC}/work/movers.pt") and not a.force:
        work = f"{LOC}/work"                                     # Part 1 fit of dense_city
    elif not os.path.exists(f"{work}/movers.pt") or a.force:
        run(f"python stageD_fit.py --stem {stem} --out {work} --fit-secs {a.fit_secs}", a.fit_secs + 1500, f"{LOC}/fit_{tag}.log")
    os.makedirs(dw, exist_ok=True)
    for f in ("static.pt", "movers.pt", "fit_report.json"):
        if os.path.exists(f"{work}/{f}"):
            shutil.copy(f"{work}/{f}", f"{dw}/{f}")
    log(tag, "fit -> Drive", dw)


def do_gen(tag, a):
    dw = f"{DRV}/work_{tag}"
    t0 = time.time()
    while not os.path.exists(f"{dw}/movers.pt"):
        if time.time() - t0 > a.wait:
            log(tag, "no fit on Drive after wait, skip")
            return
        time.sleep(60)
    time.sleep(20)
    while True:                                                   # never squeeze other jobs: Difix + render need ~13 GB
        free = int(subprocess.run("nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout.split()[0])
        if free >= a.need_mb:
            break
        if time.time() - t0 > a.wait:
            log(tag, f"GPU never had {a.need_mb} MB free, skip")
            return
        log(tag, f"waiting for GPU memory ({free} MB free)")
        time.sleep(120)
    stem = prep(tag)
    work = f"{LOC}/work_{tag}"
    os.makedirs(work, exist_ok=True)
    for f in ("static.pt", "movers.pt", "fit_report.json"):
        if os.path.exists(f"{dw}/{f}"):
            shutil.copy(f"{dw}/{f}", f"{work}/{f}")
    out = f"{LOC}/gen_{tag}_{a.name}"
    rc = run(f"python stageD_gen.py --stem {stem} --work {work} --out {out} --ref {a.ref} --temporal {a.temporal} --max_frames {a.max_frames} {a.gen_args}",
             a.gen_cap, f"{LOC}/gen_{tag}_{a.name}.log")
    if rc != 0:
        return
    import json
    gr = json.load(open(f"{out}/gen_report.json"))["summary"]
    fj = json.load(open(f"{work}/fit_report.json")) if os.path.exists(f"{work}/fit_report.json") else {}
    extra = dict(ref_switches=gr["ref_switches"], ref_cams=gr["ref_cams"], gen_sec=gr["sec"], variant=a.name)
    fit_json = f"{work}/fit_for_report.json"
    json.dump(dict(psnr_heldout=fj.get("psnr_heldout_with_movers_nonsky", fj.get("psnr_heldout_static_masked")),
                   psnr_train=fj.get("psnr_train"), n_gauss=fj.get("n_gauss")), open(fit_json, "w"))
    tagv = tag if a.name == "v2" or a.main else f"{tag}_{a.name}"
    rep_out = f"{LOC}/report"
    run(f"python stageD_report.py drive --tag {tagv} --seg {DRIVES[tag]} --splat {out}/splat --photo {out}/final --real {out}/real "
        f"--fit_json {fit_json} --extra '{json.dumps(extra)}' --out {rep_out} --backup {DRV}", 1200, f"{LOC}/report.log")
    run(f"python stageD_report.py readme --out {rep_out}", 120, f"{LOC}/report.log")
    shutil.copy(f"{rep_out}/README.md", f"{DRV}/README.md")
    log(tag, "gen + report done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "gen"]); ap.add_argument("tags", nargs="+")
    ap.add_argument("--fit_secs", type=int, default=1500); ap.add_argument("--force", action="store_true")
    ap.add_argument("--wait", type=int, default=7200); ap.add_argument("--need_mb", type=int, default=13000); ap.add_argument("--gen_cap", type=int, default=2400)
    ap.add_argument("--ref", default="any"); ap.add_argument("--temporal", type=int, default=1)
    ap.add_argument("--max_frames", type=int, default=200); ap.add_argument("--gen_args", default="", help="extra stageD_gen.py flags"); ap.add_argument("--name", default="v2"); ap.add_argument("--main", type=int, default=0, help="1: report under the plain drive tag (the published video)")
    a = ap.parse_args()
    for t in a.tags:
        try:
            do_fit(t, a) if a.cmd == "fit" else do_gen(t, a)
        except Exception as e:  # keep going with the next drive
            log(t, "FAILED", repr(e))
    log("all done")


if __name__ == "__main__":
    sys.exit(main())
