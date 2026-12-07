"""Gate table from the four arms' eval_<arm>.json:  python -m painter.compare DIR   (DIR has eval_none.json, eval_fov.json, eval_random.json, eval_oracle.json)
Proposed gates (author to confirm): fov closes >= 50 % of the LPIPS gap none -> oracle on side/back cameras; fov beats random by >= 10 % LPIPS (side/back); 0 % empty pixels; >= 30 fps on a 4090."""
import json
import sys
from pathlib import Path


def main():
    d = Path(sys.argv[1])
    R = {a: json.load(open(d / f"eval_{a}.json")) for a in ("none", "fov", "random", "oracle") if (d / f"eval_{a}.json").exists()}
    lp = {a: r["results"]["model"]["lpips"] for a, r in R.items()}
    sb = lambda a: lp[a]["side_back_mean"]  # noqa: E731
    print("LPIPS (alex), side+back cameras mean / all-camera mean / front:")
    for a in R:
        print(f"  {a:8s} {sb(a):.4f}  {lp[a]['mean_over_cameras']:.4f}  {lp[a]['CAM_FRONT']:.4f}   steps {R[a]['steps_trained']}")
    for b in ("copy_front", "best_memory_frame", "mean_image", "taesd_roundtrip"):
        x = next(iter(R.values()))["results"][b]["lpips"]
        print(f"  [{b}] {x['side_back_mean']:.4f}  {x['mean_over_cameras']:.4f}  {x['CAM_FRONT']:.4f}")
    g = {}
    if {"none", "fov", "oracle"} <= set(R):
        g["gap_closed_fov"] = (sb("none") - sb("fov")) / max(sb("none") - sb("oracle"), 1e-9)
        print(f"gap closed by fov (side/back): {g['gap_closed_fov']:.1%}   gate >= 50%: {'PASS' if g['gap_closed_fov'] >= 0.5 else 'FAIL'}")
    if {"fov", "random"} <= set(R):
        g["fov_vs_random"] = (sb("random") - sb("fov")) / sb("random")
        print(f"fov better than random by (side/back LPIPS): {g['fov_vs_random']:.1%}   gate >= 10%: {'PASS' if g['fov_vs_random'] >= 0.10 else 'FAIL'}")
    for a, r in R.items():
        print(f"{a}: empty pixel fraction {r['empty_pixel_fraction']}  fps {r['fps_batch1']}")
    json.dump(g, open(d / "gates.json", "w"), indent=1)


if __name__ == "__main__":
    main()
