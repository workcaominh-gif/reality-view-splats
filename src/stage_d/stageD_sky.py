"""Stage D sky: one fixed sky panorama per drive from the real cameras' sky pixels (dashsplat envmap idea), so the chase view's sky
is a real photograph that cannot flicker. Pixels count as sky where the LiDAR cell has no return and the row is above the camera's horizon
(same rule as stageD_fit.build_masks). Panorama: world azimuth 0..360 deg x elevation -3..45 deg at 0.25 deg; unseen cells are filled from the
nearest seen elevation in their column, then across azimuth, then smoothed.
"""
import cv2
import numpy as np

import stageD_fit as S

AZ_RES, EL_MIN, EL_MAX = 0.25, -3.0, 45.0


class SkyPano:
    def __init__(self, D, step=3, cams=(0, 1, 2, 3, 4)):
        EW, EH = int(360 / AZ_RES), int((EL_MAX - EL_MIN) / AZ_RES)
        acc = np.zeros((EH, EW, 3), np.float64)
        cnt = np.zeros((EH, EW), np.float64)
        for c in cams:
            fu, fv, cu, cv_ = D.Kc[c]                                     # 224x384 intrinsics (low-res images)
            hor = D.horizon_row(c)
            for f in range(0, D.N, step):
                path, off = D.stem + S.CAMF[c] + ".jpg", D.joff[c]
                with open(path, "rb") as fh:
                    fh.seek(int(off[f]))
                    buf = fh.read(int(off[f + 1]) - int(off[f]))
                im = cv2.cvtColor(cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                im = cv2.resize(im, (384, 224)) if im.shape[:2] != (224, 384) else im
                cell = (~np.isfinite(D.depth[f, c])) & ((np.arange(28)[:, None] * S.CELL + S.CELL) < hor - 6)
                sky = np.kron(cell, np.ones((S.CELL, S.CELL), bool))[:224, :384]
                if D.row0[c] < 0:
                    sky[:-D.row0[c] + 2] = False
                    sky[200:] = False
                g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.0)
                smooth = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3)) < 4.0              # textureless (far buildings / trees have no LiDAR return either)
                smooth = cv2.erode(smooth.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                sky = cv2.erode(sky.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & smooth
                v, u = np.nonzero(sky)
                if len(v) == 0:
                    continue
                dcam = np.stack([(u + 0.5 - cu) / fu, (v + 0.5 - cv_) / fv, np.ones_like(u, dtype=np.float64)], -1)
                Rw = np.linalg.inv(D.V[c, f].astype(np.float64))[:3, :3]        # cv camera -> world rotation
                dw = dcam @ Rw.T
                az, el = self.angles(dw)
                ii = ((el - EL_MIN) / AZ_RES).astype(int)
                jj = (az / AZ_RES).astype(int) % EW
                ok = (ii >= 0) & (ii < EH) & (el > 1.0)
                np.add.at(acc, (ii[ok], jj[ok]), im[v[ok], u[ok]].astype(np.float64))
                np.add.at(cnt, (ii[ok], jj[ok]), 1)
        seen = cnt > 0
        pano = np.zeros_like(acc)
        pano[seen] = acc[seen] / cnt[seen][:, None]
        self.seen_frac = float(seen.mean())
        for j in range(EW):                                               # fill each column from its nearest seen elevation
            col = seen[:, j]
            if col.any():
                idx = np.nonzero(col)[0]
                near = idx[np.abs(np.arange(EH)[:, None] - idx[None]).argmin(1)]
                pano[:, j] = pano[near, j]
        has = seen.any(0)
        if has.any() and not has.all():                                   # columns never seen: nearest seen azimuth (circular)
            idx = np.nonzero(has)[0]
            for j in np.nonzero(~has)[0]:
                d = np.minimum(np.abs(idx - j), EW - np.abs(idx - j))
                pano[:, j] = pano[:, idx[d.argmin()]]
        pano = cv2.GaussianBlur(pano.astype(np.float32), (0, 0), 6)
        self.pano = pano
        print(f"sky panorama: {self.seen_frac * 100:.0f}% of cells seen", flush=True)

    @staticmethod
    def angles(d):
        az = np.degrees(np.arctan2(d[..., 1], d[..., 0])) % 360
        el = np.degrees(np.arctan2(d[..., 2], np.hypot(d[..., 0], d[..., 1])))
        return az, el

    def lookup(self, Vinv, K, W, H):
        """sky colour [H,W,3] (float 0..255) and elevation [H,W] for every pixel of a camera with cv->world Vinv"""
        u, v = np.meshgrid(np.arange(W, dtype=np.float64) + 0.5, np.arange(H, dtype=np.float64) + 0.5)
        d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ Vinv[:3, :3].T
        az, el = self.angles(d)
        mx = (az / AZ_RES).astype(np.float32)
        my = np.clip((el - EL_MIN) / AZ_RES, 0, self.pano.shape[0] - 1).astype(np.float32)
        col = cv2.remap(self.pano, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        return col, el
