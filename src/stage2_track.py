"""Stage 2: Unsupervised multi-view physical module tracking directly on final geo_IR polygons.

Fixes G10 bugs:
- Runs directly on Stage 1's single-source-of-truth geo JSON (eliminates geo1 vs geo2 mismatch & cp=NaN).
- Includes single-panel grayscale frames (no len >= 2 exclusion).
- Mosaic coordinates G are used ONLY for geometric clustering into module IDs, NEVER as classifier features.
"""
from __future__ import annotations

import collections
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr

from .palette import ir_to_temperature_gray
from .utils import (
    min_area_quad,
    read_json,
    read_rgb_image,
    rectify_panel,
    resolve_path,
    set_global_seed,
    sha256_file,
    write_json,
)


def _highpass_basis(H: int, W: int, margin: int = 3):
    yy, xx = np.mgrid[0:H, 0:W]
    xs, ys = (xx / float(W) - 0.5).ravel(), (yy / float(H) - 0.5).ravel()
    B = np.c_[np.ones(W * H), xs, ys, xs * ys, xs**2, ys**2, xs**3, ys**3]
    inner = np.zeros((H, W), dtype=bool)
    inner[margin:-margin, margin:-margin] = True
    I = inner.ravel()
    Bi = B[I]
    PJ = np.linalg.pinv(Bi)
    return inner, I, Bi, PJ


def build_colored_tracks(
    geo_ir: Dict[str, List[Dict[str, Any]]],
    colored_keys: Sequence[str],
    test_root: Path,
    lut: np.ndarray,
    tcfg: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    """Pose-graph mosaic clustering for pseudo-color IR flight -> 100% panels mapped to physical module IDs."""
    frames = sorted(k for k in colored_keys if k in geo_ir and len(geo_ir[k]) > 0)
    if not frames:
        return dict(
            T=np.zeros(0, dtype=np.int64),
            F=np.zeros(0, dtype=np.int64),
            G=np.zeros((0, 2), dtype=np.float32),
            key=np.array([], dtype=str),
            idx=np.zeros(0, dtype=np.int64),
            frames=np.array([], dtype=str),
        )

    W, H = 32, 48
    _, I, Bi, PJ = _highpass_basis(H, W, margin=3)
    F_list, Q_list, X_list, key_list, idx_list = [], [], [], [], []
    for f, k in enumerate(frames):
        rgb = read_rgb_image(test_root / k)
        g, _ = ir_to_temperature_gray(rgb, lut)
        for i, o in enumerate(geo_ir[k]):
            q = min_area_quad(o["points"])
            crop, _ = rectify_panel(g, q, H, W, interpolation=cv2.INTER_LINEAR)
            c = crop.astype(np.float32).ravel()[I]
            c = c - Bi @ (PJ @ c)
            F_list.append(f)
            Q_list.append(q)
            X_list.append(c)
            key_list.append(k)
            idx_list.append(i)

    F_arr = np.array(F_list, dtype=np.int64)
    Q_arr = np.array(Q_list, dtype=np.float64)
    X_arr = np.array(X_list, dtype=np.float32)
    cen = Q_arr.mean(axis=1)
    scale = 1.4826 * np.median(np.abs(X_arr), axis=1, keepdims=True) + 1.0
    X_arr = np.clip(X_arr / scale, -6.0, 6.0)
    byf = [np.flatnonzero(F_arr == f) for f in range(len(frames))]
    for a in byf:
        if len(a) > 0:
            X_arr[a] -= np.median(X_arr[a], axis=0)
    X_arr -= X_arr.mean(axis=1, keepdims=True)
    X_arr /= np.linalg.norm(X_arr, axis=1, keepdims=True) + 1e-6

    # Pairwise offset voting
    E_rows = []
    for i in range(len(frames)):
        a = byf[i]
        if len(a) == 0:
            continue
        for j in range(i + 1, len(frames)):
            b = byf[j]
            if len(b) == 0:
                continue
            K = X_arr[a] @ X_arr[b].T
            off = cen[b][None] - cen[a][:, None]
            topk = min(20, K.size)
            cand = []
            for t in np.argpartition(-K, topk - 1, axis=None)[:topk]:
                u, v = np.unravel_index(t, K.shape)
                o = off[u, v]
                if any(np.abs(o - c[0]).max() < 12.0 for c in cand):
                    continue
                near = (np.abs(off - o) < [10.0, 15.0]).all(axis=2)
                n = int(near.sum())
                if n < 6:
                    continue
                mean_k = float(K[near].mean())
                cand.append((np.median(off[near], axis=0), mean_k * np.sqrt(n), mean_k, n))
            if not cand:
                continue
            cand.sort(key=lambda c: -c[1])
            z2 = cand[1][1] if len(cand) > 1 else 0.0
            E_rows.append((i, j, cand[0][0][0], cand[0][0][1], cand[0][1], cand[0][2], cand[0][3], z2))

    N = len(frames)
    X_pose = np.zeros((N, 2), dtype=np.float64)
    comp = np.arange(N, dtype=np.int64)
    deg = np.zeros(N, dtype=np.int64)

    if E_rows:
        E = np.array(E_rows, dtype=np.float64)
        sel = (
            (E[:, 5] > float(tcfg["min_edge_corr"]))
            & (E[:, 4] > float(tcfg["runner_up_ratio"]) * E[:, 7])
            & (E[:, 6] >= int(tcfg["min_pair_matches"]))
        )
        E = E[sel]
        if len(E) > 0:
            ii, jj = E[:, 0].astype(int), E[:, 1].astype(int)
            D_off = {(int(a), int(b)): o for a, b, o in zip(ii, jj, E[:, 2:4])}
            nb = collections.defaultdict(set)
            for a, b in D_off:
                nb[a].add(b)
                nb[b].add(a)
            get_off = lambda a, b: D_off[a, b] if (a, b) in D_off else -D_off[b, a]
            sup = collections.defaultdict(lambda: [0, 0])
            tol = float(tcfg["triangle_tol_px"])
            for (a, b), o in D_off.items():
                for k in nb[a] & nb[b]:
                    ok = bool(np.abs(get_off(a, k) + get_off(k, b) - o).max() < tol)
                    sup[a, b][0] += int(ok)
                    sup[a, b][1] += 1
            keep = np.array([sup[a, b][1] == 0 or sup[a, b][0] / sup[a, b][1] >= 0.5 for a, b in zip(ii, jj)])
            E = E[keep]
            ii, jj = ii[keep], jj[keep]
            if len(E) > 0:
                w = np.ones(len(E), dtype=np.float64)
                for _ in range(40):
                    r = np.arange(len(E))
                    A = coo_matrix((np.r_[w, -w], (np.r_[r, r], np.r_[ii, jj])), shape=(len(E), N)).tocsr()
                    for dim in range(2):
                        X_pose[:, dim] = lsqr(A, w * E[:, 2 + dim], damp=1e-6)[0]
                    res = np.hypot(X_pose[ii, 0] - X_pose[jj, 0] - E[:, 2], X_pose[ii, 1] - X_pose[jj, 1] - E[:, 3])
                    w = np.sqrt(1.0 / (1.0 + (res / 8.0) ** 2))
                good = res < float(tcfg["inlier_residual_px"])
                cc = np.arange(N)

                def _find(x: int) -> int:
                    while cc[x] != x:
                        cc[x] = cc[cc[x]]
                        x = cc[x]
                    return x

                for e in np.flatnonzero(good):
                    cc[_find(int(ii[e]))] = _find(int(jj[e]))
                comp = np.unique([_find(x) for x in range(N)], return_inverse=True)[1]
                deg = np.bincount(np.r_[ii[good], jj[good]], minlength=N)

    # Greedy clustering in mosaic coordinates per connected component
    G_pos = cen + X_pose[F_arr]
    T = -np.ones(len(F_arr), dtype=np.int64)
    nt = 0
    tol_xy = np.array(tcfg["cluster_tol_xy"], dtype=np.float64)
    for c in range(int(comp.max()) + 1):
        ids = np.flatnonzero(comp[F_arr] == c)
        order = ids[np.argsort(-deg[F_arr[ids]], kind="mergesort")]
        P_sums: List[np.ndarray] = []
        cnts: List[int] = []
        frs: List[set] = []
        for idx_p in order:
            if P_sums:
                means = np.array(P_sums) / np.array(cnts)[:, None]
                q = np.abs(means - G_pos[idx_p])
                ok = [k for k in np.flatnonzero((q < tol_xy).all(axis=1)) if int(F_arr[idx_p]) not in frs[k]]
            else:
                ok = []
            if ok:
                k_best = min(ok, key=lambda k: float(q[k].sum()))
                P_sums[k_best] = P_sums[k_best] + G_pos[idx_p]
                cnts[k_best] += 1
                frs[k_best].add(int(F_arr[idx_p]))
                T[idx_p] = nt + k_best
            else:
                P_sums.append(G_pos[idx_p].copy())
                cnts.append(1)
                frs.append({int(F_arr[idx_p])})
                T[idx_p] = nt + len(P_sums) - 1
        nt += len(P_sums)

    assert (T >= 0).all(), "Every colored panel must receive a valid module ID"
    return dict(
        T=T,
        F=F_arr,
        G=G_pos.astype(np.float32),
        comp=comp,
        key=np.array(key_list),
        idx=np.array(idx_list, dtype=np.int64),
        frames=np.array(frames),
    )


def build_gray_tracks(
    geo_ir: Dict[str, List[Dict[str, Any]]],
    gray_keys: Sequence[str],
    test_root: Path,
    lut: Optional[np.ndarray],
    tcfg: Dict[str, Any],
    seed: int = 2026,
) -> Dict[str, np.ndarray]:
    """Affine + cycle-consistent same-module tracking across ALL frames (grayscale IR when lut provided, EO when lut is None)."""
    frames = sorted(k for k in gray_keys if k in geo_ir and len(geo_ir[k]) > 0)
    if not frames:
        return dict(
            T=np.zeros(0, dtype=np.int64),
            F=np.zeros(0, dtype=np.int64),
            key=np.array([], dtype=str),
            idx=np.zeros(0, dtype=np.int64),
            frames=np.array([], dtype=str),
        )

    W, H = 32, 48
    inner, I, Bi, PJ = _highpass_basis(H, W, margin=3)
    F_list, Q_list, X_list, key_list, idx_list = [], [], [], [], []
    for f, k in enumerate(frames):
        rgb = read_rgb_image(test_root / k)
        if lut is not None:
            g, _ = ir_to_temperature_gray(rgb, lut)
        else:
            g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        g_blur = cv2.GaussianBlur(g, (0, 0), 0.7)
        for i, o in enumerate(geo_ir[k]):
            q = min_area_quad(o["points"])
            crop, _ = rectify_panel(g_blur, q, H, W, interpolation=cv2.INTER_AREA)
            c = crop.astype(np.float32).ravel()[I]
            c = c - Bi @ (PJ @ c)
            F_list.append(f)
            Q_list.append(q)
            X_list.append(c)
            key_list.append(k)
            idx_list.append(i)

    F_arr = np.array(F_list, dtype=np.int64)
    Q_arr = np.array(Q_list, dtype=np.float64)
    X_arr = np.array(X_list, dtype=np.float32)
    cen = Q_arr.mean(axis=1)
    area = np.array([abs(cv2.contourArea(q.astype(np.float32))) for q in Q_arr], dtype=np.float64)
    scale = 1.4826 * np.median(np.abs(X_arr), axis=1, keepdims=True) + 0.7
    X_arr = np.clip(X_arr / scale, -5.0, 5.0)
    byf = [np.flatnonzero(F_arr == f) for f in range(len(frames))]

    # PCA whitening (removes periodic panel/table pattern) for both 0 and 180 deg orientations
    full = np.zeros((len(X_arr), H, W), dtype=np.float32)
    full[:, inner] = X_arr
    flip = full[:, ::-1, ::-1][:, inner]
    Z = np.concatenate([X_arr, flip], axis=0)
    Z = Z - Z.mean(axis=0)
    rng = np.random.default_rng(seed)
    sub_n = min(6000, len(Z))
    _, _, Vt = np.linalg.svd(Z[rng.choice(len(Z), sub_n, replace=False)], full_matrices=False)
    K_pc = min(40, Vt.shape[0])
    Z = Z - (Z @ Vt[:K_pc].T) @ Vt[:K_pc]
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-6
    X0, X1 = Z[: len(X_arr)], Z[len(X_arr) :]

    med = np.array([np.sqrt(max(float(np.median(area[a])), 1.0)) for a in byf], dtype=np.float64)
    hom = np.concatenate([Q_arr, np.ones((len(Q_arr), 4, 1))], axis=2)

    E_rows = []
    for i in range(len(frames)):
        a = byf[i]
        if len(a) < 2:
            continue
        for j in range(i + 1, len(frames)):
            b = byf[j]
            if len(b) < 2 or not (0.55 < med[i] / med[j] < 1.8):
                continue
            best = None
            for rot, Xb in ((0, X0), (1, X1)):
                K = X0[a] @ Xb[b].T
                kk = min(8, K.size)
                for t in np.argpartition(-K, kk - 1, axis=None)[:kk]:
                    u, v = np.unravel_index(t, K.shape)
                    if K[u, v] < 0.25:
                        continue
                    qb = Q_arr[b[v]] if not rot else np.roll(Q_arr[b[v]], 2, axis=0)
                    A, *_ = np.linalg.lstsq(hom[a[u]], qb, rcond=None)
                    pr = np.c_[cen[a], np.ones(len(a))] @ A
                    dd = np.linalg.norm(pr[:, None] - cen[b][None], axis=2)
                    near = dd < 0.25 * med[j]
                    n = int(near.sum())
                    if n < 2:
                        continue
                    sc = float(K[near].mean())
                    z_sc = sc * np.sqrt(n)
                    if best is None or z_sc > best[0]:
                        best = (z_sc, sc, n, rot, int(u), int(v))
            if best is not None:
                E_rows.append((i, j, *best))

    par = np.arange(len(F_arr), dtype=np.int64)
    mem = {t: {int(F_arr[t])} for t in range(len(F_arr))}

    def _find(t: int) -> int:
        while par[t] != t:
            par[t] = par[par[t]]
            t = par[t]
        return t

    if E_rows:
        E = np.array(E_rows, dtype=np.float64)
        sel = E[(E[:, 3] > float(tcfg["min_corr"])) & (E[:, 2] > float(tcfg["min_z"]))]
        sel = sel[np.argsort(-sel[:, 2])]

        def _match_pair(e):
            i, j, _, _, _, rot, u, v = e
            i, j, rot, u, v = int(i), int(j), int(rot), int(u), int(v)
            a, b = byf[i], byf[j]
            qb = Q_arr[b[v]] if not rot else np.roll(Q_arr[b[v]], 2, axis=0)
            A, *_ = np.linalg.lstsq(hom[a[u]], qb, rcond=None)
            for _ in range(2):
                pr = np.c_[cen[a], np.ones(len(a))] @ A
                dd = np.linalg.norm(pr[:, None] - cen[b][None], axis=2)
                uu, vv = np.where(dd < 0.3 * med[j])
                if len(uu) >= 4:
                    A, *_ = np.linalg.lstsq(np.c_[cen[a][uu], np.ones(len(uu))], cen[b][vv], rcond=None)
            pr = np.c_[cen[a], np.ones(len(a))] @ A
            dd = np.linalg.norm(pr[:, None] - cen[b][None], axis=2)
            out = {}
            for k_idx in range(len(a)):
                b_best = int(dd[k_idx].argmin())
                if dd[k_idx, b_best] < 0.3 * med[j] and int(dd[:, b_best].argmin()) == k_idx:
                    out[int(a[k_idx])] = int(b[b_best])
            return out

        pr_map = {(int(e[0]), int(e[1])): _match_pair(e) for e in sel}
        nb = collections.defaultdict(set)
        for i, j in pr_map:
            nb[i].add(j)
            nb[j].add(i)

        def _mp(i: int, j: int):
            return pr_map[i, j] if (i, j) in pr_map else {v: k for k, v in pr_map[j, i].items()}

        keep_edges = []
        min_cyc = float(tcfg["cycle_consistency_min"])
        for (i, j) in pr_map:
            good_c, tot_c = 0, 0
            for k in nb[i] & nb[j]:
                A_m, B_m, D_m = _mp(i, k), _mp(k, j), _mp(i, j)
                for t in A_m:
                    if A_m[t] in B_m and t in D_m:
                        tot_c += 1
                        good_c += int(B_m[A_m[t]] == D_m[t])
            if tot_c == 0 or (good_c / tot_c) > min_cyc:
                keep_edges.append((i, j))

        for e in keep_edges:
            for x, y in pr_map[e].items():
                rx, ry = _find(x), _find(y)
                if rx == ry or (mem[rx] & mem[ry]):
                    continue
                par[ry] = rx
                mem[rx] |= mem.pop(ry)

    T = np.unique([_find(t) for t in range(len(F_arr))], return_inverse=True)[1].astype(np.int64)
    return dict(
        T=T,
        F=F_arr,
        key=np.array(key_list),
        idx=np.array(idx_list, dtype=np.int64),
        frames=np.array(frames),
    )


def run_stage2(cfg: Dict[str, Any], run_dir: Path, mode: str = "full") -> Dict[str, Any]:
    """Execute Stage 2: track physical modules directly on final geo_IR polygons."""
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed, cfg["project"]["deterministic"])
    manifest = read_json(run_dir / "stage0_prep" / "manifest.json")
    lut = np.load(run_dir / "stage0_prep" / "palette.npz")["lut"]
    geo_ir = read_json(run_dir / "stage1_geo" / f"geo_{mode}_IR.json")

    out_dir = run_dir / "stage2_track"
    out_dir.mkdir(parents=True, exist_ok=True)
    test_root = resolve_path(cfg["paths"]["test_root"])

    if mode == "dev":
        # Validation frames are all grayscale
        colored_keys = []
        gray_keys = sorted(geo_ir.keys())
        img_root = resolve_path(cfg["paths"]["train_root"]).parent
    else:
        colored_keys = manifest["test"]["IR_colored"]
        gray_keys = manifest["test"]["IR_gray"]
        img_root = test_root

    col_data = build_colored_tracks(geo_ir, colored_keys, img_root, lut, cfg["stage2_track"]["colored"])
    gray_data = build_gray_tracks(geo_ir, gray_keys, img_root, lut, cfg["stage2_track"]["gray"], seed=seed)

    col_path = out_dir / f"tracks_{mode}_colored.npz"
    gray_path = out_dir / f"tracks_{mode}_gray.npz"
    np.savez(col_path, **col_data)
    np.savez(gray_path, **gray_data)

    n_col_mods = int(col_data["T"].max() + 1) if len(col_data["T"]) else 0
    n_gray_tr = int(gray_data["T"].max() + 1) if len(gray_data["T"]) else 0
    summary = {
        "stage": "stage2_track",
        "mode": mode,
        "colored_panels": int(len(col_data["T"])),
        "colored_physical_modules": n_col_mods,
        "gray_panels": int(len(gray_data["T"])),
        "gray_tracks": n_gray_tr,
        "colored_path": str(col_path),
        "gray_path": str(gray_path),
        "colored_sha256": sha256_file(col_path),
        "gray_sha256": sha256_file(gray_path),
    }
    write_json(out_dir / f"stage2_{mode}_summary.json", summary)
    print(f"[Stage 2 {mode}] colored={len(col_data['T'])} panels ({n_col_mods} modules) | gray={len(gray_data['T'])} panels ({n_gray_tr} tracks)", flush=True)
    return summary


def build_ir_oof_tracks(
    cfg: Dict[str, Any],
    manifest: Dict[str, Any],
    items: Sequence[Tuple[str, int, str]],
    out_path: Path,
) -> np.ndarray:
    """Build group-internal physical module tracks for training IR frames (eliminates external track cache dependency)."""
    if out_path.is_file():
        arr = np.load(out_path)
        if len(arr) == len(items):
            return arr
    train_root = resolve_path(cfg["paths"]["train_root"])
    tcfg = cfg["stage2_track"]["gray"]
    seed = int(cfg["project"]["seed"])
    by_grp: Dict[str, Dict[str, List[Dict[str, Any]]]] = collections.defaultdict(dict)
    for rec in manifest["train"]["IR"]:
        rel_k = str(Path(rec["rel_image_path"]).relative_to(cfg["paths"]["train_root"]))
        by_grp[rec["group"]][rel_k] = rec["objects"]

    tr_map: Dict[Tuple[str, int], int] = {}
    offset = 0
    for grp in sorted(by_grp.keys()):
        geo_g = by_grp[grp]
        res = build_gray_tracks(geo_g, train_root, tcfg, seed=seed)
        if len(res["T"]):
            for k, i, t in zip(res["key"], res["idx"], res["T"]):
                img_id = Path(str(k)).name
                obj_idx = int(geo_g[str(k)][int(i)]["object_index"])
                tr_map[(img_id, obj_idx)] = int(t) + offset
            offset += int(res["T"].max()) + 1

    tracks = np.full(len(items), -1, dtype=np.int64)
    next_id = offset
    for pos, (img_id, obj_idx, _) in enumerate(items):
        tid = tr_map.get((Path(img_id).name, int(obj_idx)), -1)
        if tid < 0:
            tid = next_id
            next_id += 1
        tracks[pos] = tid
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, tracks)
    return tracks
