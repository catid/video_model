#!/usr/bin/env python3
"""Reusable Train/Val/Test Zero-Data-Leakage Forensic Audit & Gate.

Supports both file-based (`JPEGImages/`) and zero-extraction `ustar_tar` (`labeled_video_release`)
VOS manifests (`edge_vos_v1` schema). Runs strictly CPU-only and read-only against input data.

Checks enforced:
  1. Metadata / canonical-ID / normalized source-video disjointness (fixes alias & `__` suffix bugs).
  2. Physical frame reference disjointness (resolved paths + `(tar_path, byte_offset, byte_size)`).
  3. Exact frame byte SHA-256 disjointness (catches renamed/overlapping sub-clips like MOSE 8-hex IDs).
  4. Uncapped perceptual duplicate & sub-clip detection (16x16 normalized cosine + 240-bit dHash +
     63-bit pHash, original + horizontal flip + center-square crop) with full-resolution
     pillarbox-stripped SSIM / RGB-L1 / p95-block-L1 / gradient-NCC verification.
  5. Optional known-cluster / quarantine blocklist verification (e.g. `train_quarantine_ids.json`).

Designed to be called from `build_trainv2_manifests.py`, `check_autolabel_updates.py`,
`selection_proxy.py`, CI/pytest (`tests/test_zero_data_leakage.py`), or standalone CLI.
"""
from __future__ import annotations

import argparse
import bisect
import collections
import hashlib
import io
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

DS_ALIASES: Dict[str, str] = {
    "davis17": "davis",
    "davis2017": "davis",
    "davis_2017": "davis",
    "davis": "davis",
    "mose": "mose",
    "mosev2": "mose",
    "mose_v2": "mose",
    "ytvos19": "ytvos",
    "ytvos": "ytvos",
    "youtube_vos": "ytvos",
    "youtube_vos_2019": "ytvos",
    "bdd100kmot": "bdd100k",
    "bdd100k_mot": "bdd100k",
    "bdd100k": "bdd100k",
    "lvos": "lvos",
    "lvos_v2": "lvos",
    "lvvis": "lvvis",
    "lv_vis": "lvvis",
    "sav": "sav",
    "sa_v": "sav",
    "sav4k": "sav",
    "trackingnet": "trackingnet",
    "trackingnet_b2": "trackingnet",
}

# Generic dataset/shard tokens that must NEVER be treated as unique cross-dataset stems
GENERIC_TOKENS: Set[str] = {
    "davis", "davis17", "davis2017", "mose", "mosev2", "ytvos", "ytvos19",
    "bdd100k", "bdd100k_mot", "bdd100kmot", "sav", "sav4k", "lvos", "lvos_v2",
    "lvvis", "vidor", "burst", "trackingnet", "trackingnet_b2", "openvid_hd",
    "objectron", "uco3d", "xsvid_v2", "uavdt", "personpath22", "dancetrack",
    "smartspaces", "droid", "physicalai_manip", "bop_industrial", "sportsmot",
    "argoverse_hd", "ua_detrac", "animaltrack", "exp4k", "reid", "hfps", "free",
    "train", "val", "test", "train_0", "train_1", "train_2", "train_3", "train_4",
    "kitchen", "world_camera", "head_camera", "argoverse", "lasot", "yfcc100m",
    "handal_dyn", "handal_stat", "hope_dyn", "animtrk", "pvsg",
}

WIN_SUFFIX_RE = re.compile(r"__(?:f|s)\d+_n\d+$", re.I)
EXT_RE = re.compile(r"\.(mp4|avi|mov|mkv|webm|jpg|jpeg|png)$", re.I)
SAV_SHARD_RE = re.compile(r"^sav_\d{3}$", re.I)
PVSG_VIDOR_RE = re.compile(r"^vidor/(\d{4})_(\d{6,})$", re.I)


def norm_ds(name: Any) -> str:
    s = str(name or "").strip().lower().replace("-", "_")
    return DS_ALIASES.get(s, s)


def assert_home_path(path: Path, label: str = "path") -> Path:
    resolved = str(Path(path).resolve())
    if not resolved.startswith("/home/"):
        raise ValueError(f"{label} must live under /home (got {resolved!r})")
    return Path(resolved)


def atomic_write_json(path: Path, payload: Any) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    raw = json.dumps(payload, indent=2, sort_keys=False).encode("utf-8")
    with open(tmp, "wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return hashlib.sha256(raw).hexdigest()


def load_manifest(path_or_obj: str | Path | Mapping[str, Any]) -> Dict[str, Any]:
    if isinstance(path_or_obj, Mapping):
        return dict(path_or_obj)
    with open(path_or_obj, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, Mapping) or not isinstance(obj.get("videos"), list):
        raise ValueError(f"Invalid manifest (missing 'videos' list): {path_or_obj}")
    return dict(obj)


def entry_uid(v: Mapping[str, Any]) -> str:
    uid = v.get("uid")
    if uid:
        return str(uid)
    return f"{v.get('dataset', '')}/{v.get('video_id', '')}"


def entry_root(v: Mapping[str, Any], man: Mapping[str, Any]) -> str:
    if v.get("data_root"):
        return str(v["data_root"])
    ds = str(v.get("dataset", ""))
    roots = man.get("dataset_roots") or {}
    if ds in roots:
        return str(roots[ds])
    return str(man.get("data_root", ""))


def canonical_video_keys(v: Mapping[str, Any]) -> Tuple[Set[Tuple[str, str]], Set[str]]:
    """Return `(typed_keys, global_stems)` without the `split('__', 1)[0]` or dataset-token bugs."""
    typed: Set[Tuple[str, str]] = set()
    stems: Set[str] = set()

    sd_raw = v.get("source_dataset") or v.get("dataset") or ""
    sv_raw = v.get("source_video") or v.get("video_id") or ""
    nds = norm_ds(sd_raw)

    def _add(ds_norm: str, raw_val: str) -> None:
        s = str(raw_val or "").strip()
        if not s:
            return
        s = EXT_RE.sub("", s)
        s = WIN_SUFFIX_RE.sub("", s)
        sl = s.lower()
        # Cross-dataset PVSG -> VidOR mapping: vidor/1010_4177405471 -> ("vidor", "1010/4177405471") & ("vidor", "4177405471")
        m_pv = PVSG_VIDOR_RE.match(sl)
        if m_pv:
            typed.add(("vidor", f"{m_pv.group(1)}/{m_pv.group(2)}"))
            typed.add(("vidor", m_pv.group(2)))
            stems.add(f"vidor_{m_pv.group(2)}")
        cands = {sl, sl.replace("/", "_")}
        parts = [p for p in sl.split("/") if p]
        if parts:
            cands.add(parts[-1])
        for c in cands:
            if not c:
                continue
            typed.add((ds_norm, c))
            if (
                len(c) >= 6
                and not c.isdigit()
                and c not in GENERIC_TOKENS
                and not SAV_SHARD_RE.match(c)
                and "/" not in c
            ):
                # Avoid colliding on generic prefixes or `al_clips4x_*` synthetic names
                if not c.startswith(("al_clips", "alu_unified_", "exp4k__", "reid__", "hfps__")):
                    stems.add(c)

    _add(nds, str(sv_raw))
    if not v.get("source_dataset"):
        _add(norm_ds(v.get("dataset", "")), str(v.get("video_id", "")))
    return typed, stems


def resolve_frame_refs(v: Mapping[str, Any], man: Mapping[str, Any]) -> List[Tuple[Any, ...]]:
    """Return physical frame references: `('file', abs_path)` or `('tar', tar_path, offset, size)`."""
    root = entry_root(v, man)
    if v.get("storage") == "ustar_tar":
        jp = os.path.join(root, str(v["jsonl_rel"]))
        with open(jp, "rb") as f:
            f.seek(int(v["jsonl_offset"]))
            rec = json.loads(f.read(int(v["jsonl_size"])))
        bidx = rec.get("ctx_byte_index") if rec.get("tile_streams") else rec.get("frame_byte_index")
        if isinstance(bidx, str):
            bidx = json.loads(bidx)
        tp = os.path.join(root, str(v["frames_dir_rel"]), str(v["tar_shard"]))
        n = int(v["num_frames"])
        return [("tar", tp, int(b[0]), int(b[1])) for b in bidx[:n]]
    out: List[Tuple[Any, ...]] = []
    for fr in v.get("frames") or ():
        out.append(("file", os.path.realpath(os.path.join(root, str(fr["image_rel"])))))
    return out


def read_frame_bytes(ref: Tuple[Any, ...]) -> bytes:
    if ref[0] == "file":
        with open(ref[1], "rb") as f:
            return f.read()
    fd = os.open(ref[1], os.O_RDONLY)
    try:
        return os.pread(fd, int(ref[3]), int(ref[2]))
    finally:
        os.close(fd)


def _sample_indices(n: int, max_frames: int) -> List[int]:
    if n <= 0:
        return []
    if max_frames <= 0 or n <= max_frames:
        return list(range(n))
    return sorted({int(round(i * (n - 1) / (max_frames - 1))) for i in range(max_frames)})


def _thumbs_from_bytes(data: bytes) -> Tuple[np.ndarray, np.ndarray]:
    im = Image.open(io.BytesIO(data))
    im.draft("L", (96, 96))
    im = im.convert("L")
    w, h = im.size
    full = np.asarray(im.resize((16, 16), Image.BILINEAR, reducing_gap=None), dtype=np.uint8)
    s = min(w, h)
    l, t = (w - s) // 2, (h - s) // 2
    ctr = np.asarray(im.crop((l, t, l + s, t + s)).resize((16, 16), Image.BILINEAR), dtype=np.uint8)
    return full, ctr


def _norm_vecs(th: np.ndarray) -> np.ndarray:
    x = th.reshape(len(th), -1).astype(np.float32)
    x = x - x.mean(axis=1, keepdims=True)
    nrm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(nrm, 1e-6)


def _dhash_bits(th: np.ndarray) -> np.ndarray:
    a = th.astype(np.int16)
    return (a[:, :, 1:] > a[:, :, :-1]).reshape(len(th), -1)


_DCT16: Optional[np.ndarray] = None


def _phash_bits(th: np.ndarray) -> np.ndarray:
    global _DCT16
    if _DCT16 is None:
        k = np.arange(16)
        _DCT16 = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / 32.0).astype(np.float32)
    a = th.astype(np.float32)
    d = np.einsum("ij,njk,lk->nil", _DCT16, a, _DCT16)[:, :8, :8].reshape(len(th), -1)[:, 1:]
    return d > np.median(d, axis=1, keepdims=True)


def _crop_black_borders(rgb: np.ndarray) -> Tuple[np.ndarray, float]:
    h, w, _ = rgb.shape
    gray = rgb.mean(axis=2)
    row_ok = (gray.mean(axis=1) > 14.0) | (gray.std(axis=1) > 8.0)
    col_ok = (gray.mean(axis=0) > 14.0) | (gray.std(axis=0) > 8.0)
    if not row_ok.any() or not col_ok.any():
        return rgb, 1.0
    r0, r1 = int(np.argmax(row_ok)), int(h - np.argmax(row_ok[::-1]))
    c0, c1 = int(np.argmax(col_ok)), int(w - np.argmax(col_ok[::-1]))
    if (r1 - r0) < 16 or (c1 - c0) < 16:
        return rgb, 1.0
    return rgb[r0:r1, c0:c1], 1.0 - float((r1 - r0) * (c1 - c0)) / float(max(1, h * w))


def _ssim_256(a: np.ndarray, b: np.ndarray) -> float:
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    pa = a.reshape(32, 8, 32, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    pb = b.reshape(32, 8, 32, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    ma, mb = pa.mean(axis=1), pb.mean(axis=1)
    va = ((pa - ma[:, None]) ** 2).mean(axis=1)
    vb = ((pb - mb[:, None]) ** 2).mean(axis=1)
    cov = ((pa - ma[:, None]) * (pb - mb[:, None])).mean(axis=1)
    return float((((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))).mean())


def verify_frame_pair_fullres(
    bytes_a: bytes,
    bytes_b: bytes,
    *,
    hflip: bool = False,
    center_crop: bool = False,
) -> Dict[str, float]:
    """Pillarbox-aware full-res SSIM + RGB L1 + p95-block-L1 + gradient NCC."""
    im_a = Image.open(io.BytesIO(bytes_a)).convert("RGB")
    im_b = Image.open(io.BytesIO(bytes_b)).convert("RGB")
    if hflip:
        im_a = im_a.transpose(Image.FLIP_LEFT_RIGHT)
    if center_crop:
        def _ctr(im: Image.Image) -> Image.Image:
            w, h = im.size
            s = min(w, h)
            return im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
        im_a, im_b = _ctr(im_a), _ctr(im_b)

    ca, bfa = _crop_black_borders(np.asarray(im_a, dtype=np.uint8))
    cb, bfb = _crop_black_borders(np.asarray(im_b, dtype=np.uint8))
    a256 = np.asarray(Image.fromarray(ca).resize((256, 256), Image.BILINEAR), dtype=np.float32)
    b256 = np.asarray(Image.fromarray(cb).resize((256, 256), Image.BILINEAR), dtype=np.float32)
    diff = np.abs(a256 - b256)
    c_l1 = float(diff.mean())
    blk_l1 = diff.reshape(16, 16, 16, 16, 3).mean(axis=(1, 3, 4)).reshape(-1)
    p95_blk = float(np.percentile(blk_l1, 95))
    ga = 0.299 * a256[:, :, 0] + 0.587 * a256[:, :, 1] + 0.114 * a256[:, :, 2]
    gb = 0.299 * b256[:, :, 0] + 0.587 * b256[:, :, 1] + 0.114 * b256[:, :, 2]
    c_ssim = _ssim_256(ga, gb)
    gax, gay = np.diff(ga, axis=1)[:-1, :], np.diff(ga, axis=0)[:, :-1]
    gbx, gby = np.diff(gb, axis=1)[:-1, :], np.diff(gb, axis=0)[:, :-1]
    va = np.concatenate([gax.ravel(), gay.ravel()])
    vb = np.concatenate([gbx.ravel(), gby.ravel()])
    va = va - va.mean()
    vb = vb - vb.mean()
    grad_ncc = float(np.dot(va, vb) / max(1e-6, float(np.linalg.norm(va) * np.linalg.norm(vb))))
    return {
        "content_ssim": round(c_ssim, 4),
        "content_l1": round(c_l1, 2),
        "p95_block_l1": round(p95_blk, 2),
        "grad_ncc": round(grad_ncc, 4),
        "border_frac_a": round(bfa, 3),
        "border_frac_b": round(bfb, 3),
    }


def _extract_group_sigs(
    manifests: Sequence[Tuple[str, Dict[str, Any]]],
    *,
    max_frames_per_clip: int = 0,
) -> Dict[str, Any]:
    uids: List[str] = []
    offs: List[int] = [0]
    fidxs_all: List[np.ndarray] = []
    shas_all: List[np.ndarray] = []
    fulls_all: List[np.ndarray] = []
    ctrs_all: List[np.ndarray] = []
    ref_map: Dict[str, List[Tuple[Any, ...]]] = {}
    seen: Set[str] = set()
    errors: List[Tuple[str, str]] = []

    for _, man in manifests:
        for v in man["videos"]:
            u = entry_uid(v)
            if u in seen:
                continue
            seen.add(u)
            try:
                refs = resolve_frame_refs(v, man)
                pick = _sample_indices(len(refs), max_frames_per_clip)
                sha = np.zeros((len(pick), 16), np.uint8)
                full = np.zeros((len(pick), 16, 16), np.uint8)
                ctr = np.zeros((len(pick), 16, 16), np.uint8)
                for k, fi in enumerate(pick):
                    b = read_frame_bytes(refs[fi])
                    sha[k] = np.frombuffer(hashlib.sha256(b).digest()[:16], np.uint8)
                    full[k], ctr[k] = _thumbs_from_bytes(b)
                uids.append(u)
                offs.append(offs[-1] + len(pick))
                fidxs_all.append(np.array(pick, dtype=np.int64))
                shas_all.append(sha)
                fulls_all.append(full)
                ctrs_all.append(ctr)
                ref_map[u] = refs
            except Exception as e:  # noqa: BLE001
                errors.append((u, f"{type(e).__name__}: {e}"))

    if not shas_all:
        return {
            "uids": [],
            "offs": np.array([0], np.int64),
            "clip": np.zeros((0,), np.int64),
            "fidx": np.zeros((0,), np.int64),
            "sha": np.zeros((0, 16), np.uint8),
            "full": np.zeros((0, 16, 16), np.uint8),
            "ctr": np.zeros((0, 16, 16), np.uint8),
            "ref_map": ref_map,
            "errors": errors,
        }
    offs_arr = np.array(offs, np.int64)
    return {
        "uids": uids,
        "offs": offs_arr,
        "clip": np.repeat(np.arange(len(uids), dtype=np.int64), np.diff(offs_arr)),
        "fidx": np.concatenate(fidxs_all),
        "sha": np.concatenate(shas_all),
        "full": np.concatenate(fulls_all),
        "ctr": np.concatenate(ctrs_all),
        "ref_map": ref_map,
        "errors": errors,
    }


def _uncapped_cosine_hits(
    q_th: np.ndarray,
    db_th: np.ndarray,
    q_std: np.ndarray,
    db_std: np.ndarray,
    q_clip: np.ndarray,
    db_clip: np.ndarray,
    q_fidx: np.ndarray,
    db_fidx: np.ndarray,
    q_uids: Sequence[str],
    db_uids: Sequence[str],
    *,
    cos_thr: float = 0.97,
    dh_thr: int = 36,
    ph_thr: int = 14,
    min_std: float = 10.0,
) -> Dict[Tuple[str, str], Dict[int, Tuple[float, int, int, int]]]:
    if len(q_th) == 0 or len(db_th) == 0:
        return {}
    qv = _norm_vecs(q_th)
    dbv = _norm_vecs(db_th)
    qdh, dbdh = _dhash_bits(q_th), _dhash_bits(db_th)
    qph, dbph = _phash_bits(q_th), _phash_bits(db_th)

    hits: Dict[Tuple[str, str], Dict[int, Tuple[float, int, int, int]]] = collections.defaultdict(dict)
    use_torch = torch is not None
    if use_torch:
        qt = torch.from_numpy(qv)
        dbt = torch.from_numpy(dbv)
    qb, dbb = 2048, 32768
    for s in range(0, len(dbv), dbb):
        for a in range(0, len(qv), qb):
            if use_torch:
                S = qt[a : a + qb] @ dbt[s : s + dbb].T
                idx = (S >= cos_thr).nonzero(as_tuple=False)
                if idx.numel() == 0:
                    continue
                rl = idx[:, 0].numpy()
                cl = idx[:, 1].numpy()
                vals = S[idx[:, 0], idx[:, 1]].numpy()
            else:
                S = qv[a : a + qb] @ dbv[s : s + dbb].T
                rl, cl = np.nonzero(S >= cos_thr)
                if len(rl) == 0:
                    continue
                vals = S[rl, cl]
            r, c = rl + a, cl + s
            ok = (q_std[r] >= min_std) & (db_std[c] >= min_std)
            if not ok.any():
                continue
            r, c, vals = r[ok], c[ok], vals[ok]
            dh = (qdh[r] != dbdh[c]).sum(axis=1)
            ok2 = dh <= dh_thr
            if not ok2.any():
                continue
            r, c, vals, dh = r[ok2], c[ok2], vals[ok2], dh[ok2]
            ph = (qph[r] != dbph[c]).sum(axis=1)
            ok3 = ph <= ph_thr
            if not ok3.any():
                continue
            r, c, vals, dh, ph = r[ok3], c[ok3], vals[ok3], dh[ok3], ph[ok3]
            for i in range(len(r)):
                eu = q_uids[int(q_clip[r[i]])]
                tu = db_uids[int(db_clip[c[i]])]
                ef, tf = int(q_fidx[r[i]]), int(db_fidx[c[i]])
                dmap = hits[(eu, tu)]
                prev = dmap.get(ef)
                v = float(vals[i])
                if prev is None or v > prev[0]:
                    dmap[ef] = (v, tf, int(dh[i]), int(ph[i]))
    return hits


def audit_manifests(
    train_manifests: Mapping[str, str | Path | Mapping[str, Any]],
    eval_manifests: Mapping[str, str | Path | Mapping[str, Any]],
    *,
    check_media: bool = True,
    check_perceptual: bool = True,
    max_frames_per_clip: int = 0,
    quarantine_uids: Optional[Set[str]] = None,
    min_std: float = 10.0,
    ssim_confirm: float = 0.90,
    l1_confirm: float = 10.0,
    p95_confirm: float = 24.0,
    grad_confirm: float = 0.75,
) -> Dict[str, Any]:
    """Run full metadata + physical-ref + exact-SHA256 + uncapped perceptual leakage audit."""
    t0 = time.perf_counter()
    tr_loaded = [(k, load_manifest(v)) for k, v in train_manifests.items()]
    ev_loaded = [(k, load_manifest(v)) for k, v in eval_manifests.items()]

    # 1. Intra-manifest duplicate UIDs & metadata indices
    dup_uids: Dict[str, List[str]] = {}
    tr_uids: Set[str] = set()
    ev_uids: Set[str] = set()
    tr_tk: Dict[Tuple[str, str], Set[str]] = collections.defaultdict(set)
    ev_tk: Dict[Tuple[str, str], Set[str]] = collections.defaultdict(set)
    tr_st: Dict[str, Set[str]] = collections.defaultdict(set)
    ev_st: Dict[str, Set[str]] = collections.defaultdict(set)

    for grp, loaded, u_set, tk_map, st_map in (
        ("train", tr_loaded, tr_uids, tr_tk, tr_st),
        ("eval", ev_loaded, ev_uids, ev_tk, ev_st),
    ):
        for name, man in loaded:
            seen_local: Set[str] = set()
            dups: List[str] = []
            for v in man["videos"]:
                u = entry_uid(v)
                if u in seen_local:
                    dups.append(u)
                seen_local.add(u)
                u_set.add(u)
                tks, sts = canonical_video_keys(v)
                for k in tks:
                    tk_map[k].add(u)
                for s in sts:
                    st_map[s].add(u)
            if dups:
                dup_uids[f"{grp}:{name}"] = sorted(set(dups))

    uid_overlaps = sorted(tr_uids & ev_uids)
    tk_overlaps = sorted(
        (
            {"eval_uid": eu, "train_uid": tu, "key": f"{k[0]}:{k[1]}"}
            for k in (set(tr_tk) & set(ev_tk))
            for eu in ev_tk[k]
            for tu in tr_tk[k]
        ),
        key=lambda d: (d["eval_uid"], d["train_uid"], d["key"]),
    )
    stem_overlaps = sorted(
        (
            {"eval_uid": eu, "train_uid": tu, "stem": s}
            for s in (set(tr_st) & set(ev_st))
            for eu in ev_st[s]
            for tu in tr_st[s]
        ),
        key=lambda d: (d["eval_uid"], d["train_uid"], d["stem"]),
    )
    quarantine_hits = sorted(tr_uids & set(quarantine_uids)) if quarantine_uids else []

    phys_overlaps: List[Dict[str, Any]] = []
    exact_sha_overlaps: List[Dict[str, Any]] = []
    perceptual_confirmed: List[Dict[str, Any]] = []
    perceptual_borderline: List[Dict[str, Any]] = []
    read_errors: List[Tuple[str, str]] = []

    if check_media:
        E = _extract_group_sigs(ev_loaded, max_frames_per_clip=max_frames_per_clip)
        T = _extract_group_sigs(tr_loaded, max_frames_per_clip=max_frames_per_clip)
        read_errors = E["errors"] + T["errors"]

        # 2. Physical frame ref overlap
        tr_refs: Dict[Tuple[Any, ...], Set[str]] = collections.defaultdict(set)
        for u, refs in T["ref_map"].items():
            for r in refs:
                tr_refs[r].add(u)
        phys_pairs: Set[Tuple[str, str]] = set()
        for u, refs in E["ref_map"].items():
            for r in refs:
                for tu in tr_refs.get(r, ()):
                    phys_pairs.add((u, tu))
        phys_overlaps = [{"eval_uid": eu, "train_uid": tu} for eu, tu in sorted(phys_pairs)]

        # 3. Exact SHA256 overlap (informative frames: std >= min_std)
        e_std = E["full"].reshape(len(E["full"]), -1).astype(np.float32).std(axis=1) if len(E["full"]) else np.zeros((0,))
        t_std = T["full"].reshape(len(T["full"]), -1).astype(np.float32).std(axis=1) if len(T["full"]) else np.zeros((0,))
        t_sha: Dict[bytes, List[int]] = collections.defaultdict(list)
        for j, b in enumerate(map(bytes, T["sha"])):
            if t_std[j] >= min_std:
                t_sha[b].append(j)
        ex_pairs: Dict[Tuple[str, str], List[Tuple[int, int]]] = collections.defaultdict(list)
        for i, b in enumerate(map(bytes, E["sha"])):
            if e_std[i] < min_std:
                continue
            for j in t_sha.get(b, ()):
                ex_pairs[(E["uids"][int(E["clip"][i])], T["uids"][int(T["clip"][j])])].append(
                    (int(E["fidx"][i]), int(T["fidx"][j]))
                )
        for (eu, tu), flist in sorted(ex_pairs.items()):
            exact_sha_overlaps.append({
                "eval_uid": eu,
                "train_uid": tu,
                "n_frames": len(flist),
                "examples": flist[:5],
            })

        # 4. Uncapped perceptual matching + full-resolution pixel verification
        if check_perceptual and len(E["full"]) > 0 and len(T["full"]) > 0:
            ex_set = set(ex_pairs.keys())
            best_cand: Dict[Tuple[str, str], Tuple[Tuple[int, float], str, List[Tuple[int, int, float, int, int]]]] = {}
            for vn, eth, tth in (
                ("full", E["full"], T["full"]),
                ("full_hflip", E["full"][:, :, ::-1].copy(), T["full"]),
                ("ctr", E["ctr"], T["ctr"]),
                ("ctr_hflip", E["ctr"][:, :, ::-1].copy(), T["ctr"]),
            ):
                hits = _uncapped_cosine_hits(
                    eth, tth, e_std, t_std,
                    E["clip"], T["clip"], E["fidx"], T["fidx"], E["uids"], T["uids"],
                    min_std=min_std,
                )
                for (eu, tu), dmap in hits.items():
                    if (eu, tu) in ex_set:
                        continue
                    pts = sorted(
                        [(ef, tf, v, d, p) for ef, (v, tf, d, p) in dmap.items()],
                        key=lambda x: (-x[2], x[3]),
                    )
                    score = (len(pts), pts[0][2])
                    if (eu, tu) not in best_cand or score > best_cand[(eu, tu)][0]:
                        best_cand[(eu, tu)] = (score, vn, pts[:4])

            for (eu, tu), (_, vn, pts) in sorted(best_cand.items()):
                hflip = vn.endswith("_hflip")
                ccrop = vn.startswith("ctr")
                e_refs, t_refs = E["ref_map"][eu], T["ref_map"][tu]
                fms = []
                for ef, tf, cos, dh, ph in pts:
                    ba = read_frame_bytes(e_refs[ef])
                    bb = read_frame_bytes(t_refs[tf])
                    m = verify_frame_pair_fullres(ba, bb, hflip=hflip, center_crop=ccrop)
                    m.update({"ef": ef, "tf": tf, "cos16": round(cos, 4), "dh240": dh, "ph63": ph})
                    fms.append(m)
                best_m = max(fms, key=lambda m: (m["content_ssim"], -m["content_l1"]))
                rec = {
                    "eval_uid": eu,
                    "train_uid": tu,
                    "variant": vn,
                    "n_strong_frames": len(pts),
                    "best_content_ssim": best_m["content_ssim"],
                    "best_content_l1": best_m["content_l1"],
                    "best_p95_block_l1": best_m["p95_block_l1"],
                    "best_grad_ncc": best_m["grad_ncc"],
                    "frames": fms,
                }
                if (
                    best_m["content_ssim"] >= ssim_confirm
                    and best_m["content_l1"] <= l1_confirm
                    and best_m["p95_block_l1"] <= p95_confirm
                    and best_m["grad_ncc"] >= grad_confirm
                ):
                    perceptual_confirmed.append(rec)
                elif best_m["content_ssim"] >= 0.78 and best_m["grad_ncc"] >= 0.55:
                    perceptual_borderline.append(rec)

    passed = (
        not dup_uids
        and not uid_overlaps
        and not tk_overlaps
        and not stem_overlaps
        and not quarantine_hits
        and not phys_overlaps
        and not exact_sha_overlaps
        and not perceptual_confirmed
        and not read_errors
    )
    return {
        "passed": passed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_train_unique": len(tr_uids),
        "n_eval_unique": len(ev_uids),
        "counts": {
            "duplicate_uids": sum(len(v) for v in dup_uids.values()),
            "uid_overlaps": len(uid_overlaps),
            "typed_key_overlaps": len(tk_overlaps),
            "stem_overlaps": len(stem_overlaps),
            "quarantine_hits": len(quarantine_hits),
            "phys_frame_overlaps": len(phys_overlaps),
            "exact_sha256_overlaps": len(exact_sha_overlaps),
            "perceptual_confirmed": len(perceptual_confirmed),
            "perceptual_borderline": len(perceptual_borderline),
            "read_errors": len(read_errors),
        },
        "duplicate_uids": dup_uids,
        "uid_overlaps": uid_overlaps,
        "typed_key_overlaps": tk_overlaps,
        "stem_overlaps": stem_overlaps,
        "quarantine_hits": quarantine_hits,
        "phys_frame_overlaps": phys_overlaps,
        "exact_sha256_overlaps": exact_sha_overlaps,
        "perceptual_confirmed": perceptual_confirmed,
        "perceptual_borderline": perceptual_borderline,
        "read_errors": read_errors,
    }


def filter_manifest_by_quarantine(
    input_manifest: Path,
    output_manifest: Path,
    quarantine_uids: Set[str],
    *,
    extra_blocked_source_keys: Optional[Set[Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    """Atomically write a cleaned copy of `input_manifest` excluding quarantined UIDs / source keys."""
    assert_home_path(output_manifest, "output_manifest")
    man = load_manifest(input_manifest)
    kept: List[Dict[str, Any]] = []
    dropped_uids: List[str] = []
    blocked_sk = set(extra_blocked_source_keys or ())
    for v in man["videos"]:
        u = entry_uid(v)
        if u in quarantine_uids:
            dropped_uids.append(u)
            continue
        if blocked_sk:
            tks, _ = canonical_video_keys(v)
            if tks & blocked_sk:
                dropped_uids.append(u)
                continue
        kept.append(v)
    out = dict(man)
    out["videos"] = kept
    out["num_videos"] = len(kept)
    out["total_frames"] = int(sum(int(v.get("num_frames", len(v.get("frames", []) or []))) for v in kept))
    out["total_objects"] = int(sum(int(v.get("num_objects", len(v.get("object_ids", []) or []))) for v in kept))
    sha = atomic_write_json(output_manifest, out)
    return {
        "input": str(input_manifest),
        "output": str(output_manifest),
        "before": len(man["videos"]),
        "after": len(kept),
        "dropped": len(dropped_uids),
        "sha256": sha,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Strict CPU-only Train/Val/Test Zero-Data-Leakage Gate")
    ap.add_argument("--train", action="append", required=True, help="Train manifest path (repeatable)")
    ap.add_argument("--eval", action="append", required=True, help="Eval/val/test manifest path (repeatable)")
    ap.add_argument("--quarantine-json", type=Path, default=None, help="Optional JSON with `quarantine_uids` list")
    ap.add_argument("--no-media", action="store_true", help="Metadata/ID audit only (skip JPEG/TAR reads)")
    ap.add_argument("--no-perceptual", action="store_true", help="Skip perceptual matching (exact SHA256 only)")
    ap.add_argument("--max-frames", type=int, default=0, help="Max evenly spaced frames per clip (0 = all frames)")
    ap.add_argument("--report-out", type=Path, default=None, help="Optional JSON report path under /home")
    args = ap.parse_args(argv)

    q_uids: Optional[Set[str]] = None
    if args.quarantine_json is not None:
        qobj = json.loads(args.quarantine_json.read_text(encoding="utf-8"))
        q_uids = set(qobj.get("quarantine_uids") or qobj.get("all_quarantine_uids") or [])

    tr_map = {Path(p).stem: Path(p) for p in args.train}
    ev_map = {Path(p).stem: Path(p) for p in args.eval}
    rep = audit_manifests(
        tr_map,
        ev_map,
        check_media=not args.no_media,
        check_perceptual=not args.no_perceptual,
        max_frames_per_clip=args.max_frames,
        quarantine_uids=q_uids,
    )
    if args.report_out is not None:
        assert_home_path(args.report_out, "report_out")
        atomic_write_json(args.report_out, rep)
    print(json.dumps({"passed": rep["passed"], "elapsed_s": rep["elapsed_s"], "counts": rep["counts"]}, indent=2))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
