#!/usr/bin/env python3
"""Tests + CPU benchmarks for Task G22-B1 (`v13_rec_csr` video-shared CSR shards; 100% CPU).

pytest: `pytest -p no:cacheprovider gb300_speedup_lab/walnut_h4k4_lab/tests/test_g22_video_shared_csr_memmap.py`
CLI modes (JSON sections are stamped with the module + test SHA-256):
  cpu       run every test_* below (incl. the 924-shard / 512-FD / 16-thread + fork stress)
  bench     sav_manual-like multi-track shards (3-8 tracks / video): RGB bytes v13 vs the upstream track-duplicated v1
            shards of the same data, and sustained multi-worker clips/s (T=8 / T=16, 384^2 / 512^2) for v13 vs v1, warm
            page cache, and cold: one pass over every clip after `posix_fadvise(DONTNEED)` of every shard file
            (residency checked with `mincore`), fresh readers
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_LAB = _HERE.parent
_REPO = _LAB.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src"), str(_REPO / "b300_400m_scratch" / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g22_video_shared_csr_memmap as V  # noqa: E402
from gb300_speedup_lab.walnut_h4k4_lab.g19_phase6_hygiene_and_manifest import ShardFDLRUPool  # noqa: E402

RESULTS: dict[str, Any] = {}
TMP = Path(os.environ.get("G22_TMP", "/home/catid/gb300_runs/alf_128m/cache/tmp_g22b1"))


def _tmpdir(name: str) -> Path:
    d = TMP / f"{name}_{os.getpid()}_{time.monotonic_ns()}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    return d


def _ellipse(H: int, W: int, cy: float, cx: float, ry: float, rx: float) -> np.ndarray:
    yy, xx = np.ogrid[:H, :W]
    return ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0


def make_videos(n_videos: int, T: int, H: int, W: int, *, tracks: tuple[int, int] = (3, 8), seed: int = 0,
                dataset: str = "sav_manual", L: int | None = None, ignore_frac: float = 0.3,
                subset_frac: float = 0.0) -> list[dict[str, Any]]:
    """sav_manual-like videos: F frames, 3-8 tracks sharing the SAME frames (window identical -> siblings), moving
    ellipse masks, some absent / unannotated frames, some tracks with ignore regions overlapping the mask.  With
    `subset_frac` some tracks use a shifted window (different frames -> not siblings)."""
    g = np.random.Generator(np.random.PCG64(seed))
    out = []
    F = int(L) if L is not None else int(T)
    for v in range(n_videos):
        frames = g.integers(0, 256, (F, H, W, 3), dtype=np.uint8)
        ntr = int(g.integers(tracks[0], tracks[1] + 1))
        trs = []
        for k in range(ntr):
            if subset_frac and g.random() < subset_frac and F > T:
                s0 = int(g.integers(1, F - T + 1))
                pos = np.arange(s0, s0 + T if L is None else F)
            else:
                pos = np.arange(F)
            n = len(pos)
            cy, cx = g.uniform(0.2, 0.8) * H, g.uniform(0.2, 0.8) * W
            vy, vx = g.uniform(-1, 1, 2) * 0.01 * np.array([H, W])
            ry, rx = g.uniform(0.05, 0.25) * H, g.uniform(0.05, 0.25) * W
            masks = np.stack([_ellipse(H, W, cy + vy * i, cx + vx * i, ry, rx) for i in range(n)])
            present = np.ones(n, np.uint8)
            absent = g.random(n) < 0.15
            masks[absent] = False
            present[absent] = 0
            valid = (g.random(n) > 0.1).astype(np.uint8)
            ign = None
            if g.random() < ignore_frac:
                ign = np.zeros((n, H, W), bool)
                y0 = int(g.integers(0, H // 2))
                ign[:, y0:y0 + max(1, H // 6), :] = True        # band crossing the object: overlaps FG
            trs.append({"track_id": int(k + 1), "positions": pos, "masks": masks, "valid": valid, "present": present,
                        "ignore": ign})
        out.append({"dataset": dataset, "video": f"vid{seed:03d}_{v:04d}", "recording_key": f"{dataset}:vid{seed:03d}_{v:04d}",
                    "frames": frames, "tracks": trs})
    return out


def _clip_id(vd: dict[str, Any], tr: dict[str, Any]) -> str:
    return f"{vd['dataset']}:train:{vd['video']}:tr{tr['track_id']}:f{int(tr['positions'][0])}"


def write_v13(videos: list[dict[str, Any]], root: Path, *, per_shard: int = 8, T: int, H: int, W: int,
              exclude_write: tuple[str, ...] = (), exclude_manifest: tuple[str, ...] | None = None,
              name: str = "v13") -> tuple[Path, list[dict[str, Any]]]:
    res = []
    for s in range(0, len(videos), per_shard):
        with V.VideoSharedCSRShardWriter(root / name / f"shard_{s // per_shard:05d}", exclude_recording_keys=exclude_write) as w:
            for vd in videos[s:s + per_shard]:
                vi = w.add_video(vd["dataset"], vd["video"], vd["frames"], recording_key=vd["recording_key"])
                for tr in vd["tracks"]:
                    w.add_track(vi, tr["track_id"], tr["positions"], tr["masks"], tr["valid"], tr["present"],
                                ignore=tr["ignore"], clip_id=_clip_id(vd, tr))
            res.append(w.close())
    mp_ = root / f"{name}_manifest.json"
    V.write_v13_manifest(mp_, res, t_len=T, height=H, width=W, cache_root=root, exclude_recording_keys=exclude_manifest)
    return mp_, res


def write_v1(videos: list[dict[str, Any]], root: Path, *, per_shard: int = 8, T: int, H: int, W: int,
             exclude_manifest: tuple[str, ...] | None = None, name: str = "v1") -> Path:
    """The SAME data as upstream track-duplicated v1 shards (`build_vos_cache.write_vos_shard`, read-only import)."""
    import build_vos_cache as BVC  # noqa: PLC0415

    shards = []
    for s in range(0, len(videos), per_shard):
        items = []
        for vd in videos[s:s + per_shard]:
            for tr in vd["tracks"]:
                pos = np.asarray(tr["positions"])[:T]
                it = {"rgb": vd["frames"][pos], "masks_packed": BVC.pack_bitmasks(tr["masks"][:T]),
                      "valid": tr["valid"][:T], "present": tr["present"][:T],
                      "meta": {"clip_id": _clip_id(vd, tr), "dataset": vd["dataset"], "video": vd["video"],
                               "track_id": tr["track_id"], "frame_indices": [int(x) for x in pos],
                               "recording_key": vd["recording_key"], "weight": 1.0}}
                if tr["ignore"] is not None:
                    it["ignore_packed"] = BVC.pack_bitmasks(tr["ignore"][:T])
                items.append(it)
        sd = root / name / f"shard_{s // per_shard:05d}"
        BVC.write_vos_shard(sd, items, t_len=T, height=H, width=W)
        shards.append({"path": str(sd.relative_to(root)), "num_clips": len(items)})
    man: dict[str, Any] = {"version": "v1_baseline", "split": "train", "T": T, "H": H, "W": W, "cache_root": str(root),
                           "shards": shards}
    if exclude_manifest is not None:
        man["exclude_recording_keys"] = sorted(exclude_manifest)
    mp_ = root / f"{name}_manifest.json"
    mp_.write_text(json.dumps(man))
    return mp_


def _bufs(T: int, H: int, W: int, K: int = 1) -> dict[str, np.ndarray]:
    pw = W // 8
    return {"rgb": np.empty((T, H, W, 3), np.uint8), "mask": np.empty((T, H, pw), np.uint8),
            "masks_k": np.empty((K, T, H, pw), np.uint8), "valid": np.empty((T,), np.uint8),
            "present": np.empty((T,), np.uint8), "present_k": np.empty((K, T), np.uint8),
            "objv": np.empty((K,), np.uint8), "ignore": np.empty((T, H, pw), np.uint8),
            "dist": np.empty((T, H, pw), np.uint8)}


def _poison(b: dict[str, np.ndarray]) -> None:
    for a in b.values():
        a.fill(0xA5)


def _same(a: dict[str, np.ndarray], b: dict[str, np.ndarray], keys: tuple[str, ...]) -> bool:
    return all(np.array_equal(a[k], b[k]) for k in keys)


# ---------------------------------------------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------------------------------------------


def test_forbidden_tokens_match_upstream_and_quarantine_write_and_open() -> None:
    import build_vos_cache as BVC  # noqa: PLC0415

    assert V.FORBIDDEN_TOKENS == frozenset(BVC.FORBIDDEN_TOKENS)
    root = _tmpdir("g22_quar")
    try:
        vids = make_videos(3, 4, 16, 16, tracks=(2, 3), seed=1)
        # write-time hard blocks: dataset / video / clip / recording key / shard path, FORBIDDEN + Tier-1 purity
        bad_cases = 0
        for ds, vid, rk, cid, sd in (("PVSG", "v", None, None, "s"), ("lvos", "VISOR_x", None, None, "s"),
                                     ("YouTube-VOS", "v", None, None, "s"), ("sav_auto", "v", None, None, "s"),
                                     ("sav", "v", "train_v2:abc", None, "s"), ("sav", "v", None, "ego4d:clip", "s"),
                                     ("sav", "v", None, None, "epic_shard"), ("sav", "v", None, "x:youtube_vis:y", "s")):
            try:
                with V.VideoSharedCSRShardWriter(root / sd) as w:
                    vi = w.add_video(ds, vid, vids[0]["frames"], recording_key=rk)
                    tr = vids[0]["tracks"][0]
                    w.add_track(vi, 1, tr["positions"], tr["masks"], tr["valid"], tr["present"], clip_id=cid)
                    w.close()
                raise AssertionError(f"forbidden case not blocked: {(ds, vid, rk, cid, sd)}")
            except ValueError:
                bad_cases += 1
        assert not any(p.name.endswith(".tmp") for p in root.iterdir()), list(root.iterdir())
        # write-time exclude_recording_keys quarantine (skipped + counted) and open-time manifest quarantine
        ex_w = (vids[1]["recording_key"],)
        mp_, res = write_v13(vids, root, T=4, H=16, W=16, exclude_write=ex_w, exclude_manifest=(vids[2]["recording_key"],))
        assert res[0]["num_excluded_at_write"] == len(vids[1]["tracks"])
        ds = V.VideoSharedCSRDataset(mp_)
        assert set(ds.recording_keys) == {vids[0]["recording_key"]} and ds.num_clips_excluded == len(vids[2]["tracks"])
        ds.close()
        # open-time hard block: a shard whose clip metadata carries a forbidden token (manifest without digests)
        sdir = root / "v13" / "shard_00000"
        meta = json.loads((sdir / "meta.json").read_text())
        meta["clips"][0]["dataset"] = "VOST"
        (sdir / "meta.json").write_text(json.dumps(meta))
        man = json.loads(mp_.read_text())
        for s in man["shards"]:
            s.pop("meta_sha256")
        mp_.write_text(json.dumps(man))
        try:
            V.VideoSharedCSRDataset(mp_)
            raise AssertionError("open-time forbidden clip not blocked")
        except ValueError:
            pass
        # no false positives on real-world ids / names (bug-hunter #2799 P2-1); true positives still blocked
        g = np.random.default_rng(0)
        alpha = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"))
        yt = ["".join(g.choice(alpha, 11)) for _ in range(50000)]
        old_rule = sum(1 for y in yt if any(t in y.lower() for t in V.FORBIDDEN_TOKENS | V.TIER1_PURITY_TOKENS))
        new_hits = [y for y in yt if V.forbidden_reason(ids=(y,), keys=(f"sav_manual:{y}",))]
        assert len(new_hits) <= 5, new_hits                 # only genuine token-boundary + version-suffix windows
        for ok_id in ("caravan_01", "LaSOT/lava-3", "savanna_lion", "GnWAVAt6iWp", "SvogIfFUVO2", "epicurean",
                      "train_v20", "sam2x", "lavender", "javanese_cat", "Savoy-2", "pavement"):
            assert V.forbidden_reason(dataset="sav_manual", ids=(ok_id,), keys=(f"lasot:{ok_id}", ok_id)) is None, ok_id
        for bad in ({"ids": ("data/EPIC-KITCHENS/P01_01",)}, {"ids": ("YouTube-VOS/abc",)}, {"ids": ("x/train_v2/y",)},
                    {"keys": ("pvsg:0001",)}, {"keys": ("sav:vid:tr1:visor",)}, {"dataset": "ego4d_nlq"},
                    {"dataset": "sav_auto"}, {"ids": ("tao-amodal_v1",)}, {"keys": ("ytvos:abc",)},
                    # neon #2810 P2 (version-suffixed names) + P3-1 (separator variants)
                    {"ids": ("ytvos2019_abc",)}, {"ids": ("/raw/ytvos2019/JPEGImages/x",)}, {"ids": ("ego4dv2_clip",)},
                    {"ids": ("epickitchens100/P01",)}, {"ids": ("vipseg2022/x",)}, {"ids": ("sav_auto2/x",)},
                    {"ids": ("visor2/x",)}, {"ids": ("ava2.2/x",)}, {"keys": ("lasot:ytvos2019_abc",)},
                    {"ids": ("GOT-10k/train/x",)}, {"ids": ("sa-co/x",)}, {"ids": ("imagenetvid/x",)},
                    {"ids": ("youtubevis2021/x",)}, {"ids": ("vast_track/x",)}, {"ids": ("groove_uvo1",)}):
            assert V.forbidden_reason(**bad) is not None, bad
        with V.VideoSharedCSRShardWriter(root / "fp_ok") as w:      # the write path accepts them end to end
            vi = w.add_video("lasot", "LaSOT/lava-3", vids[0]["frames"], recording_key="lasot:lava-3")
            tr = vids[0]["tracks"][0]
            assert w.add_track(vi, 1, tr["positions"], tr["masks"], tr["valid"], tr["present"], clip_id="lasot:train:caravan_01:tr1") == 0
            w.close()
        RESULTS["quarantine"] = {"random_youtube_ids": len(yt), "old_substring_rule_hits": old_rule,
                                 "new_rule_hits": len(new_hits), "new_rule_hit_examples": new_hits, "write_time_hard_blocks": bad_cases, "write_time_excluded": res[0]["num_excluded_at_write"],
                                 "open_time_excluded": len(vids[2]["tracks"]), "open_time_hard_block": True}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_roundtrip_exact_and_no_fg_void_bleed() -> None:
    root = _tmpdir("g22_rt")
    try:
        T, H, W = 6, 24, 40
        vids = make_videos(5, T, H, W, tracks=(3, 5), seed=2, ignore_frac=0.7, L=11, subset_frac=0.5)
        mp_, _ = write_v13(vids, root, per_shard=2, T=T, H=H, W=W)
        ds = V.VideoSharedCSRDataset(mp_)
        b = _bufs(T, H, W)
        i, overlap = 0, 0
        for vd in vids:
            for tr in vd["tracks"]:
                L = len(tr["positions"])
                assert ds.track_len[i] == L
                for pos in (np.arange(T), np.sort(np.random.default_rng(i).choice(L, T, replace=True))):
                    _poison(b)
                    has = ds.read_window_into(i, pos, b["rgb"], b["mask"], b["valid"], b["present"], b["ignore"], mask_repeats=False)
                    assert np.array_equal(b["rgb"], vd["frames"][tr["positions"][pos]])
                    assert np.array_equal(np.unpackbits(b["mask"], axis=-1, bitorder="little").astype(bool), tr["masks"][pos])
                    assert np.array_equal(b["valid"], tr["valid"][pos]) and np.array_equal(b["present"], tr["present"][pos])
                    assert has == (tr["ignore"] is not None)
                    ign = np.unpackbits(b["ignore"], axis=-1, bitorder="little").astype(bool)
                    assert np.array_equal(ign, tr["ignore"][pos] if tr["ignore"] is not None else np.zeros_like(ign))
                    if tr["ignore"] is not None:
                        overlap += int((tr["ignore"][pos] & tr["masks"][pos]).sum())
                i += 1
        assert overlap > 0                                  # FG and void overlap in the source, both kept exact
        st = ds.storage_stats()
        assert st["rgb_bytes_unique"] == sum(vd["frames"].nbytes for vd in vids)
        # multi-object read: the shared video RGB is read ONCE for all co-occurring tracks (I/O accounting)
        ds2 = V.VideoSharedCSRDataset(mp_, load_siblings=True)
        io: dict[str, int] = {}
        orig = ds2._pread_into

        def counting(path, buf, off, _o=orig):
            io[Path(path).name] = io.get(Path(path).name, 0) + buf.nbytes
            return _o(path, buf, off)

        ds2._pread_into = counting
        bk = _bufs(T, H, W, 4)
        multi = int(np.argmax(ds2.sibling_group_sizes()))
        ds2.read_multi_object_into(multi, 4, bk["rgb"], bk["masks_k"], bk["valid"], bk["present_k"], bk["objv"], bk["ignore"],
                                   rng=np.random.default_rng(0))
        assert io["rgb_frames.bin"] == T * H * W * 3 and int(bk["objv"].sum()) >= 3, (io, bk["objv"])
        assert io["masks_packed.bin"] == int(bk["objv"].sum()) * T * H * (W // 8)
        # FD hygiene: use_fadvise=False opens nothing; fadvise / reads use pooled FDs; close() returns all of them
        nfd = lambda: len(os.listdir("/proc/self/fd"))  # noqa: E731
        f0 = nfd()
        ds2.close()
        ds.close()
        f_closed = nfd()
        ds2.advise_clip(0, use_fadvise=False)
        assert nfd() == f_closed
        ds2.advise_clip(0, use_fadvise=True)
        ds2.read_clip_into(0, b["rgb"], b["mask"], b["valid"], b["present"], b["ignore"])
        assert ds2.pool.open_fds() > 0
        ds2.close()
        assert nfd() == f_closed and ds2.pool.open_fds() == 0
        RESULTS["roundtrip"] = {"tracks": i, "fg_void_overlap_px_preserved": overlap, "multi_object_k4_io_bytes": io,
                                "fds_before_close": f0, "fds_after_close": f_closed, **st}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_bit_identical_vs_upstream_v1_reader() -> None:
    """Every read API vs `second_opt.vos.data.VOSMemmapDataset` over the track-duplicated v1 shards of the same data."""
    from second_opt.vos.data import VOSMemmapDataset  # noqa: PLC0415  (read-only)

    root = _tmpdir("g22_par")
    try:
        T, H, W = 8, 32, 48
        vids = make_videos(14, T, H, W, tracks=(3, 8), seed=3, ignore_frac=0.4)
        vids += make_videos(4, T, H, W, tracks=(1, 2), seed=4, dataset="mosev2")
        ex = (vids[2]["recording_key"], vids[15]["recording_key"])
        stats = {}
        for exm in (None, ex):
            m13, _ = write_v13(vids, root, per_shard=5, T=T, H=H, W=W, exclude_manifest=exm, name=f"v13_{exm is None}")
            m1 = write_v1(vids, root, per_shard=5, T=T, H=H, W=W, exclude_manifest=exm, name=f"v1_{exm is None}")
            for sib in (False, True):
                up = VOSMemmapDataset(m1, load_siblings=sib, max_siblings=4)
                me = V.VideoSharedCSRDataset(m13, load_siblings=sib, max_siblings=4)
                assert len(up) == len(me) and up.clip_ids == me.clip_ids and up.recording_keys == me.recording_keys
                assert up.dataset_names == me.dataset_names and np.array_equal(up.dataset_ids, me.dataset_ids)
                assert np.array_equal(up.sample_weights, me.sample_weights) and up.dataset_counts() == me.dataset_counts()
                assert np.array_equal(up.sibling_group_sizes(), me.sibling_group_sizes())
                assert up.sibling_coverage_stats() == me.sibling_coverage_stats()
                assert up.num_clips_excluded == me.num_clips_excluded
                n_cmp = 0
                for i in range(len(up)):
                    a, b = _bufs(T, H, W, 4), _bufs(T, H, W, 4)
                    for x in (a, b):
                        _poison(x)
                    ra = up.read_clip_into(i, a["rgb"], a["mask"], a["valid"], a["present"], a["ignore"])
                    rb = me.read_clip_into(i, b["rgb"], b["mask"], b["valid"], b["present"], b["ignore"])
                    assert ra == rb and _same(a, b, ("rgb", "mask", "valid", "present", "ignore")), i
                    g = np.random.default_rng(100 + i)
                    for fi in (np.sort(g.integers(0, T, 5)), np.array([0, 0, 1, 3, 3, 7]), np.arange(T)[::2]):
                        for x in (a, b):
                            _poison(x)
                        n = len(fi)
                        sa = {k: v[:n] for k, v in a.items() if k in ("rgb", "mask", "valid", "present", "ignore")}
                        sb = {k: v[:n] for k, v in b.items() if k in ("rgb", "mask", "valid", "present", "ignore")}
                        ra = up.read_clip_strided(i, fi, sa["rgb"], sa["mask"], sa["valid"], sa["present"], sa["ignore"])
                        rb = me.read_clip_strided(i, fi, sb["rgb"], sb["mask"], sb["valid"], sb["present"], sb["ignore"])
                        assert ra == rb and _same(sa, sb, tuple(sa)), (i, fi)
                    for k_max in (1, 2, 4):
                        for strided in (False, True):
                            for x in (a, b):
                                _poison(x)
                            fi = np.sort(np.random.default_rng(7 * i + k_max).integers(0, T, T))
                            outs = []
                            for d, x in ((up, a), (me, b)):
                                rng = np.random.default_rng(1000 + 13 * i + k_max)
                                args = (k_max, x["rgb"], x["masks_k"][:k_max], x["valid"], x["present_k"][:k_max],
                                        x["objv"][:k_max], x["ignore"])
                                dist = x["dist"] if k_max != 2 else None
                                if strided:
                                    outs.append(d.read_multi_object_strided_into(i, fi, *args, distractor_out=dist, rng=rng))
                                else:
                                    outs.append(d.read_multi_object_into(i, *args, distractor_out=dist, rng=rng))
                            keys = ("rgb", "masks_k", "valid", "present_k", "objv", "ignore") + (("dist",) if k_max != 2 else ())
                            assert outs[0] == outs[1] and _same(a, b, keys), (i, k_max, strided)
                            n_cmp += 1
                    for x in (a, b):
                        _poison(x)
                    assert up.read_distractor_into(i, a["dist"]) == me.read_distractor_into(i, b["dist"])
                    fi = np.array([0, 2, 2, 5])
                    assert up.read_distractor_strided_into(i, fi, a["dist"][:4]) == me.read_distractor_strided_into(i, fi, b["dist"][:4])
                    assert np.array_equal(a["dist"], b["dist"])
                    ga, gb = up[i], me[i]
                    assert all((np.array_equal(ga[k], gb[k]) if isinstance(ga[k], np.ndarray) else ga[k] == gb[k]) for k in ga)
                me.close()
                stats[f"exclude={exm is not None},siblings={sib}"] = {"clips": len(up), "multi_object_cmp": n_cmp,
                                                                       "clips_with_siblings": me.sibling_coverage_stats()["clips_with_siblings"]}
        RESULTS["upstream_parity"] = stats
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_header_magic_digest_and_atomic_writer() -> None:
    root = _tmpdir("g22_hdr")
    try:
        T, H, W = 4, 16, 16
        vids = make_videos(2, T, H, W, tracks=(2, 2), seed=5)
        mp_, res = write_v13(vids, root, T=T, H=H, W=W)
        ds = V.VideoSharedCSRDataset(mp_, verify_sha256=True, verify_data=True)
        ds.close()
        sdir = Path(res[0]["shard_dir"])
        # data corruption: caught by verify_data
        with open(sdir / "rgb_frames.bin", "r+b") as fh:
            fh.seek(V.HEADER_BYTES + 5)
            b = fh.read(1)
            fh.seek(V.HEADER_BYTES + 5)
            fh.write(bytes([b[0] ^ 0xFF]))
        for kw, should_fail in (({}, False), ({"verify_data": True}, True)):
            try:
                V.VideoSharedCSRDataset(mp_, **kw).close()
                assert not should_fail
            except ValueError:
                assert should_fail
        # bad magic
        with open(sdir / "masks_packed.bin", "r+b") as fh:
            fh.write(b"XXXXXXXX")
        try:
            V.VideoSharedCSRDataset(mp_)
            raise AssertionError("bad magic accepted")
        except ValueError:
            pass
        # manifest lock mismatch
        mp_.write_text(mp_.read_text() + " ")
        try:
            V.VideoSharedCSRDataset(mp_, verify_sha256=True)
            raise AssertionError("manifest lock mismatch accepted")
        except RuntimeError:
            pass
        # atomic writer: an exception inside the context leaves no shard and no tmp; a re-write replaces in one rename
        try:
            with V.VideoSharedCSRShardWriter(root / "boom") as w:
                w.add_video("sav", "v", vids[0]["frames"])
                raise KeyError("simulated crash")
        except KeyError:
            pass
        assert not (root / "boom").exists() and not (root / "boom.tmp").exists()
        mp2, res2 = write_v13(vids, root, T=T, H=H, W=W, name="again")
        mp3, res3 = write_v13(vids, root, T=T, H=H, W=W, name="again")
        assert res2[0]["index_sha256"] == res3[0]["index_sha256"]
        assert not any(p.name.endswith(".tmp") for p in (root / "again").iterdir())
        moved = root.parent / (root.name + "_moved")       # bug-hunter P3-2: a moved cache tree still opens
        shutil.rmtree(moved, ignore_errors=True)
        moved.mkdir()
        os.replace(root / "again", moved / "again")
        os.replace(mp2, moved / mp2.name)
        os.replace(mp2.with_suffix(".sha256"), moved / mp2.with_suffix(".sha256").name)
        ds_m = V.VideoSharedCSRDataset(moved / mp2.name, verify_sha256=True)
        assert len(ds_m) == sum(len(v["tracks"]) for v in vids)
        ds_m.close()
        shutil.rmtree(moved, ignore_errors=True)
        RESULTS["header_digest_atomic"] = {"moved_cache_tree_opens": True,"verify_data_detects_bitflip": True, "bad_magic_rejected": True,
                                           "manifest_lock_enforced": True, "crash_leaves_nothing": True,
                                           "rewrite_deterministic_index_sha": res2[0]["index_sha256"]}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_long_recording_window_sampler() -> None:
    root = _tmpdir("g22_samp")
    try:
        H = W = 16
        vids = make_videos(6, 8, H, W, tracks=(1, 3), seed=6, L=97, subset_frac=0.0)
        vids += make_videos(3, 8, H, W, tracks=(1, 2), seed=7, L=40)
        ex = (vids[1]["recording_key"],)
        mp_, _ = write_v13(vids, root, per_shard=3, T=8, H=H, W=W, exclude_manifest=(vids[0]["recording_key"],))
        ds = V.VideoSharedCSRDataset(mp_)
        out = {}
        for T in (8, 16, 32):
            for hop, stride in ((None, 1), (T // 2, 1), (None, 2), (3, 1)):
                full = []
                for r in range(2):
                    s = V.LongRecordingWindowSampler(ds, T, hop=hop, stride=stride, seed=11, rank=r, world_size=2,
                                                     exclude_recording_keys=ex)
                    s.set_epoch(3)
                    wins = list(s)
                    assert len(wins) == len(s) == s.n_windows // 2
                    for ci, pos in wins:
                        assert ds.recording_keys[ci] not in frozenset(ex) | ds.exclude_recording_keys
                        assert pos.shape == (T,) and int(pos.min()) >= 0 and int(pos.max()) < ds.track_len[ci]
                        assert np.all(np.diff(pos) == s.stride)
                    full += [(ci, int(pos[0])) for ci, pos in wins]
                assert len(full) == len(set(full))                          # zero duplicates across ranks / epoch
                # determinism, epoch change, exact mid-epoch resume
                a = V.LongRecordingWindowSampler(ds, T, hop=hop, stride=stride, seed=11, exclude_recording_keys=ex)
                a.set_epoch(5)
                ref = [(c, tuple(p)) for c, p in a]
                b = V.LongRecordingWindowSampler(ds, T, hop=hop, stride=stride, seed=11, exclude_recording_keys=ex)
                b.set_epoch(5)
                it = iter(b)
                k = len(ref) // 3
                head = [(c, tuple(p)) for c, p in (next(it) for _ in range(k))]
                sd = b.state_dict()
                c2 = V.LongRecordingWindowSampler(ds, T, hop=hop, stride=stride, seed=11, exclude_recording_keys=ex)
                c2.load_state_dict(json.loads(json.dumps(sd)))
                tail = [(c, tuple(p)) for c, p in c2]
                assert head + tail == ref
                e6 = V.LongRecordingWindowSampler(ds, T, hop=hop, stride=stride, seed=11, exclude_recording_keys=ex)
                e6.set_epoch(6)
                assert [(c, tuple(p)) for c, p in e6] != ref or len(ref) <= 1
                out[f"T{T}_hop{hop}_stride{stride}"] = a.n_windows
        bad = V.LongRecordingWindowSampler(ds, 16, seed=1)
        try:
            bad.load_state_dict({**V.LongRecordingWindowSampler(ds, 16, seed=2).state_dict()})
            raise AssertionError("mismatched sampler state accepted")
        except ValueError:
            pass
        try:
            V.LongRecordingWindowSampler(ds, 12)
            raise AssertionError("unsupported T accepted")
        except ValueError:
            pass
        b = _bufs(32, H, W)
        s = V.LongRecordingWindowSampler(ds, 32, stride=2, seed=0)
        ci, pos = next(iter(s))
        ds.read_window_into(ci, pos, b["rgb"], b["mask"], b["valid"], b["present"], b["ignore"])
        ds.close()
        RESULTS["sampler_windows"] = out
    finally:
        shutil.rmtree(root, ignore_errors=True)


_FD_CHILD = r"""
import json, os, signal, sys, threading, time
import numpy as np
sys.path[:0] = {paths!r}
from gb300_speedup_lab.walnut_h4k4_lab import g22_video_shared_csr_memmap as V
from gb300_speedup_lab.walnut_h4k4_lab.g19_phase6_hygiene_and_manifest import ShardFDLRUPool

def nfd():
    return len(os.listdir("/proc/self/fd"))

base = nfd()
ds = V.VideoSharedCSRDataset({manifest!r}, max_open_fds=512, io_slots=16)
pool = ds.pool
exp = dict(np.load({expected!r}))
T, H, W = ds.t_len, ds.height, ds.width
errs, reads, peak = [], [0], [0]
stop = threading.Event()

def mon():
    while not stop.is_set():
        peak[0] = max(peak[0], nfd() - base)
        time.sleep(0.0005)

def work(seed):
    g = np.random.default_rng(seed)
    rgb = np.empty((T, H, W, 3), np.uint8); m = np.empty((T, H, W // 8), np.uint8)
    va = np.empty(T, np.uint8); pr = np.empty(T, np.uint8); ig = np.empty((T, H, W // 8), np.uint8)
    t_end = time.time() + {seconds!r}
    while time.time() < t_end:
        i = int(g.integers(len(ds)))
        try:
            ds.read_clip_into(i, rgb, m, va, pr, ig)
            if int(rgb.sum(dtype=np.int64)) != int(exp["rgb_sum"][i]) or int(m.sum(dtype=np.int64)) != int(exp["mask_sum"][i]):
                errs.append(("content", i))
            reads[0] += 1
        except Exception as e:
            errs.append(repr(e))

# phase 1: fork while EVERY io slot is held by a parent thread (the child must not inherit the held slots)
held, rel = threading.Barrier(17), threading.Event()
def holder():
    ds._io_sem.acquire(); held.wait(); rel.wait(); ds._io_sem.release()
hs = [threading.Thread(target=holder) for _ in range(16)]
for t in hs: t.start()
held.wait()
pid0 = os.fork()
if pid0 == 0:
    signal.alarm(20)                               # a hang fails fast instead of orphaning
    rgb = np.empty((T, H, W, 3), np.uint8); m = np.empty((T, H, W // 8), np.uint8)
    va = np.empty(T, np.uint8); pr = np.empty(T, np.uint8); ig = np.empty((T, H, W // 8), np.uint8)
    ds.read_clip_into(0, rgb, m, va, pr, ig)
    os._exit(0 if int(rgb.sum(dtype=np.int64)) == int(exp["rgb_sum"][0]) else 4)
_, status0 = os.waitpid(pid0, 0)
rel.set()
for t in hs: t.join()

mt = threading.Thread(target=mon); mt.start()
ths = [threading.Thread(target=work, args=(s,)) for s in range(16)]
for t in ths: t.start()
time.sleep({seconds!r} / 2)
pid = os.fork()                                    # fork while 16 readers + eviction are live
if pid == 0:
    signal.alarm(60)
    cb = nfd()
    ok = 0; bad = 0
    rgb = np.empty((T, H, W, 3), np.uint8); m = np.empty((T, H, W // 8), np.uint8)
    va = np.empty(T, np.uint8); pr = np.empty(T, np.uint8); ig = np.empty((T, H, W // 8), np.uint8)
    for i in range(0, len(ds), 3):
        try:
            ds.read_clip_into(i, rgb, m, va, pr, ig)
            ok += int(int(rgb.sum(dtype=np.int64)) == int(exp["rgb_sum"][i]))
        except Exception:
            bad += 1
    st = pool.stats()
    os.write(1, (json.dumps({{"child_reads_ok": ok, "child_errors": bad, "child_open_fds_pool": st["open_fds"],
                              "child_fd_growth": nfd() - cb, "child_fork_resets": st["fork_resets"]}}) + "\n").encode())
    os._exit(0 if bad == 0 else 3)
_, status = os.waitpid(pid, 0)
for t in ths: t.join()
stop.set(); mt.join()
st = pool.stats()
ds.close()
print(json.dumps({{"reads": reads[0], "errors": errs[:5], "n_errors": len(errs), "peak_fd_growth": peak[0],
                  "pool": st, "fds_after_close": nfd() - base, "child_status": status, "all_slots_held_fork_child_status": status0,
                  "n_shards": len(ds.shards),
                  "n_paths": 3 * len(ds.shards)}}))
"""


def test_fd_pool_924_shards_16_threads_and_fork() -> None:
    """<= 512 open FDs PROCESS-WIDE (sampled from /proc/self/fd every 0.5 ms) across 924 shards (2772 data files)
    under 16 reader threads + LRU eviction + a fork() of the live process; 0 EBADF / read errors, content-checked, 0 FDs
    left after close().  Runs in an isolated subprocess (small heap)."""
    root = _tmpdir("g22_fd")
    try:
        T, H, W = 4, 8, 16
        exp_r, exp_m = [], []
        res = []
        g = np.random.default_rng(0)
        for s in range(924):
            with V.VideoSharedCSRShardWriter(root / "shards" / f"s{s:04d}") as w:
                fr = g.integers(0, 256, (T, H, W, 3), dtype=np.uint8)
                vi = w.add_video("sav_manual", f"v{s}", fr)
                for k in range(2):
                    m = g.random((T, H, W)) < 0.3
                    w.add_track(vi, k + 1, np.arange(T), m, np.ones(T), np.ones(T))
                    exp_r.append(int(fr.sum(dtype=np.int64)))
                    exp_m.append(int(V.pack_bits(m).sum(dtype=np.int64)))
                res.append(w.close())
        mp_ = root / "man.json"
        V.write_v13_manifest(mp_, res, t_len=T, height=H, width=W, cache_root=root)
        np.savez(root / "exp.npz", rgb_sum=np.asarray(exp_r), mask_sum=np.asarray(exp_m))
        code = _FD_CHILD.format(paths=[str(_REPO), str(_REPO / "b300_400m_scratch" / "src")], manifest=str(mp_),
                                expected=str(root / "exp.npz"), seconds=6.0)
        p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, start_new_session=True)
        try:
            so, se = p.communicate(timeout=300)
        except subprocess.TimeoutExpired:
            import signal  # noqa: PLC0415
            os.killpg(p.pid, signal.SIGKILL)            # whole session: no orphaned fork children
            so, se = p.communicate()
            raise AssertionError(f"fd stress timed out: {so[-2000:]} {se[-2000:]}")
        lines = [ln for ln in so.splitlines() if ln.startswith("{")]
        assert p.returncode == 0 and len(lines) == 2, (p.returncode, so[-2000:], se[-3000:])
        child, parent = json.loads(lines[0]), json.loads(lines[1])
        RESULTS["fd_stress"] = {"parent": parent, "fork_child": child}
        assert parent["n_shards"] == 924 and parent["n_errors"] == 0 and parent["reads"] > 1000
        assert parent["pool"]["peak_open"] <= 512 - 16 and parent["pool"]["overflow_events"] == 0
        assert parent["peak_fd_growth"] <= 512 and parent["pool"]["open_errors"] == 0
        assert parent["pool"]["evictions"] > 0 and parent["fds_after_close"] == 0 and parent["child_status"] == 0
        assert parent["all_slots_held_fork_child_status"] == 0
        assert child["child_errors"] == 0 and child["child_reads_ok"] == len(range(0, 2 * 924, 3))
        assert child["child_open_fds_pool"] <= 512 and child["child_fork_resets"] >= 1
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------------------------------------------


def _throughput(ds: Any, T: int, H: int, W: int, seconds: float, workers: int, multi: bool = False) -> dict[str, Any]:
    n = len(ds)
    stop = time.perf_counter() + seconds
    counts = [0] * workers

    def work(w: int) -> None:
        g = np.random.default_rng(w)
        b = _bufs(T, H, W, 4)
        while time.perf_counter() < stop:
            i = int(g.integers(n))
            if multi:
                ds.read_multi_object_into(i, 4, b["rgb"], b["masks_k"], b["valid"], b["present_k"], b["objv"], b["ignore"],
                                          rng=g)
            else:
                ds.read_clip_into(i, b["rgb"], b["mask"], b["valid"], b["present"], b["ignore"])
            counts[w] += 1

    t0 = time.perf_counter()
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, range(workers)))
    dt = time.perf_counter() - t0
    c = sum(counts)
    return {"clips": c, "seconds": round(dt, 2), "clips_per_s": round(c / dt, 1),
            "rgb_GB_per_s": round(c * T * H * W * 3 / dt / 1e9, 2), "workers": workers}


def _drop_page_cache(files: list[Path]) -> int:
    """Evict our own (fsynced) shard files from the page cache: `posix_fadvise(DONTNEED)`; returns bytes covered."""
    tot = 0
    for f in files:
        fd = os.open(str(f), os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            tot += os.fstat(fd).st_size
        finally:
            os.close(fd)
    return tot


def _resident_frac(files: list[Path]) -> float:
    """Fraction of the files' pages resident in the page cache (`mincore` over a transient read-only mmap)."""
    import ctypes  # noqa: PLC0415
    import mmap  # noqa: PLC0415

    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    res = tot = 0
    for f in files:
        sz = f.stat().st_size
        if sz == 0:
            continue
        fd = os.open(str(f), os.O_RDONLY)
        try:
            mm = mmap.mmap(fd, sz, access=mmap.ACCESS_READ)
        finally:
            os.close(fd)
        try:
            n = (sz + mmap.PAGESIZE - 1) // mmap.PAGESIZE
            vec = (ctypes.c_ubyte * n)()
            arr = np.frombuffer(mm, dtype=np.uint8)
            if libc.mincore(ctypes.c_void_p(arr.ctypes.data), ctypes.c_size_t(sz), vec) != 0:
                raise OSError(ctypes.get_errno(), "mincore")
            res += int(np.count_nonzero(np.frombuffer(vec, dtype=np.uint8) & 1))
            tot += n
            del arr
        finally:
            mm.close()
    return res / tot if tot else 0.0


def _one_pass(ds: Any, T: int, H: int, W: int, workers: int, seed: int) -> dict[str, Any]:
    """Every clip read exactly once (seeded random order, dealt to `workers` threads): a cold pass from disk."""
    order = np.random.default_rng(seed).permutation(len(ds))
    parts = [order[w::workers] for w in range(workers)]

    def work(idx: np.ndarray) -> int:
        b = _bufs(T, H, W)
        for i in idx:
            ds.read_clip_into(int(i), b["rgb"], b["mask"], b["valid"], b["present"], b["ignore"])
        return len(idx)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(workers) as ex:
        c = sum(ex.map(work, parts))
    dt = time.perf_counter() - t0
    return {"clips": c, "seconds": round(dt, 3), "clips_per_s": round(c / dt, 1),
            "logical_rgb_GB_per_s": round(c * T * H * W * 3 / dt / 1e9, 2), "workers": workers}


def bench(a: Any) -> dict[str, Any]:
    from second_opt.vos.data import VOSMemmapDataset  # noqa: PLC0415

    out: dict[str, Any] = {"configs": {}}
    fails = []
    for T, S in ((8, 384), (16, 384), (8, 512), (16, 512)):
        root = _tmpdir(f"g22_bench_T{T}_{S}")
        try:
            t0 = time.perf_counter()
            vids = make_videos(int(a.videos), T, S, S, tracks=(3, 8), seed=T * 1000 + S, ignore_frac=0.2)
            m13, res = write_v13(vids, root, per_shard=8, T=T, H=S, W=S)
            w13 = time.perf_counter() - t0
            m1 = write_v1(vids, root, per_shard=8, T=T, H=S, W=S)
            n_tracks = sum(len(v["tracks"]) for v in vids)
            del vids
            v13_rgb = sum((Path(r["shard_dir"]) / "rgb_frames.bin").stat().st_size for r in res)
            v1_rgb = sum(f.stat().st_size for f in (root / "v1").glob("*/rgb.bin"))
            tot13 = sum(f.stat().st_size for f in (root / "v13").rglob("*") if f.is_file())
            tot1 = sum(f.stat().st_size for f in (root / "v1").rglob("*") if f.is_file())
            me = V.VideoSharedCSRDataset(m13, load_siblings=True)
            up = VOSMemmapDataset(m1, load_siblings=True)
            st = me.storage_stats()
            cfg = {"T": T, "S": S, "videos": int(a.videos), "tracks": n_tracks, "tracks_per_video": round(n_tracks / int(a.videos), 2),
                   "rgb_bytes_v13_file": v13_rgb, "rgb_bytes_v1_file": v1_rgb, "rgb_saving_x": round(v1_rgb / v13_rgb, 3),
                   "rgb_bytes_unique_payload": st["rgb_bytes_unique"], "rgb_bytes_duplicated_payload": st["rgb_bytes_track_duplicated"],
                   "total_bytes_v13": tot13, "total_bytes_v1": tot1, "total_saving_x": round(tot1 / tot13, 3),
                   "write_v13_s": round(w13, 1)}
            for _ in range(2):                                         # warm page cache for both
                _throughput(me, T, S, S, 1.0, int(a.workers))
                _throughput(up, T, S, S, 1.0, int(a.workers))
            cfg["v13_read_clip"] = _throughput(me, T, S, S, float(a.seconds), int(a.workers))
            cfg["v1_upstream_read_clip"] = _throughput(up, T, S, S, float(a.seconds), int(a.workers))
            cfg["v13_read_multi_object_k4"] = _throughput(me, T, S, S, float(a.seconds), int(a.workers), multi=True)
            cfg["v1_upstream_read_multi_object_k4"] = _throughput(up, T, S, S, float(a.seconds), int(a.workers), multi=True)
            cfg["v13_pool"] = me.pool.stats()
            me.close()
            # cold page cache (neon #2798 P3): drop both file sets (`posix_fadvise(DONTNEED)`, residency verified with
            # `mincore`), fresh readers (no stale mmaps), then ONE pass reading every clip once from disk.  The data
            # sets are small enough to re-warm within ~1 s, so a timed window would mostly measure RAM again.
            import gc  # noqa: PLC0415
            del up
            gc.collect()
            f13 = [f for f in (root / "v13").rglob("*.bin")]
            f1 = [f for f in (root / "v1").rglob("*.bin")]
            for tag, files, mk in (("v13", f13, lambda: V.VideoSharedCSRDataset(m13, load_siblings=True)),
                                   ("v1_upstream", f1, lambda: VOSMemmapDataset(m1, load_siblings=True))):
                d = mk()
                gc.collect()
                _drop_page_cache(f13 + f1)
                rf = _resident_frac(files)
                cfg[f"{tag}_read_clip_cold_one_pass"] = {**_one_pass(d, T, S, S, int(a.workers), seed=T + S),
                                                         "resident_frac_before": round(rf, 4),
                                                         "file_bytes": sum(f.stat().st_size for f in files),
                                                         "resident_frac_after": round(_resident_frac(files), 4)}
                if hasattr(d, "close"):
                    d.close()
                del d
                gc.collect()
            out["configs"][f"T{T}_{S}"] = cfg
            print("[g22] bench", json.dumps({k: v for k, v in cfg.items() if k != "v13_pool"}), flush=True)
            if not 4.0 <= cfg["rgb_saving_x"] <= 8.0:
                fails.append(f"T{T}_{S}: RGB saving {cfg['rgb_saving_x']} outside 4-8x")
            if min(cfg["v13_read_clip"]["clips_per_s"], cfg["v13_read_multi_object_k4"]["clips_per_s"],
                   cfg["v13_read_clip_cold_one_pass"]["clips_per_s"]) < 100:
                fails.append(f"T{T}_{S}: < 100 clips/s")
        finally:
            shutil.rmtree(root, ignore_errors=True)
    out["fails"] = fails
    return out


# ---------------------------------------------------------------------------------------------------------------


def _write(out_json: str, key: str, rec: dict[str, Any]) -> None:
    rec = {**rec, "files_sha256": V.files_sha256(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "host": os.uname().nodename,
           "numpy": np.__version__, "python": sys.version.split()[0], "cpus": os.cpu_count()}
    p = Path(out_json)
    old = json.loads(p.read_text()) if p.exists() else {}
    old[key] = rec
    p.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))


def _run_cpu(out_json: str | None) -> int:
    TMP.mkdir(parents=True, exist_ok=True)
    names = [n for n in globals() if n.startswith("test_") and callable(globals()[n])]
    res, fails = {}, 0
    for n in names:
        t0 = time.perf_counter()
        try:
            globals()[n]()
            st = "pass"
        except BaseException:  # noqa: BLE001
            st, fails = "FAIL", fails + 1
            traceback.print_exc()
        res[n] = {"status": st, "sec": round(time.perf_counter() - t0, 2)}
        print(f"{st:5s} {res[n]['sec']:7.2f}s {n}", flush=True)
    print(f"{len(names) - fails}/{len(names)} ok")
    if out_json:
        _write(out_json, "cpu", {"results": res, "fails": fails, "metrics": RESULTS})
    return 1 if fails else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "bench"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--key", default=None)
    ap.add_argument("--videos", type=int, default=48)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=8.0)
    a = ap.parse_args()
    if a.mode == "cpu":
        sys.exit(_run_cpu(a.json))
    r = bench(a)
    if a.json:
        _write(a.json, a.key or a.mode, {"result": r})
    print(f"[g22] {a.mode} done fails={r.get('fails')}", flush=True)
    sys.exit(1 if r.get("fails") else 0)
