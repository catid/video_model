"""PTX divergent-barrier taint scan + `ptxas-blackwell` spill audit helpers for sm_103a Triton kernels.

Divergent-barrier heuristic (single function, flow-insensitive taint fixpoint):
  * registers written by `ld.global` / `ld.shared` / `ld.volatile` / `ld.local` / `ldmatrix` / `tcgen05.ld` /
    `atom.*` are *tainted* (their value may differ per thread / per CTA, e.g. a racing read of a global amax;
    `ld.local` / `tcgen05.ld` keep the taint of spilled / TMEM-staged data values);
  * taint propagates through every instruction whose source operands include a tainted register (iterated to a
    fixpoint over the whole function, so loop-carried values tainted later in a loop body are also seen;
    Triton PTX is near-SSA, so flow-insensitivity costs essentially no precision);
  * dual-predicate `setp ... %p1|%p2` taints both predicate destinations;
  * a conditional `@%p bra L` whose predicate `%p` is tainted is reported if a CTA barrier
    (`bar.sync` / `barrier.sync` / `bar.arrive` / `barrier.arrive` / `bar.red`) lies on the path it skips:
    `[branch, L)` for a forward target, or the fall-through run up to the next unconditional `bra`/`ret`/`exit`
    for a backward target (LLVM often lays a loop latch out above the header, so an in-loop
    `if <loaded value>: ... bar.sync ...` compiles to a backward-target branch).

This is the pattern behind the G1 Part-3/4 hang (`if <value loaded from global>: ... bar.sync ... atomic_max`).

Known limits (heuristic, not a proof):
  * CTA-uniform branches on shared-memory values can be reported as possible false positives: inspect the finding.
  * Thread-id-divergent branches (`%tid`-derived predicates) around barriers are out of scope.
  * Path analysis is layout-based (no full CFG / post-dominator analysis): unusual block layouts can hide a skipped
    barrier.

Public API:
  * `scan(ptx) -> list[(line_idx, branch_text, [barrier_lines])]` (empty list == clean)
  * `ptxas_path() -> str`  (the `ptxas-blackwell` bundled with the active Triton install)
  * `ptxas_stats(ptx, flag_sets=DEFAULT_FLAG_SETS, arch="sm_103a") -> (regs, stack, spill_st, spill_ld)`:
    worst value per field over ALL flag sets; the default runs BOTH repo gates, plain `-O3` (default register
    allocator) AND `-lineinfo --regAllocOptLevel=2` (the Triton runtime config), as two separate ptxas runs.

Stdlib only (`triton` is imported lazily by `ptxas_path` to locate the bundled ptxas).
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from typing import Sequence

__all__ = ["DEFAULT_FLAG_SETS", "scan", "ptxas_path", "ptxas_stats"]

DEFAULT_FLAG_SETS: tuple[tuple[str, ...], ...] = (("-O3",), ("-lineinfo", "--regAllocOptLevel=2"))

_REG = re.compile(r"%[a-z]+\d+")
_LABEL = re.compile(r"^\$L__\w+:$")
_BRANCH = re.compile(r"^@(!?)(%p\d+)\s+bra(?:\.uni)?\s+(\$L__\w+);")
_BARRIER = re.compile(r"\b(bar\.sync|barrier\.sync|bar\.arrive|barrier\.arrive|bar\.red)\b")
_UNCOND_END = re.compile(r"^\s*(bra(?:\.uni)?\s+\$L__\w+;|ret;|exit;)")
_TAINT_SRC_OPS = ("ld.global", "ld.shared", "ld.volatile", "ld.local", "ldmatrix", "tcgen05.ld", "atom.")
_NO_DST_OPS = ("st.", "red.", "bar", "barrier", "tcgen05", "mbarrier", "fence", "membar")


def _dst_src(op: str, body: str, regs: list[str]) -> tuple[list[str], list[str]]:
    mb = re.search(r"\{([^}]*)\}", body)
    if (op.startswith("ld") or op.startswith("tcgen05.ld")) and mb:  # vector / TMEM load: brace-group destinations
        return _REG.findall(mb.group(1)), _REG.findall(body[mb.end() :])
    if op.startswith("setp") and re.search(r"%p\d+\s*\|\s*%p\d+", body):  # dual-predicate setp
        return regs[:2], regs[2:]
    return regs[:1], regs[1:]


def scan(ptx: str) -> list[tuple[int, str, list[str]]]:
    """Return forward branches on load-derived predicates that skip over a CTA barrier (empty == clean)."""
    lines = [ln.strip() for ln in ptx.splitlines()]
    label_idx = {}
    for i, ln in enumerate(lines):  # LLVM annotates loop / crit-edge labels with trailing `// ...` comments
        lb = ln.split("//")[0].strip()
        if _LABEL.match(lb):
            label_idx[lb[:-1]] = i
    branches: list[tuple[int, str, str, str]] = []
    edges: list[tuple[list[str], list[str], bool]] = []  # (dsts, srcs, is_source)
    for i, ln in enumerate(lines):
        if not ln or ln.startswith("//") or ln.startswith("."):
            continue
        body = ln.split("//")[0]
        m_br = _BRANCH.match(body)
        if m_br:
            branches.append((i, body, m_br.group(2), m_br.group(3)))
            continue
        toks = body.replace(",", " ").replace(";", " ").split()
        if not toks:
            continue
        op_i = 1 if toks[0].startswith("@") else 0
        if op_i >= len(toks):
            continue
        op = toks[op_i]
        regs = _REG.findall(body)
        if not regs:
            continue
        is_src = op.startswith(_TAINT_SRC_OPS)
        if not is_src and op.startswith(_NO_DST_OPS):
            continue
        dsts, srcs = _dst_src(op, body, regs)
        edges.append((dsts, srcs, is_src))
    tainted: set[str] = set()
    changed = True
    while changed:  # flow-insensitive fixpoint (catches loop-carried taint)
        changed = False
        for dsts, srcs, is_src in edges:
            if (is_src or any(s in tainted for s in srcs)) and not tainted.issuperset(dsts):
                tainted.update(dsts)
                changed = True
    findings: list[tuple[int, str, list[str]]] = []
    for i, body, pred, lab in branches:
        if pred not in tainted or lab not in label_idx:
            continue
        if label_idx[lab] > i:  # forward branch: skips [i+1, L)
            seg = lines[i + 1 : label_idx[lab]]
        else:  # backward target (e.g. loop latch laid out above the header): skips the fall-through run
            end = i + 1
            while end < len(lines) and not _UNCOND_END.match(lines[end].split("//")[0]):
                end += 1
            seg = lines[i + 1 : end]
        bars = [s for s in seg if _BARRIER.search(s)]
        if bars:
            findings.append((i, body, bars[:3]))
    return findings


def ptxas_path() -> str:
    """`ptxas-blackwell` shipped with the active Triton (no hardcoded venv / python-version paths)."""
    import triton.backends.nvidia.compiler as _nvc

    return os.path.join(os.path.dirname(os.path.abspath(_nvc.__file__)), "bin", "ptxas-blackwell")


_STACK_SPILL = re.compile(r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads")
_REGS = re.compile(r"Used\s+(\d+)\s+registers")


def ptxas_stats(
    ptx: str,
    flag_sets: Sequence[Sequence[str]] = DEFAULT_FLAG_SETS,
    arch: str = "sm_103a",
    timeout: float = 300.0,
    tmp_dir: str | None = None,
) -> tuple[int, int, int, int]:
    """Assemble `ptx` (text or path) once per flag set with `ptxas -v`; return worst `(regs, stack, spill_st, spill_ld)`.

    PTX text is written to a short-lived file in `tmp_dir` (default: `$TRITON_CACHE_DIR`, so scratch stays on the
    `/home` filesystem per repo rules; falls back to the system temp dir only if neither is set).
    """
    if isinstance(flag_sets, (str, bytes)) or (len(flag_sets) > 0 and isinstance(flag_sets[0], str)):
        raise TypeError("flag_sets must be a sequence of flag sequences, e.g. (('-O3',), ('--regAllocOptLevel=2',))")
    is_path = "\n" not in ptx and os.path.isfile(ptx)
    tmp = None
    worst = [0, 0, 0, 0]
    try:
        if is_path:
            src = ptx
        else:
            d = tmp_dir or os.environ.get("TRITON_CACHE_DIR") or None
            if d is not None:
                os.makedirs(d, exist_ok=True)
            fd, tmp = tempfile.mkstemp(suffix=".ptx", dir=d)
            with os.fdopen(fd, "w") as f:
                f.write(ptx)
            src = tmp
        for flags in flag_sets:
            r = subprocess.run(
                [ptxas_path(), f"--gpu-name={arch}", *flags, "-v", src, "-o", os.devnull],
                capture_output=True, text=True, timeout=timeout, check=True,
            )
            worst[0] = max([worst[0], *(int(v) for v in _REGS.findall(r.stderr))])
            for m in _STACK_SPILL.finditer(r.stderr):
                worst[1:] = [max(a, int(b)) for a, b in zip(worst[1:], m.groups())]
    finally:
        if tmp is not None:
            os.unlink(tmp)
    return worst[0], worst[1], worst[2], worst[3]
