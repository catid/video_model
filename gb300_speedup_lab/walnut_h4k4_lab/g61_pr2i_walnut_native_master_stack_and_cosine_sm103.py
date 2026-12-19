"""Wave G61-PR2I-Walnut-Native-MasterStack-And-Cosine-SM103 v2.

Put the patched PR-2K src tree on PYTHONPATH. Acquire after Walnut's fast stack
and before regional compile or DDP. Keep the lease through optimizer.step().
If using F4, install before partitioning and add lease.f4.loss(out, targets)
to the training loss. Stage-3 optimizes bridge.trainable.parameters() and
passes the returned next_state explicitly to the next chunk.

Run --cpu, then --bench --warmup 4 --iters 4 under the GPU1 guard, then
--validate. The CLI uses a private copy of the release under cache/tmp_g61.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import wraps
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
from types import FunctionType, MappingProxyType
from unittest.mock import patch

_WAVE = "G61-PR2I-Walnut-Native-MasterStack-And-Cosine-SM103"
_VERSION = "v2"
_COMMIT = "b920b5e87d2b0d5c9c77d8aea907c2b636063322"
_DEFAULT_PIN = "pr2i_b920b5e"
_MODULE = Path(__file__).resolve()
_TESTS = _MODULE.parent / "tests" / ("test_" + _MODULE.name)
_REPO = _MODULE.parents[2]
_CACHE = _REPO.parent / "cache"
_SRC = _CACHE / "walnut_pr2k_src/src"
_WORK = _CACHE / "tmp_g61"
_SIM = _WORK / "sim_live_walnut_pr2k"
_OUTPUT = _REPO.parent / "walnut_h4k4_runs/g61_pr2i_walnut_native_master_stack_and_cosine_gb300_bench.json"


def _environment():
    _WORK.mkdir(exist_ok=True, parents=True)
    for name, sub in dict(TMPDIR="", TEMP="", TMP="", TRITON_HOME="", TRITON_CACHE_DIR="triton",
                          XDG_CACHE_HOME="xdg", CUDA_CACHE_PATH="cuda", CCACHE_DIR="ccache",
                          TORCH_EXTENSIONS_DIR="extensions", TORCHINDUCTOR_CACHE_DIR="inductor",
                          MPLCONFIGDIR="mpl").items():
        os.environ[name] = str(_WORK / sub)
    (_WORK / "xdg/torch/kernels").mkdir(parents=True, exist_ok=True)
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                      OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    sys.dont_write_bytecode = True
    # The lab imports second_opt during package initialization.
    import hashlib, tempfile
    h = hashlib.sha256()
    root = _SRC.parent
    for name in ("src", "scripts", "tests", "results_vos"):
        sub_dir = root / name
        if sub_dir.exists():
            for p in sorted(sub_dir.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and ".cache" not in p.parts and p.suffix != ".pyc":
                    h.update(str(p.relative_to(root)).encode())
                    h.update(p.read_bytes())
    pp = root / "pyproject.toml"
    if pp.is_file():
        h.update(b"pyproject.toml")
        h.update(pp.read_bytes())
    expected_sha = h.hexdigest()
    marker_file = _SIM / ".sim_src_sha"
    if not _SIM.exists() or not marker_file.exists() or marker_file.read_text().strip() != expected_sha:
        stage = Path(tempfile.mkdtemp(prefix="sim_stage_", dir=_WORK))
        stale = None
        try:
            for name in ("src", "scripts", "tests", "results_vos"):
                shutil.copytree(root / name, stage / name)
            shutil.copyfile(pp, stage / "pyproject.toml")
            (stage / ".sim_src_sha").write_text(expected_sha)
            if _SIM.exists():
                stale = Path(tempfile.mkdtemp(prefix="sim_stale_", dir=_WORK))
                stale.rmdir()
                _SIM.replace(stale)
            try:
                stage.replace(_SIM)
            except Exception:
                if stale is not None and stale.exists() and not _SIM.exists():
                    stale.replace(_SIM)
                raise
            if stale is not None:
                shutil.rmtree(stale, ignore_errors=True)
        except Exception:
            shutil.rmtree(stage, ignore_errors=True)
            raise
    paths = [str(_SIM / "src"), str(_SIM), str(_REPO), str(_TESTS.parent)]
    sys.path[:0] = paths
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)


if __name__ == "__main__":
    _environment()

import torch
from gb300_speedup_lab.walnut_h4k4_lab import (
    g57_pr2h_walnut_native_master_stack_sm103 as g57,
    g58_pr2h_native_cosine_attn_sm103 as g58,
    g60_stride4_f4_smallobj_writer_aux_and_i12_sm103 as g60,
)

_source, _sha = g57._source, g57._sha
_BANK = g57._BANK
# Dotted Python module names, including package initializers, and relative
# CUDA paths. These are release constants, never populated from a live tree.
_PR2I = MappingProxyType({
    "second_opt.__init__": "a1a6d2c3c4589865ab117550655d9cacf877e24fac075d3a8b9830bcfe59bdea",
    "second_opt.data": "d8f486e4016bebf554aa542f48539a19bb11863587458df10da70a021ae5273b",
    "second_opt.distributed": "8fc436e189a52e7536b532f7412350902cca0e4479431f62741fb72656a66cb4",
    "second_opt.eval_downstream": "e65c4e0819f118d39bd1d37350ae519d639c7b8e71ce3fff1150e4b8cf73ef3c",
    "second_opt.model": "be3cc5a26c9156e1e845c8d0f5943c3e85c229eef96c4964cab4c698b199e443",
    "second_opt.optimizers.__init__": "e193f6bacf3b3e7722b67f7599aafc21f4422c70a7aae20f5f7e9bc4d3a5e9b4",
    "second_opt.optimizers.common": "1d53e84b78ae8acd56e84d89b8bcdbeab6944d237a2300de2dbf2eec3269d92d",
    "second_opt.optimizers.it_cancels": "f96ca46da57d2b09155be63a1d9bc7a735155e6a8067109127c0b467a32fdfd4",
    "second_opt.optimizers.kfac": "83d5ac9b3a5f7e47193c6196b0008e946962c13eb611ac3f1f870643408aaf03",
    "second_opt.optimizers.muon": "5b5edb9b0999a5ec82731879157a35c2c38b9611b543549ee6904a228c711937",
    "second_opt.optimizers.okls": "898ec9f2b30d184c550eecb59105db446fc760f48d3ad1920c463a85e7933700",
    "second_opt.optimizers.psgd_kron": "b72be6725aec93ab3b6f4555a84162d95f0a766f414c603428131b8143206848",
    "second_opt.optimizers.shampoo": "b708c965a1998d6591869f2f62b000d12005f79dd5224ed04d888abfeb62f4ff",
    "second_opt.train": "5f85924586a553a6a59c81bdab6c810b932a8280adadd91ac78a6b7e099ff18c",
    "second_opt.vos.__init__": "ea20878dea9f430e557c299ed09aa32cf0e3d8bca6ce89cb08305ef9227aceab",
    "second_opt.vos.attention_3d": "fcdb93ee89b66ecc7e7942158c9d70b17f28e2be4506e856d3d872e8596449ec",
    "second_opt.vos.attnres_triton": "636c508080554f7ac1d2c9014d8db61a74a0b501347471420a46b835f60d8562",
    "second_opt.vos.causal_objdist_q8_triton": "e5d8831bc0f4082690544a824007efc450526fdf64256f571e486665ff5a1caa",
    "second_opt.vos.corr_kernels": "9f4e383e29e54b2f1250b22f4c1c089fff1acbcc71380ae1447bcc44e28ad590",
    "second_opt/vos/csrc/ddp_bf16_zclip_hook.cu": "2b8c9342ab64c8190919f7b5965400d3742420b7a6382ecd935ba222efbbbbc7",
    "second_opt.vos.data": "a726da43e24a35b48fdf0ccd615952ca605ca52f0c6637e44cca0f5e32d087e6",
    "second_opt.vos.ema_clip": "cf8b624899618bdac8d11febf18fcbd0c3b64115997abe8623f1871d576295e4",
    "second_opt.vos.eval_v4": "36fe29af9f9a7a6d3f1ec4cfdd194419e2c58afa7f883ab9536025393c82f2a5",
    "second_opt.vos.fp8_fused": "473ef23a08a92dfd283e25e7fdd23327cc998e55ede0bc13ea1edec8a56cd7c0",
    "second_opt.vos.fp8_linear": "62d0bc717ed9816eb407611b02f6510b62c5752de276769b799c6e9539f48f20",
    "second_opt.vos.fused_gn_gelu": "3c649da5dc5f26c9eb892fda175b0cfc19857149430ab26b45b5df3a9152d6ec",
    "second_opt.vos.gdn2": "805f27b0502f532444b45081a2bee753e537345e652db4fe05d315bc311429db",
    "second_opt.vos.gdn2_gluon_sm103": "97ea92e2cf04b317946231d68cf934917cc5f2d351330fd0415615fa7b0430c7",
    "second_opt.vos.gmoe.__init__": "0a9c09efac2c3fff1aa849e4ecc02a7abae7536dddd992d5653cbfb2a5590774",
    "second_opt.vos.gmoe.expert_ops": "65afac18ffcd40c8abd34f5e525ca10835dffcaad8ee664110ecee09f9fd2066",
    "second_opt.vos.gmoe.fused_router_sort": "2ab3020f77f8b1f650538a32d484f6d89c54c2125dac032c51e4912bea94dcb5",
    "second_opt.vos.gmoe.gluon_tcgen05_moe": "b13d67d8475b1023a8503a7a9bc7a5071fe10964c4dfc43a77de3918941b6d1b",
    "second_opt.vos.gmoe.layers": "60549c9aec1b3c9d596f2e39e07408e0fca6788d64cd8d8825cde66419ad9236",
    "second_opt.vos.gmoe.reference": "8b08b4bf136954c4cbfb76180bda9d9b46ea724a04bce9d9e6e86fadea2284b1",
    "second_opt.vos.gmoe.routing": "bffd4628c1df639ce3e40145c7e29bac34b8f6f140f521c8c490ff239300a059",
    "second_opt.vos.gmoe.topk_select": "de7ef308a0e880e9400a760d583f7f64673f39e8c8f5eb6e37d564812d9672b5",
    "second_opt.vos.gmoe.triton_fullf": "18ccd1ab0db3e76847767bd2df8d459560a83967cd9b3bf1e5ffb834da5c9808",
    "second_opt.vos.gmoe.triton_grouped": "c41e0d83cded40551abbaa3fa1c48fc93e84fb080623d18123fbf0aaded19061",
    "second_opt.vos.graft_harness": "937300869e703cf09c95dd1ffadead60c1480b22794862a9a41b208dfccbb195",
    "second_opt.vos.hier_rec_mem_triton": "dd4b644db7f49edfadfcb26c37cd16cfa78c92334d5a7d09ed3170be287d2261",
    "second_opt.vos.hyena_nd": "c2b06c4207eedc6d6b6574ca2ca0654cda1af5334066c7b122b15ecb65f3be87",
    "second_opt.vos.loss_kernels": "3865e4647f24f1b81238c57a4b6524be22ce45ba74552e8b7ce055c64d9b2122",
    "second_opt.vos.loss_kernels_q4": "161a1d31a7ac41dd48e95e9b45d98b0628b5e51e2d7115d4bcd086738fe82f8c",
    "second_opt.vos.loss_kernels_q4_gen20d": "21d88a576a6655e7c4bf8830f3a14107069f19d6c81e97e536b27ffb43ac732d",
    "second_opt.vos.metrics": "893647462c32b94a0fc8e55ba8d5dbb5d62fd49678229fc888fec94751d535c0",
    "second_opt.vos.model_soup": "1634d3248256a55e280384db74928a136432f36ec50a202f4ba0abe462c7d500",
    "second_opt.vos.models": "2b6c6e1c5b0dcc1c9b0b5d8ff082158a0c1e78cef88904b4db8ec1036bb485e9",
    "second_opt.vos.nvfp4_mlp": "2068b70661c192aafd4cb937de81373ba34e9eee4946611305e7fbeade537387",
    "second_opt.vos.nvfp4_mlp_gluon_sm103": "8a7eb3468aa3e3ecd9063433a09520bdb0d0d3fb33063bd945fe59daeec779df",
    "second_opt.vos.nvfp4_qkv": "c750a1d210541fded27513b547dfe3e832df456a020416fc03d75308ce54f251",
    "second_opt.vos.object_bank_v1": "7e9990943c0f488e36f5698ab2e8fb24542607c640f0021e4dcbf4d8a6e02b91",
    "second_opt.vos.phase6_hygiene": "a56b33cd798cf61de50ba2d9fd0a68ee36af33fca1a8e08d6d980f2a78a1ef95",
    "second_opt.vos.pre_mem_vis": "23dbe929125299573857def61c8faccc80b8dd1e0d956ad8a5e21451fe54f831",
    "second_opt.vos.regional_compile": "16b22719a57ec27445c17e0ad1b814befeb885013651fbc90bea14e836746c07",
    "second_opt.vos.self_kd": "8e1fc1654bee17feacf15d560e83774036bfab5df89a0c6d392d58f8ef298135",
    "second_opt.vos.sm103_speedups.__init__": "3f9bf1cd49a9096bac8b52642cc9af65a02e5d1b677115fc3e12eaf6d5577e12",
    "second_opt.vos.sm103_speedups.acv_q2_sm103": "445d37a701f416f8c5b1da0779a04eda464305b38927c9bef52829396332efd8",
    "second_opt.vos.sm103_speedups.alf_module": "50b359b63b9e2d5d6413478aac94e73d6f0cea7c05ee61a39301ca209a7ef079",
    "second_opt.vos.sm103_speedups.alf_slim_h4k4": "1e58fbab842ab9a9a40bd311c031c077481f7820ed732cb862c7d4d2366d4114",
    "second_opt.vos.sm103_speedups.alf_triton_sm103": "ee70b54509d57afaeadf67fa81416d3936bab392211383d5be333867517b5b16",
    "second_opt.vos.sm103_speedups.convnext_pw_mlp_resid_sm103": "544e56f67ef732d082c2464280f7bbede294b578200cc6cbb31a628ba78a1d7a",
    "second_opt.vos.sm103_speedups.fused_relu2_mxfp8": "3f0d9a5bd96702eb72376262ad9a074d04d437c5c2b15d567121f9d29522164e",
    "second_opt.vos.sm103_speedups.fused_resid_add_and_memset_sm103": "90ca15751997e8cb66657f8b86787ba286548c8758e1e88cf1764461ea33b230",
    "second_opt.vos.sm103_speedups.g11_kernel_opt_sm103": "6f11a3829fd88cd78b35d3788714f8c70ddcc322a1f61421e73a137dd192fa84",
    "second_opt.vos.sm103_speedups.g11_sdpa_bprop_sm103": "8c04a5525e96e9201fcd991b0a26c5fb23c2b4da6eebdbe06159f3a413d54809",
    "second_opt.vos.sm103_speedups.g12_hyena_prefft_gluon_sm103": "a1d7f31ed76a554700495e29dcdf1ae8d62c9646e1fb37ae8bfad1f5ba4e53f7",
    "second_opt.vos.sm103_speedups.g12_kernel_opt_sm103": "7f0fb01eab80c58157d6cff87c24a0226ab644b6d23e316cf726af70fe7c5c63",
    "second_opt.vos.sm103_speedups.g13_det_muon_zclip_sm103": "563b29a7070f7af9e81f90dd717a449d92c716a2cbaa131d58513d9917da63cf",
    "second_opt.vos.sm103_speedups.g13_gmoe_fc1_gluon_sm103": "ff900bac7a666cc7a04287180c5845594f5247e67b17a8a7fcbdd6dd203dd453",
    "second_opt.vos.sm103_speedups.g13_kernel_opt_sm103": "81d1fc4f6ec901284e351b7562aff94a57d9263e5ae85080615682af29ffad48",
    "second_opt.vos.sm103_speedups.g13_walnut_fast_stack_v1": "9b1c721c885cd44e189e8647e7a4b98695e176d1c7b5a38689bdfec159eb1e76",
    "second_opt.vos.sm103_speedups.g14_det_ddp_cpp_and_okls_sm103": "ce2dd1e1fe8413334de6c26379d3822a8aac91f2bb0940d0636984084f4dc8c1",
    "second_opt.vos.sm103_speedups.g14_gmoe_bwd_sm103": "6e074e7a6e732b1c01f8e1d717bbb07c9ee1b6dde27db71c7558a432937a6ad0",
    "second_opt.vos.sm103_speedups.g14_gmoe_wgrad_gather_v2_sm103": "dd1870ea62810ed1af01bbe5e7755f0e9922ba827fcf0b84757738fa25d1f993",
    "second_opt.vos.sm103_speedups.g14_opt_step_sm103": "210084a890f8cbecc6e63c9811ef8d3a1edfab186297fb1a133af1fcd576b454",
    "second_opt.vos.sm103_speedups.g16_muon_scratch_and_edm2_disk_archive": "a20f86730af106614d6d18a7d25b6236a81db8b3079a77754e1939188d4881fb",
    "second_opt.vos.sm103_speedups.g18_decoupled_zclip_sm103": "2aa3ebcf78bf0fe2e70e72034754f3cb3990f4f795b903e19677d5094b9fcd7f",
    "second_opt.vos.sm103_speedups.g5_elem_memcpy_fusions": "baafd2fb0d7adc8a01b0db917b3b4981b4d4daa8de98846f8c1f4c0e9da1a235",
    "second_opt.vos.sm103_speedups.g8_gmoe_gather_opt": "1ca4fa2cb7b25de5c021f6126717a851b73bb98ede360aa5cb76f80847df61ef",
    "second_opt.vos.sm103_speedups.g8_gn_sm103": "71e7066cbc1ca3e7c1aaa737c0bf71c130f7792baf7838d0b23cbe14a9972f02",
    "second_opt.vos.sm103_speedups.g8_rmsnorm_sm103": "41b01f542b495aff46808e081cb8e78355c370207d2f60fe98f3c6953e8d043a",
    "second_opt.vos.sm103_speedups.g8_trunk_bw_fusions": "1683f04de7f5d592ab10921d849d5293988d5c775c0c11b385c19da6f403579c",
    "second_opt.vos.sm103_speedups.g9_fused_rmsnorm_quant_sm103": "466a176b9965639f0228c67080e1a7dad91986e07d8edb963990e58c166d560f",
    "second_opt.vos.sm103_speedups.gen9_q1_v2_mxfp8_fast": "0acf2b701591c7189101e4dc62e96a01a509d6edceb7c8233b7d3b29afafb672",
    "second_opt.vos.sm103_speedups.gluon_mxfp8_s15c_sm103": "2dd836abb338c209ad4b85ec3f73c6654c8362551168eaabee08dac52618df76",
    "second_opt.vos.sm103_speedups.gluon_nvfp4_fp8_hpre_opt2": "31c42d91d6c14dc3bda9b681cd247684af78c760e1afa17460ec72a374ac8d76",
    "second_opt.vos.sm103_speedups.gluon_nvfp4_hyena_sm103": "77350cf7d3251550577b6799c22ac339610bbfba04b1817d7d0826c66cb01676",
    "second_opt.vos.sm103_speedups.gmoe_bf16_align128_bwd_dw": "0dd8b88bab4066f2cf1a2be6d929b570381a9b244a0ed8916ba4d7dc4dc108b2",
    "second_opt.vos.sm103_speedups.hyena_a_to_h_and_seam_fusions": "ab0abbd22327ccd46541d32f1c2542692a50de9d7f794cd56efea83be73a1d1a",
    "second_opt/vos/sm103_speedups/hyena_fft2d_cuda.cu": "246eb166d831308a35ac7a13acd1859d949615d8c3420d0696aa64f62eac4699",
    "second_opt.vos.sm103_speedups.hyena_nvsubq_sm103": "5424a44d516c58793aa4788c8e7a1f816cb6948b955a989480b2ed5d1287023d",
    "second_opt.vos.sm103_speedups.hyena_tc_fft64_shortconv_sm103": "1ee97aa6a84663d51ac3be6429017e5e6c28981d61415d96c0ef4f28979c6cf9",
    "second_opt.vos.sm103_speedups.ic2_fused_proto_margin_sm103": "df2c62a87b001371c0d98e8715a605949c511dc545abc878da202f99f4e13ef6",
    "second_opt.vos.sm103_speedups.ptx_barrier_scan": "58222785ca0fed86914d67ca42368bc58cc1461e98ed7cd1c11be83f0a41f61e",
    "second_opt.vos.sm103_speedups.query_mask_k2_sm103": "a4833af041591234b9284db0d396642d047c289eb36d249b5367bfddd20f3433",
    "second_opt.vos.sm103_speedups.stem_tma_dw3x3_gn_sm103": "e53e29723b5fbd427c2f2439215e2c6b08bc0adb3a8bd18d12f785cc672ef48d",
    "second_opt.vos.sprint_vos": "29c6390eae3e4401fcbd14b479cc52710c5dea2e8d9cbf5d7703a9c742995110",
    "second_opt.vos.synthetic_t16": "0580ca31b7a509cf3aff657247dab7260274e443b7aa9780585f985c7eb9a3ed",
    "second_opt.vos.train_vos": "4ba31f2d4ade94868dc66100ed34295836a2b7bfe5d5f5220ded28b9af01b731",
    "second_opt.vos.vos_aug_triton": "0d5a48cc2f27bd3d7d2dff442103ef4307075b3406954810ecf70cf80bb84a9b",
    "second_opt.vos.ws2_losses": "3ae0edc384ace1fa0f6f539ab1a5c2b68b747d9baeffdbb50d279961b270cac0",
    "second_opt.vos.yaad_ettt": "54ed21692914faaad016d5c5e5cd13c7e77496bb4ce17b2cbbdcfffafab7cafe",
})
UPSTREAM_PINS = MappingProxyType({_DEFAULT_PIN: _PR2I})


def _sources_by_name(root):
    return {k: root / (k if k.endswith(".cu") else k.replace(".", "/") + ".py") for k in _PR2I}


def verify_pr2i_upstream_hashes(pin=None, *, allow_live_repo=True):
    """Rehash every source, including unloaded modules, on every acquisition."""
    if type(allow_live_repo) is not bool:
        raise TypeError("allow_live_repo must be a bool")
    if pin not in (None, _DEFAULT_PIN, _COMMIT, _COMMIT[:7]):
        raise ValueError(f"unknown PR-2I pin {pin!r}")
    root = _source()
    if not allow_live_repo and root != _SRC.resolve():
        raise RuntimeError(f"live Walnut source disabled for {root}")
    paths = _sources_by_name(root)
    actual = {}
    for name, path in paths.items():
        if path.resolve() != path:
            raise RuntimeError(f"unexpected source link for {name} at {path}")
        actual[name] = g57.g55._check_digest(name, path, _PR2I[name])
    extra = {p for p in (root / "second_opt").rglob("*")
             if p.suffix in (".py", ".cu", ".so") or p.is_symlink()} - set(paths.values())
    if extra:
        raise RuntimeError(f"unpinned PR-2I source {min(extra)}")
    g57._origins(root)
    for name in (_BANK, "second_opt.vos.models", "second_opt.vos.train_vos", "second_opt.train"):
        importlib.import_module(name)
    g57._origins(root)
    return actual


def _bind(fn, **bindings):
    """Bind release-specific dependencies locally, including across DDP waits.

    Only used for functions that read these globals. The original provider
    modules, registries, locks, teardown callbacks and kernel objects are shared.
    """
    bound = FunctionType(fn.__code__, dict(fn.__globals__, **bindings), fn.__name__,
                         fn.__defaults__, fn.__closure__)
    bound.__kwdefaults__ = fn.__kwdefaults__
    return bound


def _verify(allow_live_repo=True):
    if (g57._VERSION, g58._VERSION, g60._VERSION) != ("v2", "v2", "v3"):
        raise RuntimeError("G61 requires G57 v2, G58 v2 and G60 v3")
    return verify_pr2i_upstream_hashes(allow_live_repo=allow_live_repo)


def strip_objbank_state_dict(state_dict, *, allow_live_repo=True):
    _verify(allow_live_repo)
    return sys.modules[_BANK].strip_objbank_state_dict(state_dict)


_SCALE_MIN = math.log(1.0)
_SCALE_MAX = math.log(32.0)


class _ScaleGradient(torch.autograd.Function):
    """Use the native sink, reduction order and strict clamp for the scale VJP.

    G58 reduces tile partials. PR-2K uses a single FP32 reduction. Recompute only the
    scale derivative from the same projected inputs and incoming gradient.
    The output and Q/K/V backward still use the two G58 kernels.
    """
    @staticmethod
    def forward(ctx, output, q, k, v, scale, valid):
        ctx.save_for_backward(q, k, v, scale, valid)
        return output

    @staticmethod
    def backward(ctx, dy):
        from second_opt.vos.object_bank_v1 import _safe_l2_norm_fp32
        q, k, v, scale, valid = ctx.saved_tensors
        with torch.autocast(q.device.type, enabled=False):
            q, k, v = (x.transpose(1, 2).float() for x in (q, k, v))
            sink = q.new_zeros(q.shape[0], q.shape[1], 1, q.shape[-1])
            keys = torch.cat((_safe_l2_norm_fp32(k), sink), 2)
            values = torch.cat((v, sink), 2)
            cosine = _safe_l2_norm_fp32(q) @ keys.transpose(-1, -2)
            gain = scale.clamp(_SCALE_MIN, _SCALE_MAX).exp()
            mask = torch.nn.functional.pad(valid, (0, 1), value=True)[:, None, None, :]
            logits = cosine * gain[None, :, None, None]
            prob = logits.masked_fill(~mask, -1e4).softmax(-1)
            grad = torch.where(valid.any(-1)[:, None, None, None], dy.transpose(1, 2), 0.)
            dp = grad @ values.transpose(-1, -2)
            dz = torch.ops.aten._softmax_backward_data.default(dp, prob, -1, torch.float32)
            ds = (dz.masked_fill(~mask, 0.) * cosine).sum((0, 2, 3)) * gain
            ds = torch.where((scale > _SCALE_MIN) & (scale < _SCALE_MAX), ds, 0.)
        return dy, None, None, None, ds, None


def _cosine(q, k, v, scale, valid):
    out = g58._cosine(q, k, v, scale.detach().clamp(_SCALE_MIN, _SCALE_MAX), valid)
    if torch.is_grad_enabled() and scale.requires_grad:
        return _ScaleGradient.apply(out, q, k, v, scale, valid)
    return out


_read = _bind(g58._cross_attend_bank, _cosine=_cosine)
_install_cosine = _bind(g58.install_pr2h_native_cosine_attn,
                        verify_pr2h_native_cosine_attn=_verify, _cross_attend_bank=_read)
_install_f4 = _bind(g60.install_f4_smallobj_writer_aux, _verify=_verify)


def install_pr2i_native_cosine_attn(model, *, allow_live_repo=True):
    """Lease the existing per-head parameter and the instance-local G58 readout."""
    return _install_cosine(model, allow_live_repo=allow_live_repo)


def install_pr2i_f4_smallobj_writer_aux(model, *, weight=.04, min_area_frac=1e-4,
                                       max_weight_ratio=10., allow_live_repo=True):
    return _install_f4(model, weight=weight, min_area_frac=min_area_frac,
                       max_weight_ratio=max_weight_ratio, allow_live_repo=allow_live_repo)


def _pr2k_positives(g51, s, pos, recent, long_ok, quality, gap):
    if s.recent_valid.size(1):
        for x, value in ((s.recent_protos, pos), (s.recent_qual, quality.float()),
                         (s.recent_step, s.global_frame_step), (s.recent_valid, recent)):
            shifted = torch.cat((x[:, 1:], value[:, None]), 1)
            x.copy_(torch.where(recent.view(-1, *([1] * (x.ndim - 1))), shifted, x))
    live = s.long_valid
    if not live.size(1):
        return
    last = s.long_step.masked_fill(~live, torch.iinfo(torch.int64).min).amax(1)
    gap_ok = ~live.any(1) | (s.global_frame_step - last >= gap)
    sim = g51._sim(s.long_protos, pos).masked_fill(~live, -torch.inf).amax(1)
    novelty = 1. - torch.where(live.any(1), sim, 0.).double()
    gram = torch.stack([x @ x.T for x in s.long_protos]).clamp(-1., 1.)
    gram.diagonal(dim1=1, dim2=2).fill_(-1.)
    utility = s.long_qual * (1. - gram.amax(2)).clamp_min(.05)
    slot = g51._target(live, utility)
    better = ~live.all(1) | (quality * novelty.clamp_min(.05) > g51._select(utility, slot).double())
    put = g51._mask(live, slot, long_ok & gap_ok & (novelty >= .06) & better)
    g51._write(s.long_protos, put, pos)
    g51._write(s.long_step, put, s.global_frame_step)
    g51._write(s.long_qual, put, quality.float())
    live.logical_or_(put)


def _pr2k_pos_part_ema(g51, bank, s, pool_i, z_i, gate_i, q_i, rate):
    for b in range(pool_i.size(0)):
        anchor = s.immutable_part_protos[b]
        x = z_i[b]
        weights = pool_i[b, :, None] * (6. * (x @ anchor.T)).softmax(-1)
        mass = weights.sum(0)
        cand = torch.cat([col[None] @ x for col in weights.unbind(1)])
        cand = bank._safe_l2_norm_fp32(cand)
        keep = s.part_valid[b] & (mass.double() > .05) & (g51._dot(cand, anchor).double() >= .70)
        old = s.slow_part_protos[b]
        a = rate * q_i[b]
        blend = bank._safe_l2_norm_fp32((1. - a).float() * old + a.float() * cand)
        old.copy_(torch.where((gate_i[b] & keep)[:, None], blend, old))


def _pr2k_temporal(g51, bank, s, prob, hard, fg_px, tokens, z_enc, score, occ, iou, adm, eligible,
                   h, w, gap, ttl, decay, caps, obs, min_area, recent_q, long_q,
                   enable_part_ema, part_ema_rate):
    b, n, _ = prob.shape
    v11 = hard is not None
    fg_mass = g51._mass(prob)
    if v11:
        support = (fg_px >= min_area) & (g51._mass(hard) >= .25) & (fg_mass >= .25)
        pool = torch.where(support[..., None], prob * (hard > 0).float(), prob)
    else:
        support = (fg_px >= min_area) & (fg_mass.double() > 1e-3)
        pool = prob
    enabled = support & (g51._mass(pool).double() > 1e-3)
    raw = g51._project(pool, tokens)
    valid_pos = bank._valid_descriptor(raw)
    has_fg_support = support & (~enabled | valid_pos)
    pos = torch.where((enabled & valid_pos)[..., None], bank._safe_l2_norm_fp32(raw), 0.)
    has_prompt = s.prompt_valid[:, 0]
    prompt_sim = g51._dot(s.prompt_proto.expand(-1, n, -1).reshape(b * n, -1),
                          pos.reshape(b * n, -1)).view(b, n)
    peak = torch.where(has_prompt[:, None], prompt_sim, -torch.inf)
    if s.part_valid.size(1):
        part = torch.stack([g51._sim(s.immutable_part_protos, p) for p in pos.unbind(1)], 1)
        peak = torch.maximum(peak, part.masked_fill(~s.part_valid[:, None], -torch.inf).amax(2))
        has_anchor = has_prompt | s.part_valid.any(1)
    else:
        has_anchor = has_prompt
    s_anc = torch.where((enabled & valid_pos) & has_anchor[:, None], peak.double(), -1.)
    o, u, a = occ.double(), iou.double(), adm.double()
    quality = .40 * o + .35 * u + .25 * a
    if v11:
        recent = (eligible & has_fg_support & (o >= .55) & (u >= .40) & (a >= .35)
                  & (quality >= recent_q) & (s_anc >= .30))
        long_ok = recent & (o >= .70) & (u >= .55) & (a >= .50) & (quality >= long_q) & (s_anc >= .42)
    else:
        recent = eligible & has_fg_support & (o >= .48) & (quality >= recent_q) & (s_anc >= .30)
        long_ok = recent & (o >= .58) & (quality >= long_q) & (s_anc >= .42)
    protect = recent | (eligible & has_fg_support & (o >= .55) & (s_anc >= .45))
    visible = ((fg_px >= min_area) & (o >= .50)) | recent
    drm = s.mode in g51._DRM
    mining = drm and s.prov_neg_valid.size(1) > 0
    if mining:
        if v11:
            shape = (b * n, h, w)
            bg = g51._halo(hard.view(shape), prob.view(shape), score.reshape(shape)).view_as(prob)
        else:
            bg = (1. - prob) * (score > .30) * score.relu()
        mass = g51._mass(bg)
        raw_neg = g51._project(bg, tokens)
        neg = bank._safe_l2_norm_fp32(raw_neg)
        mine = eligible & (mass.double() > .01) & bank._valid_descriptor(raw_neg)
        if v11:
            mine &= has_fg_support & (o >= .60)
        axes = [torch.linspace(-1., 1., size, device=prob.device, dtype=torch.float32) for size in (h, w)]
        grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).view(-1, 2)
        center = g51._divide_rows(g51._project(bg, grid), torch.where(mine, mass, 1.))
        anchors = torch.cat((s.prompt_proto, s.immutable_part_protos), 1)
        valid = torch.cat((s.prompt_valid, s.part_valid), 1)
    do_part_ema = (bool(enable_part_ema) and part_ema_rate > 0. and z_enc is not None
                   and s.part_valid.size(1) > 0)
    if do_part_ema:
        part_gate = long_ok & (quality >= .70) & (fg_mass.double() > .25) & s.part_valid.any(1)[:, None]
    for i in range(n):
        s.global_frame_step.add_(1)
        if drm:
            g51._age_and_cancel(s, pos[:, i], recent[:, i], ttl, decay, caps[2])
        el_i = eligible[:, i]
        s.absence_streak.copy_(torch.where(el_i, torch.where(visible[:, i], 0, s.absence_streak + 1),
                                           s.absence_streak))
        s.occ_streak.copy_(torch.where(el_i, s.absence_streak, s.occ_streak))
        s.steps_since_trusted_write.copy_(torch.where(
            el_i, torch.where(recent[:, i], 0, s.steps_since_trusted_write + 1),
            s.steps_since_trusted_write))
        _pr2k_positives(g51, s, pos[:, i], recent[:, i], long_ok[:, i], quality[:, i], gap)
        if do_part_ema:
            _pr2k_pos_part_ema(g51, bank, s, pool[:, i], z_enc[:, i], part_gate[:, i],
                               quality[:, i], part_ema_rate)
        if mining:
            g51._mine(s, neg[:, i], center[:, i], mine[:, i], pos[:, i], protect[:, i],
                      anchors, valid, caps, obs)


def _pr2k_writer(original, bank):
    g51 = g57._providers()[0]
    native = _native_bank_member(g51, bank, "update_object_bank_post_chunk")

    @torch.no_grad()
    @wraps(native)
    def write(
        *, replay=False, mode, incoming_state, mid_out, dec_out, mask_logits, occ_logits,
        pred_iou=None, d_bank=128, num_parts=4, recent_slots=6, long_slots=8, prov_neg_slots=6,
        drm_slots=8, part_ema_rate=.03, min_confirm_obs=None, prov_neg_ttl=12,
        max_anchor_sim_cap=.80, max_pos_sim_cap=.78, cancel_reacq_sim=.72, drm_decay=None,
        min_long_gap=4, objbank_update_last_n=None, objbank_v11_gates=False,
        min_fg_area_px=4, enable_pos_bank_part_ema=False,
        recent_q_thresh=None, long_q_thresh=None,
    ):
        norm_mode = bank.normalize_objbank_mode(mode)
        if norm_mode == "writer_aux_only":
            return None
        if replay or norm_mode == "none":
            return bank.clone_detached_tree(incoming_state) if incoming_state is not None else None
        if mask_logits.ndim != 5:
            raise ValueError(f"Expected 5D mask_logits, got shape={tuple(mask_logits.shape)}")
        b, t, k, height, width = mask_logits.shape
        n = t - 1 if objbank_update_last_n is None else objbank_update_last_n
        if not isinstance(n, int) or not 0 <= n < t:
            raise ValueError(f"objbank_update_last_n={n} must exclude prompt slot zero (T={t})")
        rows = b * k
        old = incoming_state
        if old is not None and (old.mode != norm_mode or old.prompt_proto.size(0) != rows):
            raise ValueError("Object-bank mode or batch geometry changed within episode")
        s = (bank.clone_detached_tree(old) if old is not None and old.initialized
             else bank.make_empty_object_bank_state(
                 rows, mode=norm_mode, device=mask_logits.device, d_bank=d_bank, num_parts=num_parts,
                 recent_slots=recent_slots, long_slots=long_slots,
                 prov_neg_slots=prov_neg_slots, drm_slots=drm_slots, initialized=True))
        if s.absence_streak is None:
            s.absence_streak = s.occ_streak.detach().clone()
        if s.steps_since_trusted_write is None:
            s.steps_since_trusted_write = torch.zeros_like(s.occ_streak)
        decoder, parts = norm_mode == "decoder_compic2", norm_mode == "prompt_parts"
        out = dec_out if decoder else mid_out
        if out is None or (decoder and "writer_tok" not in out):
            return s
        v11 = bool(objbank_v11_gates)
        eff_anchor, eff_pos = bank.resolve_drm_similarity_caps(
            objbank_v11_gates=v11, max_anchor_sim_cap=max_anchor_sim_cap,
            max_pos_sim_cap=max_pos_sim_cap, cancel_reacq_sim=cancel_reacq_sim)
        caps = (eff_anchor, eff_pos, eff_pos)
        decay = (.90 if v11 else .96) if drm_decay is None else float(drm_decay)
        obs = (3 if v11 else 2) if min_confirm_obs is None else int(min_confirm_obs)

        def frames(x):
            x = x.detach().float()
            if x.ndim == 3 and x.shape[1:] == (t, k):
                x = x.transpose(1, 2)
            return x.contiguous().view(rows, t)

        with torch.autocast(device_type=mask_logits.device.type, enabled=False):
            g51._seed(s, out, decoder, old is not None, caps)
            if not n or not rows:
                return s
            if decoder or parts:
                s.global_frame_step.add_(n)
            if parts and (part_ema_rate <= 0. or not s.part_valid.size(1)):
                return s
            z = out["z_enc" if parts else "writer_tok"].detach()[:, -n:].float()
            h, w, d = z.shape[2:]
            z = z.reshape(rows, n, h * w, d)
            mask = mask_logits.detach()[:, -n:].float().transpose(1, 2).reshape(rows * n, height, width)
            ok = torch.isfinite(mask).flatten(1).all(1)
            logits = frames(occ_logits)
            eligible = torch.isfinite(logits)
            eligible[:, -n:] &= ok.view(rows, n)
            occ = torch.where(eligible, logits, 0.).clamp(-20., 20.).sigmoid()[:, -n:]
            iou = occ if pred_iou is None else frames(pred_iou)[:, -n:]
            eligible = eligible[:, -n:] & torch.isfinite(iou)
            iou = iou.clamp(0., 1.)
            if "admit_prob" in out:
                eligible &= torch.isfinite(out["admit_prob"].detach().reshape(rows, t)[:, -n:])
            p = torch.nn.functional.interpolate(
                mask.sigmoid()[:, None], (h, w), mode="area").reshape(rows, n, h * w)
            if parts:
                g51._parts(s, p, z, eligible, .5 * occ.double() + .5 * iou.double(), part_ema_rate)
            else:
                score = out["s_pos_map"].detach()[:, -n:].float().reshape(rows, n, h * w)
                if decoder:
                    g51._decoder(s, p, z, score, eligible, decay, eff_anchor)
                else:
                    fg_bin = mask > 0.
                    fg_px = fg_bin.sum(dim=(-2, -1)).view(rows, n)
                    hard = (torch.nn.functional.interpolate(
                        fg_bin.float()[:, None], (h, w), mode="area").reshape(rows, n, h * w)
                        if v11 else None)
                    adm = out["admit_prob"].detach().float().reshape(rows, t)[:, -n:]
                    z_enc = out.get("z_enc")
                    if isinstance(z_enc, torch.Tensor):
                        z_enc = z_enc.detach()[:, -n:].float().reshape(rows, n, h * w, d)
                    else:
                        z_enc = None
                    _pr2k_temporal(
                        g51, bank, s, p, hard, fg_px, z, z_enc, score, occ, iou, adm, eligible,
                        h, w, int(min_long_gap), int(prov_neg_ttl), decay, caps, obs,
                        max(1, int(min_fg_area_px)),
                        .42 if recent_q_thresh is None else float(recent_q_thresh),
                        .50 if long_q_thresh is None else float(long_q_thresh),
                        enable_pos_bank_part_ema, float(part_ema_rate))
        return s

    return write


_install = _bind(g57.install_pr2h_production_stack, _DEFAULT_PIN=_DEFAULT_PIN,
                 verify_walnut_upstream_hashes=verify_pr2i_upstream_hashes,
                 _h_writer=_pr2k_writer)


def _cuda_fresh(attn, native):
    async_check = g57._cuda_fresh(attn, native)

    @wraps(native)
    def check(t, *, enforce_compile_runtime=False, require_digest=True):
        # I-14 has two distinct contracts. Only the digest-bearing path
        # can use G57's eager CUDA comparison. Its other fallbacks pass
        # through to the native default (require_digest=True).
        if not require_digest or not getattr(t, "_kv_has_digest", True):
            return native(t, enforce_compile_runtime=enforce_compile_runtime, require_digest=require_digest)
        return async_check(t, enforce_compile_runtime=enforce_compile_runtime)

    return check


# Keep G57's thread-local activation and refcounted restoration, with
# private ownership of the PR-2I hook. Never replace the mask guard.
_kv_scope = contextmanager(_bind(g57._kv_scope.__wrapped__, _cuda_fresh=_cuda_fresh, _KV_USERS=0))


class _Capture(g57._Capture):
    __call__ = _bind(g57._Capture.__call__, _kv_scope=_kv_scope)
    teacher_chunk = _bind(g57._Capture.teacher_chunk, _kv_scope=_kv_scope)


_bridge = _bind(g57.build_pr2h_stage3_bridge, _Capture=_Capture,
                verify_walnut_upstream_hashes=verify_pr2i_upstream_hashes)


def build_pr2i_stage3_bridge(teacher, student, *, writer_aux_weight=.10, fast=True,
                             fused_writer=None, allow_live_repo=True):
    _verify(allow_live_repo)
    lease = _bridge(teacher, student, writer_aux_weight=writer_aux_weight, fast=fast,
                    fused_writer=fused_writer, allow_live_repo=allow_live_repo, pin=_DEFAULT_PIN)
    lease.uninstall = lease.restore = lease.close
    return lease


class _Lease:
    def __init__(self, base, options, cosine, f4):
        self.base, self.cosine, self.f4 = base, cosine, f4
        self.report = dict(base.report, **options)
        self.report.update(wave=_WAVE, version=_VERSION)

    @property
    def active(self):
        return self.base.active and all(live is None or live.active for live in (self.cosine, self.f4))

    def close(self):
        self.base.close()

    restore = uninstall = close

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _native_bank_member(g51, owner, name):
    # Use the first saved original, as in G57._native_forward. Three-field
    # ledger entries only track the active replacement.
    g35 = g51.g35
    for ledger in (g35.g32.base._patches, g35.g32._patches, g35._patches, g51.g36._patches):
        for entry in ledger:
            if len(entry) == 4 and entry[0] is owner and entry[1] == name:
                return entry[2]
    return getattr(owner, name)


def install_pr2i_production_stack(model, optimizer=None, *, mode="train_t16", enable_bank=None,
                                  enable_g46=True, enable_g24a1=False, enable_cosine=False,
                                  enable_f4_smallobj_aux=False, f4_weight=.04, allow_live_repo=True):
    """Lease G57 with native PR-2I bank reads and optional G58 and G60 hooks."""
    if type(enable_cosine) is not bool or type(enable_f4_smallobj_aux) is not bool:
        raise TypeError("optional enable flags must be bool")
    if enable_cosine and (mode != "train_t16" or enable_bank is False):
        raise ValueError("cosine attention requires a banked train_t16 model")
    _verify(allow_live_repo)
    g51, _, _, _ = g57._providers()
    bank = g51.bank
    options = dict(enable_cosine=enable_cosine, enable_f4_smallobj_aux=enable_f4_smallobj_aux,
                   f4_weight=float(f4_weight))
    with g51._LOCK, ExitStack() as setup:
        state = g57.g55._TRAINING
        if state is not None and state.get("g61") != options:
            raise RuntimeError("close the current stack before switching G61 options")
        # Preserve I-03 prototype masking and I-08 frame weights even when
        # borrowing a provider that already patched these slots.
        native = [(owner, key, _native_bank_member(g51, owner, key)) for owner, key in (
            (bank, "compute_finite_spherical_margin"),
            (bank, "compute_objbank_writer_aux_loss"),
            (bank.RevisedTBank1MidBranch, "forward"),
            (bank.DecoderCompIC2Branch, "forward"),
        )]
        base = setup.enter_context(_install(
            model, optimizer, mode=mode, enable_bank=enable_bank, enable_g46=enable_g46,
            enable_g24a1=enable_g24a1, allow_live_repo=allow_live_repo, pin=_DEFAULT_PIN))
        if state is None:
            state = g57.g55._TRAINING
            hooks = state["stack"]
            if base.report["enable_bank"]:
                for owner, key, fn in native:
                    g51._override(hooks, owner, key, fn)
            cosine = hooks.enter_context(install_pr2i_native_cosine_attn(
                model, allow_live_repo=allow_live_repo)) if enable_cosine else None
            f4 = hooks.enter_context(install_pr2i_f4_smallobj_writer_aux(
                model, weight=f4_weight, allow_live_repo=allow_live_repo)) if enable_f4_smallobj_aux else None
            state.update(g61=options, cosine=cosine, f4=f4)
        lease = _Lease(base, options, state["cosine"], state["f4"])
        if not lease.active:
            raise RuntimeError("inactive G61 provider")
        setup.pop_all()
        return lease


def pr2i_production_status():
    state = g57.g55._TRAINING
    if state is None or "g61" not in state:
        return dict(installed=False, active=False, refs=0)
    report = dict(g57.pr2h_production_status(), **state["g61"])
    report.update(wave=_WAVE, version=_VERSION)
    report["active"] &= all(state[k] is None or state[k].active for k in ("cosine", "f4"))
    return report


# Evidence generation only. Reuse the frozen G57 optimizer loop and G54
# objective. Each worker owns one model, one optimizer and one CUDA context.
_GUARD, _ORDERS = g57._GUARD, g57._ORDERS
_WARMUP = _ITERS = 4
_SOUP = _CACHE / "soup7_b1_b5_a1b4k_b7a.pt"
_CASES = {
    "W4_v371": ("train_t16", "writer_aux_only"),
    "C4_v371": ("train_t16", "a1b_pos_bank"),
    "train_t24_a0": ("train_long_horizon", "a0_control"),
    "stage3_soup7": ("stage3_live_kd", "soup7_ema"),
}
_SPECS = {"W4_v371": "w4_4k_v371_writer_aux_only_s1414.json",
          "C4_v371": "c4_4k_v371_cosine_bank_s1414.json"}
_PINS = dict(g57="913591bea927c25ec766c1eec5edb4f7b6b59f7db3feb0325dc54663273dfbea",
             g58="c0f1d7cc8bb5f9bb703295625b935252ebeb60593cbd954c18a9efae2bbdad86",
             g60="0003262e95ed66a48f305df8404d78919c01b7301c5e151e94a0ef4403020423",
             W4_v371="c17cb3ea1f86b773421c290704cc0a4bec1839c37eef8074467bd4647c7f5d47",
             C4_v371="99e5dbc52b3a8ab92597b467bfeffaf938d3e5a5edf95ac22411f261a5ba5923",
             soup7="ac89f45e6cf2e3b3c8dece66c38bdd1629b6dffc3a226791e58ce6ac193cda5a",
             harness="723c3b1932fd849d4b36fe48043794bc88cb8a729581c3ee39494e63c43b9004",
             evaluator="5770aa780eaa3d3cb1e9efdd30f77078660c4b641cfb8a926ad8e0192905903c",
             **g57._LAB_SHA)
_ARMS = {"a0_control": "none", "writer_aux_only": "writer_aux_only", "a1b_g58_cosine": "pos_bank"}


def _paths():
    root = _source()
    paths = g57._paths()
    paths.update(module=_MODULE, tests=_TESTS, g57=g57._MODULE, g58=g58._MODULE, g60=g60._MODULE,
                 legacy_fixture=g57._TESTS, soup7=_SOUP)
    paths.update(_sources_by_name(root))
    for key in ("data", "self_kd", "model_soup", "object_bank_v1"):
        paths[key] = paths["second_opt.vos." + key]
    paths.update({p.stem: p for p in (root.parent / "tests").glob("test_pr2i_*.py")})
    paths.update({k: root.parent / "results_vos/specs_24h" / v for k, v in _SPECS.items()})
    for sub in ("specs", "specs_24h"):
        for path in (root.parent / "results_vos" / sub).glob("*.json"):
            paths[sub + "/" + path.name] = path
    return paths


def files_sha256():
    _verify()
    return {key: _sha(path) for key, path in _paths().items()}


def _sources():
    if _source() != _SIM / "src" or _MODULE.stat().st_mtime_ns >= _TESTS.stat().st_mtime_ns:
        raise RuntimeError("require the PR-2I simulation and tests newer than the module")
    hashes = files_sha256()
    for key, expected in _PINS.items():
        if hashes[key] != expected:
            raise RuntimeError(f"{key} expected SHA-256 {expected}, got {hashes[key]}")
    for key, path in _paths().items():
        if path.is_relative_to(_SIM):
            g57.g55._check_digest(key, _SRC.parent / path.relative_to(_SIM), hashes[key])
    return hashes


def _recipe(case):
    if case == "train_t24_a0":
        g51 = g57._providers()[0]
        with patch.object(g51, "_SRC", _source()):
            return g51._spec("a0_control")
    spec = json.loads((_source().parent / "results_vos/specs_24h" / _SPECS[case]).read_text())
    run, = spec["runs"]
    cfg = {**spec["defaults"], **run}
    flags = cfg["extra_args"]
    for i, flag in enumerate(flags):
        if flag.startswith("--"):
            value = flags[i+1] if i+1 < len(flags) and not flags[i+1].startswith("--") else True
            cfg[flag[2:].replace("-", "_")] = value
    cosine = case == "C4_v371"
    opts = cfg["model_kwargs"]
    if (opts["objbank_mode"] != cfg["objbank_mode"] or cfg["objbank_mode"] !=
            ("pos_bank" if cosine else "writer_aux_only") or opts["objbank_v11_gates"] != cosine
            or opts.get("objbank_cosine_attn", False) != cosine or cfg.get("objbank_cosine_attn", False) != cosine
            or (cfg["seed"], cfg["micro_batch_size"], cfg["grad_accum"]) != (1414, 2, 2)
            or not cfg["compile_conv_heads"] or not cfg["walnut_fast_stack_v1"]
            or "1024:16:" not in cfg["prog_res_stages"] or float(cfg["objbank_writer_aux_weight"]) != .10):
        raise RuntimeError(f"unexpected v371 recipe {case}")
    return cfg


def _digest_parameters(mid):
    digest = hashlib.sha256()
    for name in ("encoder_proj.weight", "part_seed_queries", "part_assign_temp", "writer_proj.weight",
                 "admission_fc1.weight", "admission_fc1.bias", "admission_fc2.weight", "admission_fc2.bias"):
        digest.update(mid.get_parameter(name).detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _scale_parity(mid):
    """Compare on the same trained weights, bank, queries and output cotangent."""
    ref = type(mid)._safe_sink_cross_attention
    scale = mid.read_attn_log_scale
    rows = []
    with torch.random.fork_rng(devices=[scale.device]):
        torch.manual_seed(6101)
        for count in (5, 19):
            q = torch.randn(2, 65536, 128, device=scale.device)
            k = torch.randn(2, count, 128, device=scale.device)
            roles = torch.randn_like(k)
            valid = torch.rand(2, count, device=k.device) > .25
            dy = torch.randn_like(q) / q.numel()**.5

            def check(fn):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = fn(mid, q, k, roles, valid)
                return torch.autograd.grad(y, scale, dy)[0]

            native, fused = check(ref), check(_read)
            if not torch.equal(native, fused) or not (native.norm() > 0):
                raise RuntimeError(f"scale VJP mismatch for {count} slots: {native}, {fused}")
            rows.append(dict(slots=count, native=native.tolist(), g61=fused.tolist(),
                             max_abs=(native-fused).abs().max().item()))
    return rows


def _tensor_digest(items):
    digest = hashlib.sha256()
    for name, value in items:
        digest.update(f"{name} {tuple(value.shape)} {value.dtype}\n".encode())
        cpu = value.detach().to(device="cpu", memory_format=torch.contiguous_format)
        digest.update(cpu.reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def _training(case, fast):
    mode, arm = _CASES[case]
    cosine = case == "C4_v371"
    g51 = g57._providers()[0]
    cfg = _recipe(case)
    evidence = {}
    mids = []

    def install(model, optimizer, **kw):
        return install_pr2i_production_stack(model, optimizer, enable_cosine=cosine, **kw)

    def step(h, probe, model, opt, crit, cfg, device):
        # Hash the actual parameters and CUDA-resident clips before warmup.
        # Matching seeds alone would miss changed initialization or RNG draws.
        evidence["model_init_sha256"] = _tensor_digest(model.named_parameters())
        clips = h.clips

        def inputs(*args):
            streams = clips(*args)
            evidence["clips_sha256"] = _tensor_digest(
                (f"{i}/{j}/{k}", tensor) for i, stream in enumerate(streams)
                for j, clip in enumerate(stream) for k, tensor in enumerate(clip))
            return streams

        h.clips = inputs
        mid = model.mid_corr_block.objbank_mid
        if mid is not None:
            evidence["shared_init_sha256"] = _digest_parameters(mid)
            if mid.objbank_cosine_attn != cosine:
                raise RuntimeError("wrong cosine dispatch")
        if cosine:
            if (getattr(mid, g58._SLOT).__func__ is _read) != fast:
                raise RuntimeError("wrong G58 lease")
            mids.append(mid)
            evidence["initial_read_attn_log_scale"] = mid.read_attn_log_scale.tolist()
        return g57._make_step(h, probe, model, opt, crit, cfg, device)

    replay = _bind(g57._training, _WORK=_WORK, _make_step=step,
                   verify_walnut_upstream_hashes=verify_pr2i_upstream_hashes,
                   install_pr2h_production_stack=install, pr2h_production_status=pr2i_production_status)
    with patch.object(g51, "_spec", lambda _: cfg):
        row = replay(mode, arm, fast)
    row["g61"] = row.pop("g57")
    row.update(evidence, objbank_cosine_attn=cosine, g58_active=cosine and fast,
               spec=_SPECS.get(case, g51._SPECS["a0_control"]))
    if cosine:
        mid, = mids
        scale = mid.read_attn_log_scale
        row.update(read_attn_log_scale=scale.tolist(), d_log_scale_norm=scale.grad.norm().item())
        with ExitStack() as scope:
            if fast:
                scope.enter_context(install_pr2i_native_cosine_attn(mid))
            row["causal"] = g58._causality(mid)
            if fast:
                row["scale_parity"] = _scale_parity(mid)
            row["device_ptx"] = g58._device_ptx()
    return row


def _teacher(architecture, device):
    from second_opt.vos import models, self_kd
    self_kd.validate_cleanroom_teacher_source(_SOUP)
    ckpt = torch.load(_SOUP, map_location="cpu", weights_only=True, mmap=True)
    self_kd.validate_cleanroom_teacher_source(_SOUP, ckpt)
    state = self_kd._strip_state_dict_prefixes(ckpt["ema_state_dict"])
    cfg = ckpt["model_config"]
    if (len(state) != 366 or ckpt["rgb_norm"] != "minus1_1" or ckpt["router_rev"] != "g5_bitexact_v2"
            or cfg.get("causal_temporal") or cfg.get("objbank_mode", "none") != "none"):
        raise RuntimeError("unexpected Soup7 checkpoint")
    opts = {k: v for k, v in cfg.items() if k in models.VOSModelConfig.__dataclass_fields__ and k != "preset_name"}
    for key in ("layer_pattern", "gmoe_layer_indices"):
        opts[key] = tuple(opts[key])
    opts.update(hyena_backend="triton", grad_checkpoint=False)
    teacher = models.build_vos_model(ckpt["model_preset"], **opts)
    teacher.load_state_dict(state, strict=True)
    return teacher.to(device).eval().requires_grad_(False)


def _distillation(fast):
    g52 = g57._providers()[1]
    # G57's "soup7" case creates a synthetic writer teacher. Supply the
    # real, already bank-free EMA and skip that synthetic conversion.
    replay = _bind(g57._distillation, build_pr2h_stage3_bridge=build_pr2i_stage3_bridge)
    with patch.object(g52, "build_teacher", _teacher):
        row = replay("soup7_ema", fast)
    row.update(teacher_sha256=_PINS["soup7"], teacher_tensors=366, teacher_state="ema_state_dict")
    return row


def _worker(case, variant):
    from torch._dynamo.utils import counters, graph_break_reasons
    hashes = _sources()
    gpu = g58._gpu()
    counters.clear()
    graph_break_reasons.clear()
    mode, arm = _CASES[case]
    fast = variant == "production"
    with patch.object(g58, "_WORK", _WORK):
        row = _distillation(fast) if mode == "stage3_live_kd" else _training(case, fast)
    row.update(case=case, variant=variant, entrypoint=mode, arm=arm, warmup=_WARMUP, iters=_ITERS,
               gpu=gpu, source=str(_source()), source_digest=g57._providers()[0]._digest(hashes),
               graph_breaks=max(len(graph_break_reasons), sum(counters["graph_break"].values())),
               unique_graphs=counters["stats"]["unique_graphs"])
    if _sources() != hashes:
        raise RuntimeError("replay inputs changed during execution")
    print("G61_RESULT", json.dumps(row, allow_nan=False), flush=True)


_FIXTURE = _WORK / "spec_fixture"
_MISSING = {
    "test_v269_specs": "/second/scripts/run_vos_study.py",
    "test_pr2g_matched_4k_v294_screen_specs_parity": "Fork directory does not exist",
    "test_pr2i_spin2_i01_clip_regex_114_specs_lineage_keys_depth_and_manifest_provenance":
        "Expected full spec corpus",
}


def _prepare():
    _verify()
    # The release archive contains fewer specs than the upstream test's
    # minimum. Exercise the same validator on all original specs, the five
    # v371 recipes and the constituent runs of the multi-run studies.
    tests = _FIXTURE / "tests"
    specs = _FIXTURE / "results_vos/specs"
    for path in (tests, specs):
        path.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(_SIM / "tests/test_pr2i_src_fixes.py", tests / "test_pr2i_src_fixes.py")
    corpus = {}
    for sub in ("specs", "specs_24h"):
        for path in sorted((_SIM / "results_vos" / sub).glob("*.json")):
            corpus[path.name] = path.read_bytes()
            recipe = json.loads(corpus[path.name])
            runs = recipe.get("runs", [])
            if len(runs) > 1:
                for i, run in enumerate(runs):
                    name = f"{path.stem}_run{i}.json"
                    corpus[name] = json.dumps(dict(recipe, runs=[run]), sort_keys=True).encode()
    for name, data in corpus.items():
        (specs / name).write_bytes(data)
    if set(corpus) != {p.name for p in specs.glob("*.json")}:
        raise RuntimeError("unexpected files in spec fixture")
    return dict(release_specs=len(list((_SIM / "results_vos/specs").glob("*.json"))),
                fixture_specs=len(corpus), fixture_sha256=g57._providers()[0]._digest(
                    {k: hashlib.sha256(v).hexdigest() for k, v in corpus.items()}))


def _run(label, args, *, gpu=False, tree=None, allowed=()):
    tree = tree or _SIM / "src"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (tree, tree.parent, _REPO, _TESTS.parent))))
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    path = _WORK / (label + ".log")
    with path.open("w") as log:
        rc = subprocess.call([sys.executable, "-B", *args], cwd=_WORK, env=env,
                             stdout=log, stderr=subprocess.STDOUT)
    out = path.read_text()
    if not rc and "--worker" in args:
        line, = [s for s in out.splitlines() if s.startswith("G61_RESULT ")]
        return json.loads(line.removeprefix("G61_RESULT "))
    counts = re.search(r"^((?:\d+ failed, )?\d+ passed)(?:, \d+ warnings?)? in ", out, re.M)
    failed = re.findall(r"^FAILED .*?::(\w+)", out, re.M)
    if (counts and ((not rc and not failed) or
                    (rc == 1 and failed and set(failed) <= set(allowed)
                     and all(_MISSING[k] in out for k in failed)
                     and counts[1].startswith(f"{len(failed)} failed,")))):
        print(label, counts[1], flush=True)
        return dict(counts=counts[1], failures=failed)
    raise RuntimeError(f"{label} failed. See {path}\n{out[-2600:]}")


def _pytest(label, *, gpu=False, tree=None):
    return _run(label, ["-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts=", str(_TESTS)],
                gpu=gpu, tree=tree)["counts"]


def _regression(arm, fixture):
    name = {False: "unmodified", "specs": "local_specs", True: "local_fork_fixture"}[fixture]
    allowed = () if fixture is True else tuple(_MISSING)[:2] if fixture else tuple(_MISSING)
    script = (f"import {_TESTS.stem} as t; "
              f"raise SystemExit(t.run_upstream({_ARMS[arm]!r}, fixture={fixture!r}))")
    return _run(name + "_" + arm, ["-c", script], allowed=allowed)


def _save(path, data):
    stage = _WORK / (path.name + ".stage")
    stage.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    stage.replace(path)


def _cpu():
    inputs = _prepare()
    hashes = _sources()
    variants = dict(unmodified=False, local_specs="specs", local_fork_fixture=True)
    with ThreadPoolExecutor(max_workers=11) as pool:
        runs = {(a, k): pool.submit(_regression, a, v) for a in _ARMS for k, v in variants.items()}
        cpu = pool.submit(_pytest, "cpu_pr2i", tree=_SRC)
        sim = pool.submit(_pytest, "cpu_sim_live_walnut_pr2i")
        with patch.object(g58, "_WORK", _WORK):
            audit = g58.audit_sm103a()
        regression = {a: {k: runs[a, k].result() for k in variants} for a in _ARMS}
        report = dict(files_sha256=hashes, pytest_cpu_pr2i=cpu.result(),
                      pytest_cpu_sim_live_walnut_pr2i=sim.result(), regression=regression,
                      audit_sm103a=audit, fixture_inputs=inputs)
    if _sources() != hashes:
        raise RuntimeError("source change during regression")
    _check_cpu(report)
    _save(_WORK / "cpu.json", report)
    return report


def _check_cpu(report):
    if (not re.fullmatch(r"[1-9]\d* passed", report["pytest_cpu_pr2i"])
            or report["pytest_cpu_pr2i"] != report["pytest_cpu_sim_live_walnut_pr2i"]
            or report["regression"].keys() != _ARMS.keys()):
        raise ValueError("incomplete G61 CPU tests")
    for results in report["regression"].values():
        for name, limit in (("unmodified", 3), ("local_specs", 2), ("local_fork_fixture", 0)):
            run = results[name]
            n = len(run["failures"])
            expected = (f"{n} failed, " if n else "") + f"{386-n} passed"
            if run["counts"] != expected or not set(run["failures"]) <= set(tuple(_MISSING)[:limit]):
                raise ValueError(f"incomplete PR-2B through PR-2I suite {run}")
    g58._check_ptx(report["audit_sm103a"])
    if {(r["kernel"], r["dtype"], r["M"], r["D"]) for r in report["audit_sm103a"]} != {
            (f.__name__, dt, m, d) for f in g58._KERNELS for dt in ("fp32", "bf16") for m, d in g58._AUDIT_CASES}:
        raise ValueError("incomplete sm_103a audit")


def _check_row(row, case, variant, digest):
    fast = variant == "production"
    if case != "stage3_soup7":
        # Reuse the original checks for every G46/G51/G53 dispatch count,
        # carry, writer, optimizer, graph break and synchronization probe.
        check = _bind(g57._check_row, _CASES=_CASES, _SIM=_SIM)
        check(dict(row, g57=row["g61"]), case, variant, digest)
        cosine = case == "C4_v371"
        if (row["objbank_cosine_attn"] is not cosine or row["g58_active"] is not (cosine and fast)
                or row["spec"] != _SPECS.get(case, g57._providers()[0]._SPECS["a0_control"])):
            raise ValueError("incorrect recipe or cosine dispatch")
        if fast and (row["g61"]["pin"] != _DEFAULT_PIN or row["g61"]["enable_cosine"] is not cosine):
            raise ValueError("unexpected G61 configuration")
        if cosine:
            probe = row["causal"]
            if (not 0 < row["d_log_scale_norm"] < math.inf or probe["prefix_delta_max_abs"]
                    or probe["future_grad_max_abs"] or not 0 < probe["d_log_scale_norm"] < math.inf
                    or len(row["read_attn_log_scale"]) != 4
                    or row["read_attn_log_scale"] == row["initial_read_attn_log_scale"]
                    or not all(map(math.isfinite, row["read_attn_log_scale"]))
                    or bool(row["device_ptx"]) != fast):
                raise ValueError("inactive or noncausal cosine readout")
            if fast:
                g58._check_ptx(row["device_ptx"])
                if ([r["slots"] for r in row["scale_parity"]] != [5, 19]
                        or any(r["native"] != r["g61"] or r["max_abs"] != 0 or not any(r["native"])
                               for r in row["scale_parity"])):
                    raise ValueError("incorrect same-input scale gradient")
        return

    expected = dict(teacher_sha256=_PINS["soup7"], teacher_tensors=366, teacher_state="ema_state_dict",
                    fast=fast, mode="none", writer_aux_weight=.10, graph_breaks=0, seed=5200,
                    hw=1024, frames=16, mbs=2, entrypoint="stage3_live_kd", arm="soup7_ema",
                    case=case, variant=variant, source_digest=digest, source=str(_source()),
                    warmup=_WARMUP, iters=_ITERS, teacher_stripped_tensors=0, writer_item_syncs=0,
                    future_frame_max_abs=0., future_frame_grad_max_abs=0.,
                    g54_export=dict(extra_tensors=0, bitwise_max_abs=0.))
    times = row["episode_ms"]
    losses = row["warmup_and_measured_losses"]
    if (any(row.get(k) != v for k, v in expected.items()) or len(times) != _ITERS
            or row["median_ms_per_episode"] != statistics.median(times)
            or not all(0 < x < math.inf for x in (*times, row["peak_alloc_GiB"], row["prefix_grad_max_abs"],
                                                   row["writer_grad_norm"]))
            or len(losses) != _WARMUP + _ITERS or not all(
                math.isfinite(total) and aux > 0 and math.isclose(total, kd + .1*aux, abs_tol=1e-6)
                for total, kd, aux in zip(losses, row["kd_losses"], row["writer_aux_losses"], strict=True))):
        raise ValueError("incomplete Soup7/G54 evidence")


def _compare(case, rows):
    base, prod = rows["baseline"], rows["production"]
    kd = case == "stage3_soup7"
    keys = ["source_digest", "gpu", "seed", "hw", "frames", "mbs", "writer_aux_weight"]
    if kd:
        keys.extend(("teacher_sha256", "teacher_state"))
    else:
        keys.extend(("model_init_sha256", "clips_sha256", "ga", "parameters", "graft_tensors",
                     "spec", "fast_stack", "optimizer", "preset"))
    for key in keys:
        if base[key] != prod[key]:
            raise ValueError(f"{case} mismatched {key}")
    unit = "episode" if kd else "step"
    b, p = (r["median_ms_per_" + unit] for r in (base, prod))
    deltas = [abs(x - y) for x, y in zip(base["warmup_and_measured_losses"],
                                         prod["warmup_and_measured_losses"], strict=True)]
    return dict(unit=unit, baseline_ms=b, production_ms=p, speedup=b/p, saved_ms=b-p,
                saved_GiB=base["peak_alloc_GiB"]-prod["peak_alloc_GiB"], loss_abs_deltas=deltas,
                step0_loss_exact=deltas[0] == 0., max_loss_abs_delta=max(deltas))



_summary = _bind(g57._summary, _CASES=_CASES)


def _validate(report):
    if not __debug__:
        raise RuntimeError("validation requires Python assertions")
    hashes = _sources()
    expect = dict(wave=_WAVE, version=_VERSION, stale_sections=[], files_sha256=hashes, gpu_index=1,
                  source=str(_source()), upstream_pin=_DEFAULT_PIN, upstream_sha256=_verify(),
                  source_commit=_COMMIT[:7], source_revision=_COMMIT, allow_live_repo=True,
                  warmup=_WARMUP, iters=_ITERS, gpu_guard=_GUARD, capability=[10, 3],
                  pytest_gpu1_pr2i=report["pytest_cpu_pr2i"], fixture_inputs=_prepare())
    for key, value in expect.items():
        if report.get(key) != value:
            raise ValueError(f"stale or invalid {key}")
    _check_cpu(report)
    digest = g57._providers()[0]._digest(hashes)
    init, clips = set(), set()
    for order, variants in _ORDERS.items():
        cases = report[order]
        if list(cases) != (list(_CASES) if order == "forward" else list(reversed(_CASES))):
            raise ValueError("wrong case order")
        for case, pair in cases.items():
            rows = pair["rows"]
            if tuple(rows) != variants or pair["comparison"] != _compare(case, rows):
                raise ValueError(f"unpaired {order} {case}")
            for variant, row in rows.items():
                if row["gpu"] != report["gpu"] or "GB300" not in row["gpu"]:
                    raise ValueError("inconsistent device")
                _check_row(row, case, variant, digest)
                if case in _SPECS:
                    init.add(row["shared_init_sha256"])
                    clips.add(row["clips_sha256"])
    if len(init) != 1 or len(clips) != 1 or report["summary"] != _summary(report):
        raise ValueError("different initial writer weights or incorrect aggregate")


def _guarded():
    lock = Path("/tmp/gb300_gpu1.lock").stat()
    ancestry = set()
    pid = os.getpid()
    while pid:
        ancestry.add(pid)
        pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
    locked = any(line[1:4] == ["FLOCK", "ADVISORY", "WRITE"] and int(line[4]) in ancestry
                 and int(line[5].split(":")[-1]) == lock.st_ino
                 for line in map(str.split, Path("/proc/locks").read_text().splitlines()))
    if (not locked or Path("/proc/self/oom_score_adj").read_text().strip() != "500"
            or os.getenv("TRITON_DEFAULT_FP_FUSION") != "1" or not sys.dont_write_bytecode):
        raise RuntimeError(f"run under {_GUARD}")
    return g58._gpu()


def _bench():
    import triton
    gpu = _guarded()
    hashes = _sources()
    report = json.loads((_WORK / "cpu.json").read_text())
    if report["files_sha256"] != hashes:
        raise RuntimeError("rerun --cpu on these inputs")
    _check_cpu(report)
    result = _pytest("gpu1", gpu=True)
    report.update(wave=_WAVE, version=_VERSION, stale_sections=[], source=str(_source()),
                  upstream_pin=_DEFAULT_PIN, upstream_sha256=_verify(), source_commit=_COMMIT[:7],
                  source_revision=_COMMIT, allow_live_repo=True, gpu=gpu, gpu_index=1, gpu_guard=_GUARD,
                  capability=list(torch.cuda.get_device_capability()), torch=torch.__version__,
                  triton=triton.__version__, warmup=_WARMUP, iters=_ITERS, pytest_gpu1_pr2i=result,
                  regression_scope="All nine PR-2B through PR-2I suites. 386 collected in this commit. "
                  "Unmodified uses the supplied 87 specs. Local specs also include v371 and individual "
                  "study runs. Full fixture additionally supplies the local v269 launcher, test manifests "
                  "and eight-rank synthetic forks for v269 and v294. No donor weights verified.",
                  workload="Seeded fresh training weights, resident synthetic clips and optimizer steps. "
                  "Both variants use Walnut BF16, FP8 SDPA and regional fullgraph compilation. W4 and C4 "
                  "use the v371 recipes. T24 uses v302 A0. Stage-3 uses strict-loaded Soup7 EMA and G54 "
                  "with a causal 128M student, SGD and writer weight 0.10. No data pipeline or DDP.",
                  measurement="Each row gets a fresh process. Four warmups and four synchronized wall "
                  "times. Aggregate by averaging the two order medians per variant. Speedup is the "
                  "ratio of those averages. Hashes, causality and PTX probes are outside the timed steps. "
                  "Training pairs require identical input and parameter bytes. Absolute loss differences "
                  "are reported for all steps. Scale VJPs use identical inputs and incoming gradients.")
    for order, variants in _ORDERS.items():
        report[order] = {}
        for case in (_CASES if order == "forward" else reversed(_CASES)):
            rows = {}
            for variant in variants:
                label = f"{order}_{case}_{variant}"
                print("Running", label, flush=True)
                row = _run(label, [str(_MODULE), "--worker", case, "--variant", variant,
                                    "--warmup", "4", "--iters", "4"], gpu=True)
                _check_row(row, case, variant, g57._providers()[0]._digest(hashes))
                rows[variant] = row
                print(label, row.get("median_ms_per_step", row.get("median_ms_per_episode")),
                      row["peak_alloc_GiB"], flush=True)
            report[order][case] = dict(rows=rows, comparison=_compare(case, rows))
            _save(_WORK / "progress.json", report)
    report["summary"] = _summary(report)
    _validate(report)
    _save(_OUTPUT, report)
    _verify_report()
    return report


def _verify_report():
    if not _TESTS.stat().st_mtime_ns < _OUTPUT.stat().st_mtime_ns:
        raise ValueError("expected an output newer than the tests")
    report = json.loads(_OUTPUT.read_text())
    _validate(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--cpu", action="store_true")
    action.add_argument("--bench", action="store_true")
    action.add_argument("--validate", "--verify", action="store_true")
    action.add_argument("--worker", choices=_CASES, help=argparse.SUPPRESS)
    parser.add_argument("--variant", choices=_ORDERS["forward"])
    parser.add_argument("--warmup", type=int, default=_WARMUP, choices=[_WARMUP])
    parser.add_argument("--iters", type=int, default=_ITERS, choices=[_ITERS])
    args = parser.parse_args()
    if args.cpu:
        print(json.dumps(_cpu()["regression"], indent=2))
    elif args.worker:
        _guarded()
        _worker(args.worker, args.variant)
    else:
        print(json.dumps((_bench() if args.bench else _verify_report())["summary"], indent=2))


if __name__ == "__main__":
    main()
