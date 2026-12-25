"""Private PR-2K entry point for the optional G83-C sampler and teacher.

Use --g83c-endpoint-t 24 (or 32) on a physical T64 training manifest.
For a T8 base use --t-len 8, a T64 --t16-manifest, --t16-real-mix-prob 1
and a single longer stage horizon matching the endpoint flag.
"""
from __future__ import annotations

import argparse
import sys


def _resident(value):
    try:
        h, t = map(int, value.split(":"))
        if h in (512, 1024) and t > 0:
            return h, t
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected 512:T or 1024:T with positive T")


def parse_g83c_args(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--g83c-endpoint-t", type=int, choices=(24, 32))
    parser.add_argument("--g83c-teacher-policy", choices=("off", "single", "resident", "caller"), default="off")
    parser.add_argument("--g83c-resident-hw-t", type=_resident, metavar="H:T")
    parser.add_argument("--g83c-compile-vision", action=argparse.BooleanOptionalAction, default=None)
    opts, rest = parser.parse_known_args(argv)
    if (opts.g83c_teacher_policy == "resident") != (opts.g83c_resident_hw_t is not None):
        parser.error("--g83c-resident-hw-t is required for resident only")
    if opts.g83c_compile_vision and opts.g83c_teacher_policy == "off":
        parser.error("--g83c-compile-vision requires a teacher policy")
    if any(arg.startswith(("--g83c-", "--no-g83c-")) for arg in rest):
        parser.error("unrecognized G83-C option")
    return opts, rest


def main(argv=None):
    opts, rest = parse_g83c_args(sys.argv[1:] if argv is None else argv)
    from second_opt.vos import train_vos as tv

    parser = tv.build_vos_arg_parser()
    if opts.g83c_endpoint_t is None and opts.g83c_teacher_policy == "off":
        return tv.train_vos(parser.parse_args(rest))

    from gb300_speedup_lab.walnut_h4k4_lab.g83c_endpoint_preserving_t64_sampler import bind_g83c_train_vos

    if opts.g83c_endpoint_t is not None:
        parser.set_defaults(t_len=opts.g83c_endpoint_t, temporal_stride_mode="off")
    args = parser.parse_args(rest)
    with bind_g83c_train_vos(tv, endpoint_t=opts.g83c_endpoint_t, teacher_policy=opts.g83c_teacher_policy,
                             resident_hw_t=opts.g83c_resident_hw_t, compile_vision=opts.g83c_compile_vision) as run:
        return run(args)


if __name__ == "__main__":
    main()
