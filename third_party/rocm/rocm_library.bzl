"""HIP library wrapper for the hermetic LLVM/Clang toolchain."""

load("@rules_cc//cc:defs.bzl", "cc_library")

def rocm_library(name, copts = [], deps = [], **kwargs):
    cc_library(
        name = name,
        copts = [
            "-x",
            "hip",
            "--offload-arch=gfx1032",
            "-D__HIP_PLATFORM_AMD__=1",
            "-DNN_WITH_HIP=1",
        ] + copts,
        deps = deps + ["@local_rocm_dist//:hip_runtime"],
        **kwargs
    )
