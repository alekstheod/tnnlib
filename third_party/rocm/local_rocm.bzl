"""Local ROCm distribution repository rule."""

def _local_rocm_impl(repository_ctx):
    rocm_path = repository_ctx.os.environ.get("ROCM_PATH", "/opt/rocm")
    repository_ctx.symlink(rocm_path, "rocm_dist")
    repository_ctx.file("BUILD", """cc_library(
    name = "hip_runtime",
    hdrs = glob(["rocm_dist/include/hip/**/*.h"]),
    includes = ["rocm_dist/include"],
    linkopts = ["-L" + "{rocm_path}" + "/lib", "-lamdhip64"],
    visibility = ["//visibility:public"],
)
""".format(rocm_path = rocm_path))

local_rocm = repository_rule(
    implementation = _local_rocm_impl,
    environ = ["ROCM_PATH"],
)
