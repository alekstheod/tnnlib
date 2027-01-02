"""Local ROCm runtime library configuration."""

def _rocm_configure_impl(repository_ctx):
    rocm_path = repository_ctx.os.environ.get("ROCM_PATH", "").strip()
    if not rocm_path:
        rocm_path = "/opt/rocm"
    lib_dir = rocm_path + "/lib"
    if not repository_ctx.path(lib_dir + "/libamdhip64.so").exists:
        fail("libamdhip64.so not found in " + lib_dir + " (ROCM_PATH=" + rocm_path + ")")
    repository_ctx.file("BUILD", """load("@rules_cc//cc:defs.bzl", "cc_library")

cc_library(
    name = "rocm",
    linkopts = [
        "-L{lib_dir}",
        "-lamdhip64",
        "-Wl,-rpath,{lib_dir}",
    ],
    visibility = ["//visibility:public"],
)
""".format(lib_dir = lib_dir))

rocm_configure = repository_rule(
    implementation = _rocm_configure_impl,
    environ = ["ROCM_PATH"],
)
