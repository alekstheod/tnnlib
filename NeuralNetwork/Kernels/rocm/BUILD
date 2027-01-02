load("@config_rocm_hipcc//rocm:build_defs.bzl", "rocm_library")

rocm_library(
    name = "DotHipDevice",
    srcs = ["Dot.hip.cc"],
    hdrs = [
        "Dot.h",
        "Stage.h",
    ],
    copts = ["-DNN_WITH_HIP=1", "-Werror"],
    visibility = ["//visibility:public"],
    deps = [
        "//NeuralNetwork/Kernels/cpu:DotCpu",
        "@config_rocm_hipcc//rocm:rocm_headers",
        "@local_config_rocm//:rocm",
    ],
)
