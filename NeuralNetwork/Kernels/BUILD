load("@rules_cc//cc:defs.bzl", "cc_library")

config_setting(
    name = "rocm_enabled",
    values = {"define": "rocm=true"},
)

cc_library(
    name = "Dot",
    hdrs = ["Dot.h"],
    copts = ["-Werror"],
    defines = select({
        ":rocm_enabled": ["NN_WITH_HIP=1"],
        "//conditions:default": [],
    }),
    includes = ["."],
    visibility = ["//visibility:public"],
    deps = [
        "//NeuralNetwork/Kernels/cpu:DotCpu",
    ] + select({
        ":rocm_enabled": ["//NeuralNetwork/Kernels/rocm:DotHipDevice"],
        "//conditions:default": [],
    }),
)

cc_library(
    name = "Update",
    hdrs = ["Update.h"],
    copts = ["-Werror"],
    includes = ["."],
    visibility = ["//visibility:public"],
    deps = ["//NeuralNetwork/Kernels/cpu:UpdateCpu"],
)
