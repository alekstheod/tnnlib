load("@rules_cc//cc:defs.bzl", "cc_library")

config_setting(
    name = "rocm_enabled",
    values = {"define": "rocm=true"},
)

cc_library(
    name = "BackPropagation",
    hdrs = glob(
        ["*.h"],
        exclude = ["tests/**"],
    ),
    copts = ["-Werror"],
    includes = ["."],
    visibility = [
        "//visibility:public",
    ],
    deps = [
        "//NeuralNetwork/Kernels:Update",
        "//NeuralNetwork/NeuralLayer",
        "//NeuralNetwork/Perceptron",
        "@range-v3",
    ] + select({
        ":rocm_enabled": ["@local_config_rocm//:rocm"],
        "//conditions:default": [],
    }),
)
