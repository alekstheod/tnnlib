load("@rules_cc//cc:defs.bzl", "cc_library")

cc_library(
    name = "NeuralLayer",
    srcs = glob(
        ["**/*.cpp"],
        exclude = ["tests/**"],
    ),
    hdrs = glob(
        ["**/*.h"],
        exclude = ["tests/**"],
    ),
    copts = ["-Werror"],
    includes = ["."],
    visibility = [
        "//visibility:public",
    ],
    deps = [
        "//:tnnlib_utils",
        "//NeuralNetwork/Kernels:Dot",
        "//NeuralNetwork/Neuron",
        "@boost//:asio",
        "@cereal",
        "@range-v3",
    ],
)
