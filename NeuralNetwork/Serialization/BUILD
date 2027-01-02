load("@rules_cc//cc:defs.bzl", "cc_library")

cc_library(
    name = "Serialization",
    hdrs = ["Cereal.h"],
    copts = ["-Werror"],
    includes = ["."],
    visibility = [
        "//visibility:public",
    ],
    deps = [
        "//NeuralNetwork/BackPropagation",
    ],
)
