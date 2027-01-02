load("@rules_cc//cc:defs.bzl", "cc_library")

cc_library(
    name = "ActivationFunction",
    hdrs = glob(
        ["*.h"],
        exclude = [
            "tests/**",
        ],
    ),
    copts = ["-Werror"],
    includes = ["."],
    visibility = [
        "//visibility:public",
    ],
)
