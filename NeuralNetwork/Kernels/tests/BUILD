load("@rules_cc//cc:defs.bzl", "cc_test")

cc_test(
    name = "test",
    srcs = [
        "DotTest.cpp",
        "UpdateTest.cpp",
    ],
    copts = ["-Werror"],
    deps = [
        "//NeuralNetwork/ActivationFunction",
        "//NeuralNetwork/BackPropagation",
        "//NeuralNetwork/Kernels:Dot",
        "//NeuralNetwork/Kernels:Update",
        "//NeuralNetwork/NeuralLayer",
        "//NeuralNetwork/Neuron",
        "@catch2//:catch2_main",
    ],
)
