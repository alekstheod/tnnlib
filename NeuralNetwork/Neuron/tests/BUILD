load("@rules_cc//cc:defs.bzl", "cc_test")

cc_test(
    name = "test",
    srcs = glob([
        "NeuronTest.cpp",
    ]),
    deps = [
        "//NeuralNetwork/ActivationFunction",
        "//NeuralNetwork/Neuron",
        "//NeuralNetwork/Serialization",
        "@catch2//:catch2_main",
    ],
)
