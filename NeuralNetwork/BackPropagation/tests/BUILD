load("@rules_cc//cc:defs.bzl", "cc_test")

cc_test(
    name = "tests",
    srcs = glob(["*.cpp"]),
    deps = [
        "//:tnnlib_utils",
        "//NeuralNetwork/ActivationFunction",
        "//NeuralNetwork/BackPropagation",
        "//NeuralNetwork/NeuralLayer",
        "//NeuralNetwork/Neuron",
        "//NeuralNetwork/Perceptron",
        "@catch2//:catch2_main",
    ],
)
