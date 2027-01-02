load("@rules_cc//cc:defs.bzl", "cc_binary")

cc_binary(
    name = "ocr",
    srcs = glob(["src/*.cpp"]),
    copts = ["-Werror"],
    data = [
        "etc/perceptron.json",
        "@OcrSamples//:samples",
    ],
    deps = [
        "//:tnnlib_utils",
        "//NeuralNetwork/ActivationFunction",
        "//NeuralNetwork/BackPropagation",
        "//NeuralNetwork/Neuron",
        "//NeuralNetwork/Serialization",
        "@boost//:asio",
        "@boost//:filesystem",
        "@boost//:gil",
        "@boost//:variant",
        "@cereal",
        "@libpng",
        "@zlib",
    ],
)
