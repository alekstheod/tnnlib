#include "NeuralNetwork/BackPropagation/BPContext.h"
#include "NeuralNetwork/BackPropagation/OpenCL/BPOpenCLNeuralLayer.h"
#include "NeuralNetwork/BackPropagation/BPNeuralLayer.h"
#include "NeuralNetwork/NeuralLayer/NeuralLayer.h"
#include "NeuralNetwork/ActivationFunction/TanhFunction.h"
#include "NeuralNetwork/Neuron/Neuron.h"

#include <array>

#define CATCH_CONFIG_NO_CPP17_UNCAUGHT_EXCEPTIONS
#include <catch2/catch_all.hpp>

namespace {

    bool opencl_available = nn::detail::isOpenCLAvailable();

    using Prototype =
     typename std::tuple< std::array< float, 2 >, std::array< float, 2 > >;
    using Pred = nn::NeuralLayer< nn::Neuron, nn::TanhFunction, 2 >;
    using BasicLayer = nn::NeuralLayer< nn::Neuron, nn::TanhFunction, 2, 2 >;
    using BPBasicLayer = nn::bp::BPNeuralLayer< BasicLayer >;
    using BPOpenCL = nn::bp::BPNeuralLayer< nn::detail::OpenCLNeuralLayer< BasicLayer > >;
    using BPCtx = nn::bp::BPContext< float, std::tuple< Pred, BPBasicLayer > >;
    using OclBPCtx = nn::bp::BPContext< float, std::tuple< Pred, BPOpenCL > >;

    SCENARIO("BPOpenCLNeuralLayer compared to regular BPNeuralLayer",
             "[layer][opencl][backward]") {
        if(!opencl_available) {
            SKIP("OpenCL not available");
        }

        GIVEN(
         "An OpenCL neural layer with 2 neurons and 2 inputs as well as a "
         "regular layer with the same topology") {
            BPBasicLayer regularLayer;
            BPOpenCL openclLayer;
            BPCtx regBpCtx;
            OclBPCtx openclBpCtx;
            std::get< 0 >(regBpCtx.outputs) = {0.5f, 0.3f};
            std::get< 0 >(openclBpCtx.outputs) = {0.5f, 0.3f};
            std::get< 1 >(regBpCtx.weights) = {0.5f, 0.5f, 0.5f, 0.5f};
            std::get< 1 >(openclBpCtx.weights) = {0.5f, 0.5f, 0.5f, 0.5f};
            std::get< 1 >(regBpCtx.biases) = {0.25f, 0.25f};
            std::get< 1 >(openclBpCtx.biases) = {0.25f, 0.25f};

            Prototype prototype{{0.1f, 0.2f}, {1.f, 1.f}};
            const auto momentum = [](auto, auto newDelta) { return newDelta; };
            regularLayer.template calculateOutputs< BPCtx::Forward, 1, 0 >(regBpCtx.outputs, regBpCtx);
            openclLayer.template calculateOutputs< OclBPCtx::Forward, 1, 0 >(openclBpCtx.outputs, openclBpCtx);
            WHEN("The weights identical") {
                THEN("The deltas of both layers is identical") {
                    regularLayer.template calculateDeltas< BPCtx, 1 >(regBpCtx, prototype, momentum);
                    openclLayer.template calculateDeltas< OclBPCtx, 1 >(openclBpCtx, prototype, momentum);
                    utils::for_< 2 >([&](auto i) {
                        const auto expected_delta = std::get< 1 >(regBpCtx.deltas)[i.value];
                        const auto actual_delta = std::get< 1 >(openclBpCtx.deltas)[i.value];
                        REQUIRE_THAT(expected_delta, Catch::Matchers::WithinRel(actual_delta));
                    });
                }
            }
            WHEN("Deltas of both layers are identical") {
                regularLayer.template calculateDeltas< BPCtx, 1 >(regBpCtx, prototype, momentum);
                openclLayer.template calculateDeltas< OclBPCtx, 1 >(openclBpCtx, prototype, momentum);
                THEN("Calculated weights are identical") {
                    regularLayer.template calculateWeights< BPCtx, 1 >(regBpCtx, 0.001f);
                    openclLayer.template calculateWeights< OclBPCtx, 1 >(openclBpCtx, 0.001f);
                    utils::for_< 2 >([&](auto i) {
                        utils::for_< 2 >([&](auto j) {
                            const auto expectedWeight =
                             std::get< 1 >(regBpCtx.weights)[i.value * 2 + j.value];
                            const auto actualWeight =
                             std::get< 1 >(openclBpCtx.weights)[i.value * 2 + j.value];
                            const auto expectedBias = std::get< 1 >(regBpCtx.biases)[i.value];
                            const auto actualBias = std::get< 1 >(openclBpCtx.biases)[i.value];
                            REQUIRE_THAT(expectedWeight,
                                         Catch::Matchers::WithinRel(actualWeight));
                            REQUIRE_THAT(expectedBias, Catch::Matchers::WithinRel(actualBias));
                        });
                    });
                }
            }
        }
    }
} // namespace
