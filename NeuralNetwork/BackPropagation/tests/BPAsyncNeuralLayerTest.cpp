#include "NeuralNetwork/BackPropagation/BPAsyncNeuralLayer.h"
#include "NeuralNetwork/BackPropagation/BPContext.h"
#include "NeuralNetwork/BackPropagation/BPNeuralLayer.h"
#include "NeuralNetwork/NeuralLayer/Thread/AsyncNeuralLayer.h"
#include "NeuralNetwork/NeuralLayer/NeuralLayer.h"
#include "NeuralNetwork/ActivationFunction/TanhFunction.h"
#include "NeuralNetwork/Neuron/Neuron.h"

#include <array>

#define CATCH_CONFIG_NO_CPP17_UNCAUGHT_EXCEPTIONS
#include <catch2/catch_all.hpp>

namespace {

    using Prototype =
     typename std::tuple< std::array< float, 2 >, std::array< float, 2 > >;
    using Pred = nn::NeuralLayer< nn::Neuron, nn::TanhFunction, 2 >;
    using BasicLayer = nn::NeuralLayer< nn::Neuron, nn::TanhFunction, 2, 2 >;
    using BPBasicLayer = nn::bp::BPNeuralLayer< BasicLayer >;
    using BPAsyncLayer = nn::bp::BPNeuralLayer< nn::detail::AsyncNeuralLayer< BasicLayer > >;
    using BPCtx = nn::bp::BPContext< float, std::tuple< Pred, BPBasicLayer > >;
    using AsyncBPCtx = nn::bp::BPContext< float, std::tuple< Pred, BPAsyncLayer > >;

    SCENARIO("BPAsyncNeuralLayer compared to regular BPNeuralLayer",
             "[layer][thread][backward]") {
        GIVEN(
         "A AsyncNeuralLayer layer with 2 neurons and 2 inputs as well as a "
         "regular layer with the same topology") {
            BPBasicLayer regularLayer;
            BPAsyncLayer asyncLayer;
            BPCtx regBpCtx;
            AsyncBPCtx asyncBpCtx;
            std::get< 0 >(regBpCtx.outputs) = {0.5f, 0.3f};
            std::get< 0 >(asyncBpCtx.outputs) = {0.5f, 0.3f};

            Prototype prototype{{0.1f, 0.2f}, {1.f, 1.f}};
            const auto momentum = [](auto, auto newDelta) { return newDelta; };

            regularLayer.template calculateOutputs< BPCtx::Forward, 1, 0 >(regBpCtx.outputs, regBpCtx);
            asyncLayer.template calculateOutputs< AsyncBPCtx::Forward, 1, 0 >(asyncBpCtx.outputs, asyncBpCtx);

            WHEN("The weights identical") {
                THEN("The deltas of both layers is identical") {
                    regularLayer.template calculateDeltas< BPCtx, 1 >(regBpCtx, prototype, momentum);
                    asyncLayer.template calculateDeltas< AsyncBPCtx, 1 >(asyncBpCtx, prototype, momentum);
                    utils::for_< 2 >([&](auto i) {
                        const auto expected_delta = std::get< 1 >(regBpCtx.deltas)[i.value];
                        const auto actual_delta = std::get< 1 >(asyncBpCtx.deltas)[i.value];
                        REQUIRE_THAT(expected_delta, Catch::Matchers::WithinRel(actual_delta));
                    });
                }
            }
            WHEN("Deltas of both layers are identical") {
                regularLayer.template calculateDeltas< BPCtx, 1 >(regBpCtx, prototype, momentum);
                asyncLayer.template calculateDeltas< AsyncBPCtx, 1 >(asyncBpCtx, prototype, momentum);
                THEN("Calculated weights are identical") {
                    regularLayer.template calculateWeights< BPCtx, 1 >(regBpCtx, 0.001f);
                    asyncLayer.template calculateWeights< AsyncBPCtx, 1 >(asyncBpCtx, 0.001f);
                    utils::for_< 2 >([&](auto i) {
                        utils::for_< 2 >([&](auto j) {
                            const auto expectedWeight =
                             std::get< 1 >(regBpCtx.weights)[i.value * 2 + j.value];
                            const auto actualWeight =
                             std::get< 1 >(asyncBpCtx.weights)[i.value * 2 + j.value];
                            const auto expectedBias = std::get< 1 >(regBpCtx.biases)[i.value];
                            const auto actualBias = std::get< 1 >(asyncBpCtx.biases)[i.value];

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
