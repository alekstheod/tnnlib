#include "NeuralNetwork/NeuralLayer/Thread/AsyncNeuralLayer.h"
#include "NeuralNetwork/NeuralLayer/NeuralLayer.h"
#include "NeuralNetwork/BackPropagation/BPContext.h"
#include "NeuralNetwork/ActivationFunction/TanhFunction.h"
#include "NeuralNetwork/Neuron/Neuron.h"

#include <array>

#define CATCH_CONFIG_NO_CPP17_UNCAUGHT_EXCEPTIONS
#include <catch2/catch_all.hpp>

namespace {
    SCENARIO("AsyncNeuralLayer compared to regular NeuralLayer",
             "[layer][thread][forward]") {
        GIVEN(
         "A AsyncNeuralLayer layer with 2 neurons and 2 inputs as well as a "
         "regular layer with the same topology") {
            using Pred = nn::NeuralLayer< nn::Neuron, nn::TanhFunction, 2 >;
            using Layer = nn::NeuralLayer< nn::Neuron, nn::TanhFunction, 2, 2 >;
            using Async = nn::AsyncNeuralLayer< nn::Neuron, nn::TanhFunction, 2, 2 >;
            using Ctx = nn::bp::BPContext< float, std::tuple< Pred, Layer > >;
            using AsyncCtx = nn::bp::BPContext< float, std::tuple< Pred, Async > >;

            Layer regularLayer;
            Async asyncLayer;
            Ctx regCtx;
            AsyncCtx asyncCtx;
            std::get< 0 >(regCtx.outputs) = {0.1f, 0.2f};
            std::get< 0 >(asyncCtx.outputs) = {0.1f, 0.2f};

            for(auto& w : std::get< 1 >(regCtx.weights)) {
                w = 0.5f;
            }
            for(auto& w : std::get< 1 >(asyncCtx.weights)) {
                w = 0.5f;
            }
            for(auto& b : std::get< 1 >(regCtx.biases)) {
                b = 0.25f;
            }
            for(auto& b : std::get< 1 >(asyncCtx.biases)) {
                b = 0.25f;
            }

            WHEN("The weights and the inputs of both layers are identical") {
                THEN("The output is of both layers identical") {
                    regularLayer.template calculateOutputs< Ctx::Forward, 1, 0 >(regCtx.outputs, regCtx);
                    asyncLayer.template calculateOutputs< AsyncCtx::Forward, 1, 0 >(asyncCtx.outputs, asyncCtx);
                    const auto expected_output = std::get< 1 >(regCtx.outputs)[0];
                    const auto actual_output = std::get< 1 >(asyncCtx.outputs)[0];
                    REQUIRE_THAT(expected_output, Catch::Matchers::WithinRel(actual_output));
                }
            }
        }
    }
} // namespace
