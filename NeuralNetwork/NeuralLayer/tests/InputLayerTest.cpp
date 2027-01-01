#include "NeuralNetwork/NeuralLayer/InputLayer.h"
#include "NeuralNetwork/BackPropagation/BPContext.h"
#include "NeuralNetwork/Neuron/Neuron.h"
#include "NeuralNetwork/ActivationFunction/SigmoidFunction.h"

#include <array>

#define CATCH_CONFIG_NO_CPP17_UNCAUGHT_EXCEPTIONS
#include <catch2/catch_all.hpp>

namespace {
    SCENARIO("InputLayer basic calculation",
             "[layer][basic][sigmoid][forward]") {
        GIVEN("A neural layer with 2 neurons and 2 features (inputs)") {
            using Pred = nn::NeuralLayer< nn::Neuron, nn::SigmoidFunction, 4 >;
            using Layer = nn::InputLayer< nn::Neuron, nn::SigmoidFunction, 2, 2 >;
            using Ctx = nn::bp::BPContext< float, std::tuple< Pred, Layer > >;
            Layer layer;
            Ctx ctx;
            auto& weights = std::get< 1 >(ctx.weights);
            weights = {1.f, 1.f, 1.f, 1.f};
            std::get< 0 >(ctx.outputs) = {0.6f, 0.5f, 0.3f, 0.4f};
            auto& conn = std::get< 1 >(ctx.connections);
            conn = {nn::Connection{0, 0}, nn::Connection{0, 1},
                    nn::Connection{0, 2}, nn::Connection{0, 3}};
            WHEN("calculateOutputs is called") {
                layer.template calculateOutputs< Ctx::Forward, 1, 0 >(ctx.outputs, ctx);
                THEN(
                 "Neurons outputs are equal with a result of the function 1 / "
                 "(1 + std::exp(-dot_pruduct))") {
                    REQUIRE(std::get< 1 >(ctx.outputs)[0] ==
                            Catch::Approx(1.f / (1.f + std::exp(-1.1f))));
                    REQUIRE(std::get< 1 >(ctx.outputs)[1] ==
                            Catch::Approx(1.f / (1.f + std::exp(-0.7f))));
                }
            }
        }
    }
} // namespace
