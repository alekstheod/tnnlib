#include "NeuralNetwork/NeuralLayer/NeuralLayer.h"
#include "NeuralNetwork/BackPropagation/BPContext.h"
#include "NeuralNetwork/Neuron/Neuron.h"
#include "NeuralNetwork/ActivationFunction/SigmoidFunction.h"

#include <array>

#define CATCH_CONFIG_NO_CPP17_UNCAUGHT_EXCEPTIONS
#include <catch2/catch_all.hpp>

namespace {
    SCENARIO("NeuralLayer basic calculation",
             "[layer][basic][sigmoid][forward]") {
        GIVEN(
         "A neural layer with 2 neurons with 2 inputs set to 1 with a weight "
         "1") {
            using Layer = nn::NeuralLayer< nn::Neuron, nn::SigmoidFunction, 2, 2 >;
            using Ctx = nn::bp::BPContext< float, std::tuple< Layer > >;
            Layer layer;
            Ctx ctx;
            for(auto& w : std::get< 0 >(ctx.weights)) {
                w = 1.f;
            }
            for(auto& b : std::get< 0 >(ctx.biases)) {
                b = 1.f;
            }
            auto& conn = std::get< 0 >(ctx.connections);
            std::get< 0 >(ctx.outputs) = {1.f, 1.f};
            for(std::size_t s = 0; s < 2; ++s) {
                conn[0 * 2 + s] = nn::Connection{0, s};
                conn[1 * 2 + s] = nn::Connection{0, s};
            }
            WHEN("calculateOutputs is called") {
                layer.template calculateOutputs< Ctx::Forward, 0, 0 >(ctx.outputs, ctx);
                THEN(
                 "Neurons outputs are equal with a result of the function 1 / "
                 "(1 + std::exp(-dot_pruduct))") {
                    REQUIRE(std::get< 0 >(ctx.outputs)[0] ==
                            Catch::Approx(1.f / (1.f + std::exp(-3.f))));
                    REQUIRE(std::get< 0 >(ctx.outputs)[1] ==
                            Catch::Approx(1.f / (1.f + std::exp(-3.f))));
                }
            }
        }
    }
} // namespace
