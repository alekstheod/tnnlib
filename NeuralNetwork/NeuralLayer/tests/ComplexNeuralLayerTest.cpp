#include "NeuralNetwork/NeuralLayer/NeuralLayer.h"
#include "NeuralNetwork/BackPropagation/BPContext.h"
#include "NeuralNetwork/Neuron/Neuron.h"
#include "NeuralNetwork/ActivationFunction/SigmoidFunction.h"
#include "NeuralNetwork/ActivationFunction/SoftmaxFunction.h"

#include <array>

#define CATCH_CONFIG_NO_CPP17_UNCAUGHT_EXCEPTIONS
#include <catch2/catch_all.hpp>

namespace {
    SCENARIO("Complex neural layer basic calculation",
             "[layer][basic][sigmoid][forward]") {
        GIVEN(
         "A neural layer with 2 neurons of 2 different "
         "types") {
            using Layer = nn::ComplexNeuralInputLayer< 2U, float, nn::Neuron< nn::SigmoidFunction, float >, nn::Neuron< nn::SoftmaxFunction, float > >;
            using Pred = nn::NeuralLayer< nn::Neuron, nn::SigmoidFunction, 4 >;
            using Ctx = nn::bp::BPContext< float, std::tuple< Pred, Layer > >;
            Layer layer;
            Ctx ctx;
            std::get< 0 >(ctx.outputs) = {1.f, 1.f, 1.f, 1.f};
            auto& weights = std::get< 1 >(ctx.weights);
            auto& biases = std::get< 1 >(ctx.biases);
            weights = {1.f, 1.f, 1.f, 1.f};
            biases = {1.f, 1.f};
            auto& conn = std::get< 1 >(ctx.connections);
            conn = {nn::Connection{0, 0}, nn::Connection{0, 1},
                    nn::Connection{0, 2}, nn::Connection{0, 3}};
            WHEN("calculateOutputs is called") {
                layer.template calculateOutputs< Ctx::Forward, 1, 0 >(ctx.outputs, ctx);
                THEN(
                 "Neurons output of the SigmoidNeuron is equal to 1 / (1 + "
                 "std::exp(-dot_pruduct))") {
                    REQUIRE(std::get< 1 >(ctx.outputs)[0] ==
                            Catch::Approx(1.f / (1.f + std::exp(-3.f))));
                }
                THEN("Neurons output of the SoftmaxNeuron is equal to ") {
                    REQUIRE(std::get< 1 >(ctx.outputs)[1] ==
                            Catch::Approx(std::exp(3.f) / (std::exp(3.f) + std::exp(3.f))));
                }
            }
        }
    }
} // namespace
