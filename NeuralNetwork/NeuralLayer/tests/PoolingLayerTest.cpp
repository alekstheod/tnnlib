#include "NeuralNetwork/NeuralLayer/PoolingLayer.h"
#include "NeuralNetwork/NeuralLayer/NeuralLayer.h"
#include "NeuralNetwork/BackPropagation/BPContext.h"
#include "NeuralNetwork/ActivationFunction/SigmoidFunction.h"
#include "NeuralNetwork/Neuron/PoolingNeuron.h"
#include "NeuralNetwork/Neuron/Neuron.h"

#include <array>

#define CATCH_CONFIG_NO_CPP17_UNCAUGHT_EXCEPTIONS
#include <catch2/catch_all.hpp>

namespace {
    SCENARIO("Pooling grid set inputs", "[layer][pooling][grid][forward]") {
        GIVEN(
         "A pooling layer for an image 6*6, kernel 3*3 and Max as pooling "
         "algorithm") {
            constexpr std::size_t width = 6;
            constexpr std::size_t height = 6;
            constexpr std::size_t stride = 3;

            using Grid =
             nn::SlidingWindow< width, height, nn::Kernel< 3, 3, stride > >;
            using Pred = nn::NeuralLayer< nn::Neuron, nn::SigmoidFunction, width * height >;
            using PoolingLayer = nn::PoolingLayer< nn::NeuralLayer, nn::Max, Grid >;
            using Ctx = nn::bp::BPContext< float, std::tuple< Pred, PoolingLayer > >;

            auto layer = PoolingLayer{};
            Ctx ctx;
            for(std::size_t i = 0; i < width * height; ++i) {
                std::get< 0 >(ctx.outputs)[i] = static_cast< float >(i + 1);
            }

            THEN("The layer has 4 neurons") {
                REQUIRE(4 == layer.size());
            }

            WHEN("calculateOutputs is called") {
                layer.template calculateOutputs< Ctx::Forward, 1, 0 >(ctx.outputs, ctx);
                THEN("The outputs are the max of the inputs for each neuron") {
                    REQUIRE_THAT(15.0f, Catch::Matchers::WithinRel(std::get< 1 >(ctx.outputs)[0]));
                    REQUIRE_THAT(18.0f, Catch::Matchers::WithinRel(std::get< 1 >(ctx.outputs)[1]));
                    REQUIRE_THAT(33.0f, Catch::Matchers::WithinRel(std::get< 1 >(ctx.outputs)[2]));
                    REQUIRE_THAT(36.0f, Catch::Matchers::WithinRel(std::get< 1 >(ctx.outputs)[3]));
                }
            }
        }
    }
} // namespace
