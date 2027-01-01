#include "NeuralNetwork/NeuralLayer/ConvolutionLayer.h"
#include "NeuralNetwork/NeuralLayer/NeuralLayer.h"
#include "NeuralNetwork/BackPropagation/BPContext.h"
#include "NeuralNetwork/ActivationFunction/SigmoidFunction.h"
#include "NeuralNetwork/Neuron/Neuron.h"

#include <array>

#define CATCH_CONFIG_NO_CPP17_UNCAUGHT_EXCEPTIONS
#include <catch2/catch_all.hpp>

namespace {

    SCENARIO("Convolution layer set inputs", "[layer][convolution][forward]") {
        GIVEN(
         "A convolution layer for an image 5*5, stride = 3 and kernel 3*3") {
            constexpr std::size_t width = 5;
            constexpr std::size_t height = 5;
            constexpr std::size_t stride = 2;
            using SlidingWindow =
             nn::SlidingWindow< width, height, nn::Kernel< 3, 3, stride > >;

            using Pred = nn::NeuralLayer< nn::Neuron, nn::SigmoidFunction, width * height >;
            using ConvolutionLayer =
             nn::ConvolutionLayer< nn::NeuralLayer, nn::Neuron, nn::SigmoidFunction, SlidingWindow >;
            using Ctx = nn::bp::BPContext< float, std::tuple< Pred, ConvolutionLayer > >;
            auto layer = ConvolutionLayer{};
            Ctx ctx;
            for(std::size_t i = 0; i < width * height; ++i) {
                std::get< 0 >(ctx.outputs)[i] = static_cast< float >(i + 1);
            }
            WHEN(
             "input is a grid filled with the increasing sequence of "
             "integers") {
                layer.template calculateOutputs< Ctx::Forward, 1, 0 >(ctx.outputs, ctx);

                THEN("The expected outputs can be described as a following") {
                    std::vector< std::vector< float > > inputs = {
                     {1, 2, 3, 6, 7, 8, 11, 12, 13},
                     {3, 4, 5, 8, 9, 10, 13, 14, 15},
                     {5, 0, 0, 10, 0, 0, 15, 0, 0},
                     {11, 12, 13, 16, 17, 18, 21, 22, 23},
                     {13, 14, 15, 18, 19, 20, 23, 24, 25},
                     {15, 0, 0, 20, 0, 0, 25, 0, 0},
                     {21, 22, 23, 0, 0, 0, 0, 0, 0},
                     {23, 24, 25, 0, 0, 0, 0, 0, 0},
                     {25, 0, 0, 0, 0, 0, 0, 0, 0}};
                    const auto& conn = std::get< 1 >(ctx.connections);
                    for(const auto id : ranges::views::ints(0, 9)) {
                        for(std::size_t s = 0; s < 9; ++s) {
                            const auto* input = nn::outputOf< float >(ctx.outputs, conn[id * 9 + s]);
                            REQUIRE_THAT(input ? *input : 0.f,
                                         Catch::Matchers::WithinRel(inputs[id][s]));
                        }
                    }
                }
            }
        }
    }

} // namespace
