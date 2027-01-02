#include "NeuralNetwork/Kernels/Update.h"
#include "NeuralNetwork/NeuralLayer/NeuralLayer.h"
#include "NeuralNetwork/BackPropagation/BPContext.h"
#include "NeuralNetwork/ActivationFunction/SigmoidFunction.h"
#include "NeuralNetwork/Neuron/Neuron.h"

#include <array>
#include <tuple>

#define CATCH_CONFIG_NO_CPP17_UNCAUGHT_EXCEPTIONS
#include <catch2/catch_all.hpp>

namespace {

    using Pred = nn::NeuralLayer< nn::Neuron, nn::SigmoidFunction, 3 >;
    using Layer = nn::NeuralLayer< nn::Neuron, nn::SigmoidFunction, 2, 3 >;
    using Ctx = nn::bp::BPContext< float, std::tuple< Pred, Layer > >;

    void setUpContext(Ctx& ctx) {
        std::get< 0 >(ctx.outputs) = {0.5f, 0.25f, 0.75f};
        std::get< 1 >(ctx.weights) = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f};
        std::get< 1 >(ctx.biases) = {0.05f, -0.02f};
        std::get< 1 >(ctx.deltas) = {0.5f, -1.0f};
        std::get< 1 >(ctx.connections) = {nn::connect(0, 0), nn::connect(0, 1), nn::Connection{},
                                          nn::connect(0, 2), nn::connect(0, 0), nn::connect(0, 2)};
    }

    SCENARIO("calc_weights applies the SGD update like the layer did", "[kernel][update]") {
        GIVEN("a layer with one disconnected slot") {
            Ctx ctx;
            setUpContext(ctx);
            auto& weights = std::get< 1 >(ctx.weights);
            auto& biases = std::get< 1 >(ctx.biases);
            const auto& deltas = std::get< 1 >(ctx.deltas);
            const auto& conn = std::get< 1 >(ctx.connections);
            const float lr = 0.1f;

            const auto oldWeights = weights;
            const auto oldBiases = biases;

            WHEN("calc_weights is called") {
                nn::kernel::calc_weights< float >(
                 nn::kernel::CalcWeightsParams< float, Ctx::Forward >{weights.data(),
                                                                      biases.data(),
                                                                      conn.data(),
                                                                      &ctx.outputs,
                                                                      deltas.data(),
                                                                      2,
                                                                      3,
                                                                      lr});
                THEN("each connected weight and bias moves by -lr * input * delta") {
                    for(std::size_t n = 0; n < 2; ++n) {
                        for(std::size_t s = 0; s < 3; ++s) {
                            float expected = oldWeights[n * 3 + s];
                            if(const float* input = nn::outputOf< float >(ctx.outputs, conn[n * 3 + s])) {
                                expected -= lr * (*input) * deltas[n];
                            }
                            REQUIRE(weights[n * 3 + s] == Catch::Approx(expected));
                        }
                        REQUIRE(biases[n] == Catch::Approx(oldBiases[n] - lr * deltas[n]));
                    }
                }
                THEN("the disconnected slot keeps its weight") {
                    REQUIRE(weights[2] == Catch::Approx(oldWeights[2]));
                }
            }
        }
    }

    SCENARIO("accumulate_gradients and apply_gradients implement the batch step", "[kernel][update]") {
        GIVEN("a layer with zeroed gradients") {
            Ctx ctx;
            setUpContext(ctx);
            auto& weights = std::get< 1 >(ctx.weights);
            auto& biases = std::get< 1 >(ctx.biases);
            auto& weightGrads = std::get< 1 >(ctx.weightGradients);
            auto& biasGrads = std::get< 1 >(ctx.biasGradients);
            const auto& deltas = std::get< 1 >(ctx.deltas);
            const auto& conn = std::get< 1 >(ctx.connections);
            const float lr = 0.1f;

            const auto oldWeights = weights;
            const auto oldBiases = biases;

            WHEN("gradients are accumulated twice and then applied") {
                nn::kernel::AccumulateGradientsParams< float, Ctx::Forward > acc{
                 conn.data(), &ctx.outputs, deltas.data(), weightGrads.data(), biasGrads.data(), 2, 3};
                nn::kernel::accumulate_gradients(acc);
                nn::kernel::accumulate_gradients(acc);

                THEN("the accumulated gradients are twice input * delta") {
                    for(std::size_t n = 0; n < 2; ++n) {
                        for(std::size_t s = 0; s < 3; ++s) {
                            float expected = 0.f;
                            if(const float* input = nn::outputOf< float >(ctx.outputs, conn[n * 3 + s])) {
                                expected = 2.f * (*input) * deltas[n];
                            }
                            REQUIRE(weightGrads[n * 3 + s] == Catch::Approx(expected));
                        }
                        REQUIRE(biasGrads[n] == Catch::Approx(2.f * deltas[n]));
                    }
                }

                AND_WHEN("apply_gradients is called") {
                    nn::kernel::apply_gradients< float >(nn::kernel::ApplyGradientsParams< float >{
                     weights.data(), biases.data(), weightGrads.data(), biasGrads.data(), 2, 3, lr});
                    THEN("weights move by -lr * gradient and gradients are reset") {
                        for(std::size_t n = 0; n < 2; ++n) {
                            for(std::size_t s = 0; s < 3; ++s) {
                                float expected = oldWeights[n * 3 + s];
                                if(const float* input = nn::outputOf< float >(ctx.outputs, conn[n * 3 + s])) {
                                    expected -= lr * 2.f * (*input) * deltas[n];
                                }
                                REQUIRE(weights[n * 3 + s] == Catch::Approx(expected));
                                REQUIRE(weightGrads[n * 3 + s] == 0.f);
                            }
                            REQUIRE(biases[n] == Catch::Approx(oldBiases[n] - lr * 2.f * deltas[n]));
                            REQUIRE(biasGrads[n] == 0.f);
                        }
                    }
                }
            }
        }
    }

} // namespace
