#include "NeuralNetwork/Kernels/Dot.h"
#include "NeuralNetwork/NeuralLayer/NeuralLayer.h"
#include "NeuralNetwork/BackPropagation/BPContext.h"
#include "NeuralNetwork/ActivationFunction/SigmoidFunction.h"
#include "NeuralNetwork/Neuron/Neuron.h"

#include <array>
#include <tuple>

#define CATCH_CONFIG_NO_CPP17_UNCAUGHT_EXCEPTIONS
#include <catch2/catch_all.hpp>

namespace {

    SCENARIO("Dot kernel connects outputs like outputOf", "[kernel][dot]") {
        GIVEN("Two output layers and a layer with default, skip and disconnected slots") {
            using Pred = nn::NeuralLayer< nn::Neuron, nn::SigmoidFunction, 3 >;
            using Layer = nn::NeuralLayer< nn::Neuron, nn::SigmoidFunction, 2, 3 >;
            using Ctx = nn::bp::BPContext< float, std::tuple< Pred, Layer > >;
            Ctx ctx;
            std::get< 0 >(ctx.outputs) = {0.5f, 0.25f, 0.75f};
            auto& weights = std::get< 1 >(ctx.weights);
            auto& biases = std::get< 1 >(ctx.biases);
            auto& conn = std::get< 1 >(ctx.connections);

            weights = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f};
            biases = {0.05f, -0.02f};
            conn = {nn::connect(0, 0), nn::connect(0, 1), nn::Connection{},
                    nn::connect(0, 2), nn::connect(0, 0), nn::connect(0, 2)};

            std::array< float, 2 > dotProducts{};
            nn::kernel::DotParams< float, Ctx::Forward > params{
             weights.data(),
             biases.data(),
             conn.data(),
             &ctx.outputs,
             2,
             3,
             dotProducts.data()};

            WHEN("dot_cpu is called") {
                nn::kernel::dot_cpu(params);
                THEN("it matches outputOf-based accumulation") {
                    for(std::size_t n = 0; n < 2; ++n) {
                        float expected = biases[n];
                        for(std::size_t s = 0; s < 3; ++s) {
                            if(const float* input =
                                nn::outputOf< float >(ctx.outputs, conn[n * 3 + s])) {
                                expected += *input * weights[n * 3 + s];
                            }
                        }
                        REQUIRE(dotProducts[n] == Catch::Approx(expected));
                    }
                }
            }

#if defined(NN_WITH_HIP)
            WHEN("HIP is available") {
                if(nn::kernel::hip_available()) {
                    std::array< float, 2 > gpuDots{};
                    params.dotProducts = gpuDots.data();
                    nn::kernel::dot(params);
                    THEN("dot matches cpu") {
                        std::array< float, 2 > cpuDots{};
                        params.dotProducts = cpuDots.data();
                        nn::kernel::dot_cpu(params);
                        for(std::size_t n = 0; n < 2; ++n) {
                            REQUIRE(gpuDots[n] == Catch::Approx(cpuDots[n]));
                        }
                    }
                }
            }
#endif
        }
    }

} // namespace
