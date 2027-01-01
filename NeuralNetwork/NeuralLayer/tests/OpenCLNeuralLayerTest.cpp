#include "NeuralNetwork/NeuralLayer/OpenCL/OpenCLNeuralLayer.h"
#include "NeuralNetwork/NeuralLayer/NeuralLayer.h"
#include "NeuralNetwork/BackPropagation/BPContext.h"
#include "NeuralNetwork/ActivationFunction/TanhFunction.h"
#include "NeuralNetwork/Neuron/Neuron.h"

#include <array>

#define CATCH_CONFIG_NO_CPP17_UNCAUGHT_EXCEPTIONS
#include <catch2/catch_all.hpp>

namespace {
    bool opencl_available = nn::detail::isOpenCLAvailable();

    SCENARIO("OpenCLNeuralLayer compared to regular NeuralLayer",
             "[layer][opencl][forward]") {
        if(!opencl_available) {
            SKIP("OpenCL not available");
        }
        GIVEN(
         "A OpenCLNeuralLayer layer with 2 neurons and 2 inputs as well as a "
         "regular layer with the same topology") {
            using Pred = nn::NeuralLayer< nn::Neuron, nn::TanhFunction, 2 >;
            using Layer = nn::NeuralLayer< nn::Neuron, nn::TanhFunction, 2, 2 >;
            using OpenCL = nn::OpenCLNeuralLayer< nn::Neuron, nn::TanhFunction, 2, 2 >;
            using Ctx = nn::bp::BPContext< float, std::tuple< Pred, Layer > >;
            using OclCtx = nn::bp::BPContext< float, std::tuple< Pred, OpenCL > >;

            Layer regularLayer;
            OpenCL openClLayer;
            Ctx regCtx;
            OclCtx openclCtx;
            std::get< 0 >(regCtx.outputs) = {0.1f, 0.2f};
            std::get< 0 >(openclCtx.outputs) = {0.1f, 0.2f};
            std::get< 1 >(regCtx.weights) = {0.5f, 0.5f, 0.5f, 0.5f};
            std::get< 1 >(openclCtx.weights) = {0.5f, 0.5f, 0.5f, 0.5f};
            std::get< 1 >(regCtx.biases) = {0.25f, 0.25f};
            std::get< 1 >(openclCtx.biases) = {0.25f, 0.25f};

            WHEN("The weights and the inputs of both layers are identical") {
                THEN("The output is of both layers identical") {
                    regularLayer.template calculateOutputs< Ctx::Forward, 1, 0 >(regCtx.outputs, regCtx);
                    openClLayer.template calculateOutputs< OclCtx::Forward, 1, 0 >(openclCtx.outputs, openclCtx);
                    for(std::size_t i = 0; i < 2; ++i) {
                        REQUIRE_THAT(std::get< 1 >(regCtx.outputs)[i],
                                     Catch::Matchers::WithinRel(std::get< 1 >(openclCtx.outputs)[i]));
                    }
                }
            }
        }
    }
} // namespace
