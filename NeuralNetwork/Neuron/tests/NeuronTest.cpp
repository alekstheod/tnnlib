#include "NeuralNetwork/Neuron/Neuron.h"
#include "NeuralNetwork/Neuron/RecurrentNeuron.h"
#include "NeuralNetwork/ActivationFunction/SigmoidFunction.h"

#include <array>

#define CATCH_CONFIG_NO_CPP17_UNCAUGHT_EXCEPTIONS
#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

namespace {
    SCENARIO("Neuron output calculation", "[neuron][forward]") {
        GIVEN("Neuron with 3 inputs and sigmoid activation function") {
            nn::Neuron< nn::SigmoidFunction, float, 3 > neuron;
            std::array< float, 3 > dotProducts;
            WHEN("The dot product is 4") {
                dotProducts = {1.f, 1.f, 1.f};
                THEN("The output of the neuron is 1/(1+exp(-4)) -> 0.982") {
                    const auto output = neuron.calculateOutput(4.f,
                                                               dotProducts.begin(),
                                                               dotProducts.end());
                    REQUIRE(output == Catch::Approx(0.982f).margin(0.001));
                }
            }
            WHEN("The dot product is 0") {
                THEN("The output of the neuron is 1/(1+exp(0)) -> 0.5") {
                    const auto output = neuron.calculateOutput(0.f,
                                                               dotProducts.begin(),
                                                               dotProducts.end());
                    REQUIRE(output == Catch::Approx(0.5f).margin(0.001));
                }
            }
            THEN("Neuron exposes its input count") {
                REQUIRE(decltype(neuron)::size() == 3);
            }
        }
        GIVEN("Recurrent neuron with 1 input") {
            nn::RecurrentNeuron< nn::SigmoidFunction, float, 1 > unit;
            WHEN("Provided number of inputs is 1") {
                THEN("Neuron has one more hidden recurrent input") {
                    REQUIRE(unit.size() == 2);
                }
            }
            WHEN("Outputs are calculated") {
                std::array< float, 2 > vals = {0.f, 0.f};
                auto output = unit.calculateOutput(0.5f, std::begin(vals), std::end(vals));
                THEN("the recurrent neuron applies the activation function") {
                    REQUIRE(output == Catch::Approx(1.f / (1.f + std::exp(-0.5f))));
                }
            }
        }
    }
} // namespace
