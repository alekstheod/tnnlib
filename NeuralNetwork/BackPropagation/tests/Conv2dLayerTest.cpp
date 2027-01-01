#include "NeuralNetwork/ActivationFunction/IdentityFunction.h"
#include "NeuralNetwork/ActivationFunction/ReluFunction.h"
#include "NeuralNetwork/ActivationFunction/SoftmaxFunction.h"
#include "NeuralNetwork/BackPropagation/BepAlgorithm.h"
#include "NeuralNetwork/NeuralLayer/Conv2dLayer.h"
#include "NeuralNetwork/Perceptron/PerceptronBuilder.h"

#include <array>
#include <cereal/archives/json.hpp>
#include <sstream>
#include <cereal/types/array.hpp>
#include <cereal/types/tuple.hpp>
#include <cereal/types/vector.hpp>

#define CATCH_CONFIG_NO_CPP17_UNCAUGHT_EXCEPTIONS
#include <catch2/catch_all.hpp>

namespace {

    SCENARIO("Conv2d geometry and connections", "[layer][conv2d]") {
        using Config = nn::Conv2d< 2, 3, 4, 3, 2, 2, 1, 1 >;
        REQUIRE(Config::outWidth == 5);
        REQUIRE(Config::outHeight == 4);
        REQUIRE(Config::size == 60);
        REQUIRE(Config::inputs == 8);
        REQUIRE(Config::weightCount == 24);
        REQUIRE(Config::biasCount == 3);

        REQUIRE_FALSE(Config::defaultConnection(1, 0, 0).is_connected());
        REQUIRE(Config::defaultConnection(1, 0, 3) == nn::Connection{0, 0});
        REQUIRE(Config::defaultConnection(1, 0, 7) == nn::Connection{0, 12});

        using Grouped = nn::Conv2d< 4, 4, 4, 4, 2, 2, 2, 0, 2 >;
        REQUIRE(Grouped::outWidth == 2);
        REQUIRE(Grouped::size == 16);
        REQUIRE(Grouped::inputs == 8);
        REQUIRE(Grouped::weightCount == 32);
        REQUIRE(Grouped::defaultConnection(1, 4, 0) == nn::Connection{0, 0});
        REQUIRE(Grouped::defaultConnection(1, 8, 0) == nn::Connection{0, 32});
    }

    SCENARIO("Conv2dLayer forward pass with shared weights", "[layer][conv2d][forward]") {
        using Perceptron = decltype(
            nn::build< float >()
                .input< 9 >().with_neuron< nn::Neuron< nn::IdentityFunction > >()
                .conv2d< 1, 1, 3, 3, 2, 2 >()
                .with_neuron< nn::Neuron< nn::IdentityFunction > >()
                .dense< 1 >().with_neuron< nn::Neuron< nn::IdentityFunction > >()
        )::type;

        nn::bp::BepAlgorithm< Perceptron > algo(0.1f);
        auto& weights = std::get< 1 >(algo.context().weights);
        auto& biases = std::get< 1 >(algo.context().biases);
        for(auto& w : weights) {
            w = 0.f;
        }
        for(auto& b : biases) {
            b = 0.f;
        }
        for(auto& w : std::get< 2 >(algo.context().weights)) {
            w = 0.f;
        }
        std::get< 2 >(algo.context().weights)[0] = 1.f;
        std::get< 2 >(algo.context().biases)[0] = 0.f;
        weights[0] = 1.f;
        weights[1] = 2.f;
        weights[2] = 3.f;
        weights[3] = 4.f;

        std::array< Perceptron::Input, 9 > inputs{};
        for(std::size_t i = 0; i < 9; ++i) {
            inputs[i] = Perceptron::Input{static_cast< float >(i + 1)};
        }
        std::array< float, 1 > output{};
        algo.evaluate(inputs.begin(), inputs.end(), output.begin());
        REQUIRE_THAT(output[0], Catch::Matchers::WithinAbs(1.f + 2 * 2.f + 3 * 4.f + 4 * 5.f, 1e-5f));
    }

    SCENARIO("Conv2dLayer accumulates shared weight gradients", "[layer][conv2d][backward]") {
        using Perceptron = nn::Perceptron<
            float,
            nn::InputLayer< nn::Neuron, nn::IdentityFunction, 9 >,
            nn::Conv2dLayer< 1, 1, 3, 3, 2, 2, 1, 0, 1, nn::IdentityFunction< float > >,
            nn::NeuralLayer< nn::Neuron, nn::IdentityFunction, 1 >
        >;
        nn::bp::BepAlgorithm< Perceptron > algo(0.1f);
        auto& ctx = algo.context();
        for(auto& w : std::get< 1 >(ctx.weights)) {
            w = 0.f;
        }
        for(auto& b : std::get< 1 >(ctx.biases)) {
            b = 0.f;
        }
        const float origW[4]{0.5f, -0.2f, 0.3f, 0.1f};
        for(std::size_t k = 0; k < 4; ++k) {
            std::get< 1 >(ctx.weights)[k] = origW[k];
        }
        std::get< 1 >(ctx.biases)[0] = 0.05f;
        const float origV[4]{0.8f, -0.3f, 0.5f, 0.2f};
        for(std::size_t s = 0; s < 4; ++s) {
            std::get< 2 >(ctx.weights)[s] = origV[s];
        }
        std::get< 2 >(ctx.biases)[0] = -0.1f;

        std::array< Perceptron::Input, 9 > inputs{};
        const std::array< float, 9 > values{1.f, -2.f, 0.5f, 3.f, -1.f, 2.f, -0.5f, 1.5f, 0.f};
        for(std::size_t i = 0; i < 9; ++i) {
            inputs[i] = Perceptron::Input{values[i]};
        }
        algo.executeTrainingStep(
         nn::bp::BepAlgorithm< Perceptron >::Prototype{inputs, {0.7f}},
         [](auto, const auto& delta) { return delta; });

        float conv[4]{};
        for(std::size_t oy = 0; oy < 2; ++oy) {
            for(std::size_t ox = 0; ox < 2; ++ox) {
                const std::size_t n = oy * 2 + ox;
                conv[n] = 0.05f;
                for(std::size_t ky = 0; ky < 2; ++ky) {
                    for(std::size_t kx = 0; kx < 2; ++kx) {
                        conv[n] += values[(oy + ky) * 3 + ox + kx] * origW[ky * 2 + kx];
                    }
                }
            }
        }
        const float denseDelta = conv[0] * origV[0] + conv[1] * origV[1] +
                                 conv[2] * origV[2] + conv[3] * origV[3] - 0.1f - 0.7f;
        const float convDeltas[4]{denseDelta * origV[0], denseDelta * origV[1],
                                  denseDelta * origV[2], denseDelta * origV[3]};
        for(std::size_t k = 0; k < 4; ++k) {
            const std::size_t ky = k / 2;
            const std::size_t kx = k % 2;
            float sum = 0.f;
            for(std::size_t n = 0; n < 4; ++n) {
                sum += convDeltas[n] * values[(n / 2 + ky) * 3 + n % 2 + kx];
            }
            REQUIRE_THAT(std::get< 1 >(ctx.weights)[k],
                         Catch::Matchers::WithinAbs(
                          origW[k] - 0.1f * sum,
                          1e-5f));
        }
    }

    SCENARIO("Conv2dLayer weights survive a JSON roundtrip", "[layer][conv2d][serialization]") {
        using Perceptron = decltype(
            nn::build< float >()
                .input< 4 >().with_neuron< nn::Neuron< nn::IdentityFunction > >()
                .conv2d< 1, 1, 2, 2, 2, 2 >()
                .with_neuron< nn::Neuron< nn::ReluFunction > >()
                .dense< 2 >().with_neuron< nn::Neuron< nn::SoftmaxFunction > >()
        )::type;
        using Algo = nn::bp::BepAlgorithm< Perceptron >;
        Algo algo(0.1f);
        std::get< 1 >(algo.context().weights)[0] = 0.75f;
        std::get< 1 >(algo.context().biases)[0] = -0.25f;

        std::stringstream stream;
        {
            cereal::JSONOutputArchive oa(stream);
            oa(cereal::make_nvp("context", algo.context()));
        }
        Algo reloaded(0.1f);
        {
            cereal::JSONInputArchive ia(stream);
            ia(cereal::make_nvp("context", reloaded.context()));
        }
        REQUIRE_THAT(std::get< 1 >(reloaded.context().weights)[0],
                     Catch::Matchers::WithinAbs(0.75f, 1e-6f));
        REQUIRE_THAT(std::get< 1 >(reloaded.context().biases)[0],
                     Catch::Matchers::WithinAbs(-0.25f, 1e-6f));
    }

} // namespace
