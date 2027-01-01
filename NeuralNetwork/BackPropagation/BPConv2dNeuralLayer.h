#pragma once

#include "NeuralNetwork/BackPropagation/BPContext.h"
#include "NeuralNetwork/BackPropagation/BPNeuralLayer.h"
#include "NeuralNetwork/NeuralLayer/Conv2dLayer.h"

#include <MPL/Algorithm.h>

#include <array>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

namespace nn::bp {

    namespace detail {
        template< typename T >
        inline constexpr bool isConv2dLayerV = false;

        template< typename Config, typename Activation, typename Var >
        inline constexpr bool isConv2dLayerV<
         nn::detail::Conv2dLayer< Config, Activation, Var > > = true;

        template< typename Config, typename Activation, typename Var >
        inline constexpr bool isConv2dLayerV<
         nn::bp::BPNeuralLayer< nn::detail::Conv2dLayer< Config, Activation, Var > > > = true;

        template< typename >
        struct LayersOf;

        template< typename Var, typename... Layers >
        struct LayersOf< BPContext< Var, std::tuple< Layers... > > > {
            using type = std::tuple< Layers... >;
        };
    } // namespace detail

    template< typename Config, typename ActivationFunc, typename VarType >
    struct BPNeuralLayer< nn::detail::Conv2dLayer< Config, ActivationFunc, VarType > >
     : private nn::detail::Conv2dLayer< Config, ActivationFunc, VarType > {
        using Base = nn::detail::Conv2dLayer< Config, ActivationFunc, VarType >;
        using Var = typename Base::Var;
        using ActivationFunctions = typename Base::ActivationFunctions;
        using ConfigType = Config;
        static constexpr bool isConv2d = true;

        static constexpr std::size_t size() { return Base::size(); }
        static constexpr std::size_t inputs() { return Base::inputs(); }
        static constexpr std::size_t weightCount() { return Base::weightCount(); }
        static constexpr std::size_t biasCount() { return Base::biasCount(); }
        static constexpr std::size_t spatialSize = Config::spatialSize;
        static constexpr std::size_t kernelWidth = Config::kernelWidth;
        static constexpr std::size_t kernelSize = Config::kernelSize;

        static constexpr std::size_t weightIndex(std::size_t oc, std::size_t ic,
                                                 std::size_t ky, std::size_t kx) {
            return Config::weightIndex(oc, ic, ky, kx);
        }

        static constexpr Connection defaultConnection(std::size_t layerIdx,
                                                      std::size_t neuron,
                                                      std::size_t slot) {
            return Config::defaultConnection(layerIdx, neuron, slot);
        }

        template< typename VarNew >
        using use = BPNeuralLayer< typename Base::template use< VarNew > >;

        template< std::size_t inputsCount >
        using adjust = BPNeuralLayer;

        using Base::calculateOutputs;

      private:
        ActivationFunctions m_activationFunctions{};

      public:
        ActivationFunctions& activationFunctions() {
            return m_activationFunctions;
        }

        const ActivationFunctions& activationFunctions() const {
            return m_activationFunctions;
        }

        BPNeuralLayer() = default;

        template< typename... Args >
        BPNeuralLayer(Args&&... args) : Base(std::forward< Args >(args)...) {}

        template< typename BPCtx, std::size_t myIdx, typename Prototype, typename MomentumFunc >
        void calculateDeltas(BPCtx& ctx, const Prototype& prototype, MomentumFunc momentum) {
            auto& outputFunc = std::get< 0 >(m_activationFunctions);
            auto& outputs = std::get< myIdx >(ctx.outputs);
            auto& deltas = std::get< myIdx >(ctx.deltas);
            for(std::size_t neuron = 0; neuron < size(); ++neuron) {
                deltas[neuron] = momentum(deltas[neuron],
                                          outputFunc.delta(outputs[neuron],
                                                           std::get< 1 >(prototype)[neuron]));
            }
        }

        template< typename BPCtx, std::size_t myIdx >
        void calculateWeights(BPCtx& ctx, const Var& learningRate) {
            auto& deltas = std::get< myIdx >(ctx.deltas);
            auto& weights = std::get< myIdx >(ctx.weights);
            auto& biases = std::get< myIdx >(ctx.biases);
            const auto& outputs = ctx.outputs;
            for(std::size_t neuron = 0; neuron < size(); ++neuron) {
                const Var delta = deltas[neuron];
                const std::size_t oc = neuron / spatialSize;
                biases[oc] -= learningRate * delta;
                for(std::size_t slot = 0; slot < inputs(); ++slot) {
                    const auto conn = defaultConnection(myIdx, neuron, slot);
                    if(const Var* input = outputOf< Var >(outputs, conn)) {
                        const std::size_t k = slot % kernelSize;
                        weights[weightIndex(oc, slot / kernelSize, k / kernelWidth,
                                            k % kernelWidth)] -= learningRate * (*input) * delta;
                    }
                }
            }
        }

        template< typename BPCtx, std::size_t myIdx >
        void accumulateGradients(BPCtx& ctx) {
            auto& deltas = std::get< myIdx >(ctx.deltas);
            auto& weightGrads = std::get< myIdx >(ctx.weightGradients);
            auto& biasGrads = std::get< myIdx >(ctx.biasGradients);
            const auto& outputs = ctx.outputs;
            for(std::size_t neuron = 0; neuron < size(); ++neuron) {
                const Var delta = deltas[neuron];
                const std::size_t oc = neuron / spatialSize;
                biasGrads[oc] += delta;
                for(std::size_t slot = 0; slot < inputs(); ++slot) {
                    const auto conn = defaultConnection(myIdx, neuron, slot);
                    if(const Var* input = outputOf< Var >(outputs, conn)) {
                        const std::size_t k = slot % kernelSize;
                        weightGrads[weightIndex(oc, slot / kernelSize, k / kernelWidth,
                                                k % kernelWidth)] += (*input) * delta;
                    }
                }
            }
        }

        template< typename BPCtx, std::size_t myIdx >
        void applyGradients(BPCtx& ctx, const Var& learningRate) {
            auto& weightGrads = std::get< myIdx >(ctx.weightGradients);
            auto& biasGrads = std::get< myIdx >(ctx.biasGradients);
            auto& weights = std::get< myIdx >(ctx.weights);
            auto& biases = std::get< myIdx >(ctx.biases);
            for(std::size_t i = 0; i < weightCount(); ++i) {
                weights[i] -= learningRate * weightGrads[i];
                weightGrads[i] = Var{};
            }
            for(std::size_t c = 0; c < biasCount(); ++c) {
                biases[c] -= learningRate * biasGrads[c];
                biasGrads[c] = Var{};
            }
        }

        template< typename BPCtx, std::size_t myIdx, typename MomentumFunc >
        void calculateHiddenDeltas(BPCtx& ctx, MomentumFunc momentum) {
            using Layers = typename detail::LayersOf< std::decay_t< BPCtx > >::type;
            constexpr auto numLayers = std::tuple_size_v< Layers >;
            auto& outputFunc = std::get< 0 >(m_activationFunctions);
            auto& currentDeltas = std::get< myIdx >(ctx.deltas);
            auto& currentOutputs = std::get< myIdx >(ctx.outputs);
            std::array< Var, size() > sums{};
            utils::for_< numLayers >([&](auto src) {
                constexpr std::size_t srcIdx = src.value;
                if constexpr(srcIdx > myIdx) {
                    using SrcLayer = std::tuple_element_t< srcIdx, Layers >;
                    const auto& srcDeltas = std::get< srcIdx >(ctx.deltas);
                    const auto& srcWeights = std::get< srcIdx >(ctx.weights);
                    if constexpr(detail::isConv2dLayerV< SrcLayer >) {
                        for(std::size_t n = 0; n < SrcLayer::size(); ++n) {
                            const std::size_t oc = n / SrcLayer::spatialSize;
                            for(std::size_t slot = 0; slot < SrcLayer::inputs(); ++slot) {
                                const auto conn = SrcLayer::defaultConnection(srcIdx, n, slot);
                                if(conn.layer == myIdx && conn.neuron < size()) {
                                    const std::size_t k = slot % SrcLayer::kernelSize;
                                    sums[conn.neuron] +=
                                     srcDeltas[n] * srcWeights[SrcLayer::weightIndex(
                                         oc, slot / SrcLayer::kernelSize,
                                         k / SrcLayer::kernelWidth, k % SrcLayer::kernelWidth)];
                                }
                            }
                        }
                    } else {
                        const auto& srcConnections = std::get< srcIdx >(ctx.connections);
                        const auto srcInputs = srcWeights.size() / srcDeltas.size();
                        for(std::size_t j = 0; j < srcDeltas.size(); ++j) {
                            for(std::size_t s = 0; s < srcInputs; ++s) {
                                const auto& conn = srcConnections[j * srcInputs + s];
                                if(conn.layer == myIdx && conn.neuron < size()) {
                                    sums[conn.neuron] +=
                                     srcDeltas[j] * srcWeights[j * srcInputs + s];
                                }
                            }
                        }
                    }
                }
            });
            for(std::size_t i = 0; i < size(); ++i) {
                currentDeltas[i] = momentum(currentDeltas[i],
                                            sums[i] * outputFunc.derivate(currentOutputs[i]));
            }
        }
    };

} // namespace nn::bp
