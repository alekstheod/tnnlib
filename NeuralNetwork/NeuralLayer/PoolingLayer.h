#pragma once

#include "NeuralNetwork/NeuralLayer/ConvolutionLayer.h"
#include "NeuralNetwork/Neuron/PoolingNeuron.h"
#include <ConnectionData.h>
#include <array>

namespace nn {

    namespace detail {
        template< typename Internal >
        struct PoolingLayer : private Internal {
            using Internal::begin;
            using Internal::cbegin;
            using Internal::cend;
            using Internal::end;
            using Internal::for_each;
            using Internal::inputs;
            using Internal::size;
            using Internal::operator[];
            using Internal::defaultConnection;
            using Var = typename Internal::Var;

            template< unsigned int inputs >
            using adjust = PoolingLayer;

            template< typename VarType >
            using use = PoolingLayer< typename Internal::template use< VarType > >;

            template< typename Context, std::size_t myIdx, std::size_t predecessorIdx, typename W >
            void calculateOutputs(Context& ctx, const W& wctx) {
                auto& myOutputs = std::get< myIdx >(ctx);
                const auto& connections = std::get< myIdx >(wctx.connections);
                constexpr auto neuronInputs = Internal::inputs();
                std::array< Var, neuronInputs > values{};
                Internal::for_each([&](auto i, auto& neuron) {
                    for(std::size_t s = 0; s < neuronInputs; ++s) {
                        const auto& connection = connections[i.value * neuronInputs + s];
                        if(const Var* input = outputOf< Var >(ctx, connection)) {
                            values[s] = *input;
                        } else {
                            values[s] = Var{};
                        }
                    }
                    myOutputs[i.value] = neuron.calculateOutput(Var{}, std::begin(values), std::end(values));
                });
            }
        };
    } // namespace detail

    template< template< template< template< class > class, class, std::size_t > class, template< class > class, std::size_t size, std::size_t inputsNumber, typename Var = float >
              typename NeuralLayerType,
              template< class >
              class PoolingAlgo,
              typename Grid,
              typename Var = float >
    using PoolingLayer = detail::PoolingLayer<
     detail::ConvolutionLayer< NeuralLayerType< PoolingNeuron, PoolingAlgo, Grid::framesNumber, Grid::K::size >, Grid > >;
} // namespace nn
