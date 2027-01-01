#pragma once

#include "NeuralNetwork/NeuralLayer/NeuralLayer.h"

#include <boost/asio/thread_pool.hpp>
#include <boost/asio/post.hpp>

#include <future>

namespace nn {

    namespace detail {

        boost::asio::thread_pool& pool(std::size_t numberOfThreads = 8);

        template< typename Internal >
        struct AsyncNeuralLayer : private Internal {
            using Internal::begin;
            using Internal::cbegin;
            using Internal::cend;
            using Internal::end;
            using Internal::for_each;
            using Internal::defaultConnection;
            using Internal::inputs;
            using Var = typename Internal::Var;
            using Internal::operator[];
            using Internal::size;

            template< template< class > class NewType >
            using wrap =
             AsyncNeuralLayer< typename Internal::template wrap< NewType > >;

            template< unsigned int inputs >
            using adjust =
             AsyncNeuralLayer< typename Internal::template adjust< inputs > >;

            template< typename VarType >
            using use = AsyncNeuralLayer< typename Internal::template use< VarType > >;

            template< typename Context, std::size_t myIdx, std::size_t predecessorIdx, typename W >
            void calculateOutputs(Context& ctx, const W& wctx) {
                auto& myOutputs = std::get< myIdx >(ctx);
                const auto& weights = std::get< myIdx >(wctx.weights);
                const auto& biases = std::get< myIdx >(wctx.biases);
                const auto& connections = std::get< myIdx >(wctx.connections);
                constexpr auto neuronInputs = inputs();

                std::array< Var, size() > dotProducts;
                std::array< std::future< void >, size() > futures;
                utils::for_< size() >([&](auto i) {
                    std::promise< void > promise;
                    futures[i.value] = promise.get_future();
                    boost::asio::post(pool(), [&, idx = i.value, p = std::move(promise)]() mutable {
                        Var dot = biases[idx];
                        for(std::size_t s = 0; s < neuronInputs; ++s) {
                            const auto& connection = connections[idx * neuronInputs + s];
                            if(const Var* input = outputOf< Var >(ctx, connection)) {
                                dot += *input * weights[idx * neuronInputs + s];
                            }
                        }
                        dotProducts[idx] = dot;
                        p.set_value();
                    });
                });

                for(auto& f : futures) {
                    f.get();
                }

                utils::for_< size() >([this, &dotProducts, &myOutputs](auto i) {
                    auto& neuron = (*this)[i.value];
                    myOutputs[i.value] = neuron.calculateOutput(
                     dotProducts[i.value], std::cbegin(dotProducts), std::cend(dotProducts));
                });
            }
        };
    } // namespace detail

    template< template< template< class > class, class, std::size_t > class NeuronType,
              template< class >
              class ActivationFunctionType,
              std::size_t size,
              std::size_t inputsNumber = 2,
              typename Var = float >
    using AsyncNeuralLayer =
     detail::AsyncNeuralLayer< NeuralLayer< NeuronType, ActivationFunctionType, size, inputsNumber > >;
} // namespace nn
