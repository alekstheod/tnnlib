#pragma once

#include "NeuralNetwork/Utils/Utils.h"

#include <MPL/Tuple.h>
#include <MPL/Algorithm.h>
#include <MPL/TypeTraits.h>

#include <ConnectionData.h>

#include <tuple>
#include <utility>

namespace nn {

    namespace detail {
        template< typename Var, typename... Layers >
        struct Perceptron;

        template< typename Var, typename... Layers >
        static constexpr auto perceptron(std::tuple< Layers... >)
         -> Perceptron< Var, Layers... >;

        template< template< class > class Wrapper, typename... Layers >
        constexpr auto wrap_layers(std::tuple< Layers... >)
         -> std::tuple< Wrapper< Layers >... >;

        template< typename Var, typename... L >
        struct Perceptron {
            using VarType = Var;

          private:
            using TmplLayers = std::tuple< typename L::template use< Var >... >;

          public:
            using InputLayerType = utils::front_t< TmplLayers >;

            static constexpr auto size() {
                return sizeof...(L);
            }

            static constexpr auto inputs() {
                return InputLayerType::size();
            }

            using Layers = typename mpl::rebindInputs< TmplLayers >::type;

            using OutputLayerType =
             typename std::tuple_element< size() - 1, Layers >::type;

            static constexpr auto outputs() {
                return OutputLayerType::size();
            }

            template< template< class > typename Layer >
            using wrap =
             decltype(perceptron< Var >(wrap_layers< Layer >(std::declval< Layers >())));

            template< typename T >
            using use = decltype(perceptron< T >(std::declval< Layers >()));

            using Input = typename InputLayerType::Input;
            using Context = std::tuple< std::array< Var, L::size() >... >;

            template< typename Tup >
            struct WeightsFor;

            template< typename... Ts >
            struct WeightsFor< std::tuple< Ts... > > {
                using WeightsContext = std::tuple< std::array< Var, Ts::size() * Ts::inputs() >... >;
                using BiasesContext = std::tuple< std::array< Var, Ts::size() >... >;
                using ConnectionsContext = std::tuple< std::array< Connection, Ts::size() * Ts::inputs() >... >;
            };

            using ContextTraits = WeightsFor< Layers >;
            using WeightsContext = typename ContextTraits::WeightsContext;
            using BiasesContext = typename ContextTraits::BiasesContext;
            using ConnectionsContext = typename ContextTraits::ConnectionsContext;

            struct Weights {
                WeightsContext weights{};
                BiasesContext biases{};
                ConnectionsContext connections{ defaultConnections() };

                static ConnectionsContext defaultConnections() {
                    ConnectionsContext result{};
                    init(result, std::make_index_sequence<sizeof...(L)>{});
                    return result;
                }

                template< std::size_t... Is >
                static void init(ConnectionsContext& result, std::index_sequence<Is...>) {
                    (initLayer<Is>(result), ...);
                }

                template< std::size_t LayerIdx >
                static void initLayer(ConnectionsContext& result) {
                    using Layer = std::tuple_element_t<LayerIdx, Layers>;
                    constexpr auto numInputs = Layer::inputs();
                    auto& layer = std::get<LayerIdx>(result);
                    for(std::size_t n = 0; n < Layer::size(); ++n) {
                        for(std::size_t s = 0; s < numInputs; ++s) {
                            layer[n * numInputs + s] = Layer::defaultConnection(LayerIdx, n, s);
                        }
                    }
                }
            };

          private:
            Layers m_layers;
            Context m_context;

            static_assert(std::tuple_size< Layers >::value > 1,
                          "Invalid number of layers, at least two layers need "
                          "to be set");

          public:
            Layers& layers() {
                return m_layers;
            }

            Context& context() {
                return m_context;
            }

            const Context& context() const {
                return m_context;
            }

            template< typename Iterator, typename OutputIterator, typename Ctx >
            void evaluate(Iterator begin, Iterator end, OutputIterator out, Ctx& ctx) {
                constexpr auto featuresPerInput = InputLayerType::inputs();
                std::array< Var, inputs() * featuresPerInput > features{};
                std::size_t inputId = 0;
                while(begin != end) {
                    for(std::size_t featureIdx = 0; featureIdx < begin->value.size();
                        ++featureIdx) {
                        features[inputId * featuresPerInput + featureIdx] = begin->value[featureIdx];
                    }
                    ++inputId;
                    ++begin;
                }

                auto& inputLayer = std::get< 0 >(m_layers);
                inputLayer.template calculateInputOutputs< Context, 0 >(m_context, features);

                utils::for_< size() - 1U >([this, &ctx](auto i) {
                    auto& layer = utils::get< i.value + 1 >(m_layers);
                    layer.template calculateOutputs< decltype(m_context), i.value + 1, i.value >(
                     m_context, ctx);
                });

                auto& outputCtx = std::get< size() - 1U >(m_context);
                for(const auto& val : outputCtx) {
                    *out = val;
                    ++out;
                }
            }

            template< typename Iterator, typename OutputIterator >
            void evaluate(Iterator begin, Iterator end, OutputIterator out) {
                Weights ctx{};
                evaluate(begin, end, out, ctx);
            }
        };
    } // namespace detail

    template< typename Var, typename... NeuralLayers >
    using Perceptron = detail::Perceptron< Var, NeuralLayers... >;
} // namespace nn
