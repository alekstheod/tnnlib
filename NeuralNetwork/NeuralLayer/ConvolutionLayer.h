#pragma once

#include <ConnectionData.h>

#include <MPL/Tuple.h>

#include <cstddef>
#include <tuple>
#include <utility>

namespace nn {

    template< std::size_t w, std::size_t h, std::size_t s >
    struct Kernel {
        static constexpr std::size_t width = w;
        static constexpr std::size_t height = h;
        static constexpr std::size_t stride = s;
        static constexpr std::size_t size = w * h;
    };

    template< std::size_t Width, std::size_t Height, typename Kernel_ >
    struct SlidingWindow {
        using K = Kernel_;
        static constexpr std::size_t gridWidth = Width;
        static constexpr std::size_t gridHeight = Height;
        static constexpr std::size_t windowsPerRow =
            (gridWidth + K::stride - 1) / K::stride;
        static constexpr std::size_t windowsPerCol =
            (gridHeight + K::stride - 1) / K::stride;
        static constexpr std::size_t framesNumber = windowsPerRow * windowsPerCol;
        static constexpr std::size_t width = gridWidth;
        static constexpr std::size_t height = gridHeight;
        static constexpr std::size_t size = width * height;

        static bool contains(std::size_t inputId, std::size_t windowId) {
            const std::size_t winX = (windowId % windowsPerRow) * K::stride;
            const std::size_t winY = (windowId / windowsPerRow) * K::stride;
            const std::size_t inX = inputId % gridWidth;
            const std::size_t inY = inputId / gridWidth;
            return (inX >= winX && inX < winX + K::width &&
                    inY >= winY && inY < winY + K::height);
        }

        static std::size_t localize(std::size_t inputId, std::size_t windowId) {
            const std::size_t winX = (windowId % windowsPerRow) * K::stride;
            const std::size_t winY = (windowId / windowsPerRow) * K::stride;
            const std::size_t inX = inputId % gridWidth;
            const std::size_t inY = inputId / gridWidth;
            return (inY - winY) * K::width + (inX - winX);
        }

        static constexpr Connection connection(std::size_t layerIdx,
                                     std::size_t windowId,
                                     std::size_t slot) {
            if(layerIdx == 0) {
                return {};
            }
            const std::size_t winX = (windowId % windowsPerRow) * K::stride;
            const std::size_t winY = (windowId / windowsPerRow) * K::stride;
            const std::size_t inX = winX + (slot % K::width);
            const std::size_t inY = winY + (slot / K::width);
            if(inX >= gridWidth || inY >= gridHeight) {
                return {};
            }
            return Connection{layerIdx - 1, inY * gridWidth + inX};
        }
    };

    namespace detail {
        template< typename Internal, typename Grid >
        class ConvolutionLayer : private Internal {
          public:
            using Var = typename Internal::Var;
            using ActivationFunctions = typename Internal::ActivationFunctions;
            using Internal::begin;
            using Internal::cbegin;
            using Internal::cend;
            using Internal::end;
            using Internal::size;
            using Internal::operator[];
            using Internal::for_each;
            using Internal::inputs;

            // We can't adjust this layer as the
            // number of inputs and neurons depends
            // on the convolution grid and frame sizes
            template< unsigned int inputs >
            using adjust = ConvolutionLayer;

            template< typename VarType >
            using use =
             ConvolutionLayer< typename Internal::template use< VarType >, Grid >;

            /// Default source of input slot `slot` of neuron `neuron`: by
            /// default a kernel slot reads the predecessor output located at
            /// the position this slot covers in the sliding window.
            static constexpr Connection defaultConnection(std::size_t layerIdx,
                                                          std::size_t neuron,
                                                          std::size_t slot) {
                return Grid::connection(layerIdx, neuron, slot);
            }

            template< template< class > typename NewType >
            using wrap =
             ConvolutionLayer< typename Internal::template wrap< NewType >, Grid >;

            template< typename Context, std::size_t myIdx, std::size_t predecessorIdx, typename W >
            void calculateOutputs(Context& ctx, const W& wctx) {
                auto& myOutputs = std::get< myIdx >(ctx);
                const auto& weights = std::get< myIdx >(wctx.weights);
                const auto& biases = std::get< myIdx >(wctx.biases);
                const auto& connections = std::get< myIdx >(wctx.connections);
                constexpr auto neuronInputs = Internal::inputs();
                std::array< Var, size() > dotProducts;
                Internal::for_each([&](auto i, auto&) {
                    Var dot = biases[i.value];
                    for(std::size_t s = 0; s < neuronInputs; ++s) {
                        const auto& connection = connections[i.value * neuronInputs + s];
                        if(const Var* input = outputOf< Var >(ctx, connection)) {
                            dot += *input * weights[i.value * neuronInputs + s];
                        }
                    }
                    dotProducts[i.value] = dot;
                });
                Internal::for_each([&](auto i, auto& neuron) {
                    myOutputs[i.value] = neuron.calculateOutput(
                     dotProducts[i.value], std::cbegin(dotProducts), std::cend(dotProducts));
                });
            }
        };
    } // namespace detail

    template< template< template< template< class > class, class, std::size_t > class NeuronType,
                        template< class > class ActivationFunctionType,
                        std::size_t size,
                        std::size_t inputsNumber = 2,
                        typename Var = float > typename NeuralLayerType,
              template< template< class > class, class, std::size_t > typename NeuronType,
              template< class > class ActivationFunctionType,
              typename Grid,
              typename Var = float >
    using ConvolutionLayer =
     detail::ConvolutionLayer< NeuralLayerType< NeuronType, ActivationFunctionType, Grid::framesNumber, Grid::K::size >, Grid >;

} // namespace nn
