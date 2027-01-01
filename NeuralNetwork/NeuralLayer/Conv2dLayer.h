#pragma once

#include <ConnectionData.h>
#include "NeuralNetwork/ActivationFunction/SigmoidFunction.h"

#include <array>
#include <cstddef>
#include <tuple>
#include <utility>

namespace nn {

    template< std::size_t InC, std::size_t OutC, std::size_t Width, std::size_t Height,
              std::size_t KWidth, std::size_t KHeight, std::size_t Stride = 1,
              std::size_t Padding = 0, std::size_t Groups = 1 >
    struct Conv2d {
        static_assert(InC % Groups == 0 && OutC % Groups == 0,
                      "Channels must be divisible by groups");
        static_assert(KWidth > 0 && KHeight > 0 && Stride > 0 && Width > 0 && Height > 0,
                      "Invalid convolution geometry");
        static_assert(Width + 2 * Padding >= KWidth && Height + 2 * Padding >= KHeight,
                      "Kernel exceeds padded input");

        static constexpr std::size_t inChannels = InC;
        static constexpr std::size_t outChannels = OutC;
        static constexpr std::size_t width = Width;
        static constexpr std::size_t height = Height;
        static constexpr std::size_t kernelWidth = KWidth;
        static constexpr std::size_t kernelHeight = KHeight;
        static constexpr std::size_t stride = Stride;
        static constexpr std::size_t padding = Padding;
        static constexpr std::size_t groups = Groups;
        static constexpr std::size_t inChannelsPerGroup = InC / Groups;
        static constexpr std::size_t outChannelsPerGroup = OutC / Groups;
        static constexpr std::size_t outWidth =
         (Width + 2 * Padding - KWidth) / Stride + 1;
        static constexpr std::size_t outHeight =
         (Height + 2 * Padding - KHeight) / Stride + 1;
        static constexpr std::size_t kernelSize = KHeight * KWidth;
        static constexpr std::size_t spatialSize = outHeight * outWidth;
        static constexpr std::size_t size = OutC * spatialSize;
        static constexpr std::size_t inputs = inChannelsPerGroup * kernelSize;
        static constexpr std::size_t weightCount = OutC * inputs;
        static constexpr std::size_t biasCount = OutC;
        static constexpr bool isConv2d = true;

        static constexpr std::size_t neuronIndex(std::size_t oc, std::size_t oy,
                                                 std::size_t ox) {
            return (oc * outHeight + oy) * outWidth + ox;
        }

        static constexpr std::size_t weightIndex(std::size_t oc, std::size_t ic,
                                                 std::size_t ky, std::size_t kx) {
            return (oc * inChannelsPerGroup + ic) * kernelSize + ky * KWidth + kx;
        }

        static constexpr Connection defaultConnection(std::size_t layerIdx,
                                                      std::size_t neuron,
                                                      std::size_t slot) {
            if(layerIdx == 0) {
                return {};
            }
            const std::size_t oc = neuron / spatialSize;
            const std::size_t spatial = neuron % spatialSize;
            const std::size_t oy = spatial / outWidth;
            const std::size_t ox = spatial % outWidth;
            const std::size_t ic = slot / kernelSize;
            const std::size_t k = slot % kernelSize;
            const std::size_t ky = k / KWidth;
            const std::size_t kx = k % KWidth;
            const std::size_t iy = oy * Stride + ky;
            const std::size_t ix = ox * Stride + kx;
            if(iy < Padding || iy >= Height + Padding ||
               ix < Padding || ix >= Width + Padding) {
                return {};
            }
            const std::size_t inC = (oc / outChannelsPerGroup) * inChannelsPerGroup + ic;
            return Connection{layerIdx - 1,
                              (inC * Height + (iy - Padding)) * Width + (ix - Padding)};
        }
    };

    namespace detail {
        template< typename Config, typename ActivationFunc, typename VarType >
        struct Conv2dLayer {
            using ConfigType = Config;
            using Var = VarType;
            using ActivationFunctions = std::tuple< ActivationFunc >;
            using Activation = ActivationFunc;

            template< typename VarNew >
            using use = Conv2dLayer< Config, typename ActivationFunc::template use< VarNew >, VarNew >;

            template< unsigned int inputs >
            struct Adjust {
                static_assert(inputs == Config::inChannels * Config::width * Config::height,
                              "Conv2dLayer input size must equal inChannels * width * height");
                using type = Conv2dLayer;
            };

            template< unsigned int inputs >
            using adjust = typename Adjust< inputs >::type;

            template< typename N >
            using with_neuron = Conv2dLayer< Config, typename N::OutputFunction, Var >;

            static constexpr std::size_t size() {
                return Config::size;
            }

            static constexpr std::size_t inputs() {
                return Config::inputs;
            }

            static constexpr std::size_t weightCount() {
                return Config::weightCount;
            }

            static constexpr std::size_t biasCount() {
                return Config::biasCount;
            }

            static constexpr Connection defaultConnection(std::size_t layerIdx,
                                                          std::size_t neuron,
                                                          std::size_t slot) {
                return Config::defaultConnection(layerIdx, neuron, slot);
            }

            template< typename Context, std::size_t myIdx, std::size_t predecessorIdx >
            void calculateOutputs(Context& ctx) {
                const auto& prev = std::get< predecessorIdx >(ctx);
                auto& out = std::get< myIdx >(ctx);
                std::array< Var, size() > dotProducts{};
                for(std::size_t neuron = 0; neuron < size(); ++neuron) {
                    const std::size_t oc = neuron / Config::spatialSize;
                    Var dot = m_biases[oc];
                    for(std::size_t slot = 0; slot < inputs(); ++slot) {
                        const auto conn = defaultConnection(myIdx, neuron, slot);
                        if(const Var* input = outputOf< Var >(prev, conn)) {
                            dot += (*input) * m_weights[Config::weightIndex(
                                oc, slot / Config::kernelSize,
                                (slot % Config::kernelSize) / Config::kernelWidth,
                                slot % Config::kernelWidth)];
                        }
                    }
                    dotProducts[neuron] = dot;
                }
                for(std::size_t neuron = 0; neuron < size(); ++neuron) {
                    out[neuron] = m_activation.calculate(dotProducts[neuron],
                                                         std::cbegin(dotProducts),
                                                         std::cend(dotProducts));
                }
            }

            template< typename Context, std::size_t myIdx, std::size_t predecessorIdx, typename W >
            void calculateOutputs(Context& ctx, const W& wctx) {
                const auto& prev = std::get< predecessorIdx >(ctx);
                auto& out = std::get< myIdx >(ctx);
                const auto& weights = std::get< myIdx >(wctx.weights);
                const auto& biases = std::get< myIdx >(wctx.biases);
                std::array< Var, size() > dotProducts{};
                for(std::size_t neuron = 0; neuron < size(); ++neuron) {
                    const std::size_t oc = neuron / Config::spatialSize;
                    Var dot = biases[oc];
                    for(std::size_t slot = 0; slot < inputs(); ++slot) {
                        const auto conn = defaultConnection(myIdx, neuron, slot);
                        if(const Var* input = outputOf< Var >(prev, conn)) {
                            dot += (*input) * weights[Config::weightIndex(
                                oc, slot / Config::kernelSize,
                                (slot % Config::kernelSize) / Config::kernelWidth,
                                slot % Config::kernelWidth)];
                        }
                    }
                    dotProducts[neuron] = dot;
                }
                for(std::size_t neuron = 0; neuron < size(); ++neuron) {
                    out[neuron] = m_activation.calculate(dotProducts[neuron],
                                                         std::cbegin(dotProducts),
                                                         std::cend(dotProducts));
                }
            }

            void setWeights(const std::array< Var, Config::weightCount >& weights) {
                m_weights = weights;
            }

            void setBiases(const std::array< Var, Config::biasCount >& biases) {
                m_biases = biases;
            }

          private:
            ActivationFunc m_activation{};
            std::array< Var, Config::weightCount > m_weights{};
            std::array< Var, Config::biasCount > m_biases{};
        };
    } // namespace detail

    template< std::size_t InC, std::size_t OutC, std::size_t Width, std::size_t Height,
              std::size_t KWidth, std::size_t KHeight, std::size_t Stride = 1,
              std::size_t Padding = 0, std::size_t Groups = 1,
              typename ActivationFunc = SigmoidFunction< float > >
    using Conv2dLayer =
     detail::Conv2dLayer< Conv2d< InC, OutC, Width, Height, KWidth, KHeight,
                                  Stride, Padding, Groups >,
                          ActivationFunc, float >;

} // namespace nn
