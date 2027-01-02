#pragma once

#include "NeuralNetwork/Kernels/cpu/Dot.h"
#include <ConnectionData.h>

#include <array>
#include <tuple>
#include <type_traits>
#include <utility>

namespace nn::kernel {

    namespace detail {
        template< typename Var, typename Tuple, std::size_t... Is >
        inline std::array< const Var*, sizeof...(Is) >
        layerDataImpl(const Tuple& outputs, std::index_sequence< Is... >) {
            return {static_cast< const Var* >(nn::deviceData(std::get< Is >(outputs)))...};
        }

        template< typename Var, typename Tuple, std::size_t... Is >
        inline std::array< std::size_t, sizeof...(Is) >
        layerSizeImpl(const Tuple& outputs, std::index_sequence< Is... >) {
            return {static_cast< std::size_t >(std::get< Is >(outputs).size())...};
        }
    } // namespace detail

    template< typename Var, typename... LayerOutputs >
    inline std::array< const Var*, sizeof...(LayerOutputs) >
    layerData(const std::tuple< LayerOutputs... >& outputs) {
        return detail::layerDataImpl< Var >(outputs,
                                            std::make_index_sequence< sizeof...(LayerOutputs) >{});
    }

    template< typename Var, typename... LayerOutputs >
    inline std::array< std::size_t, sizeof...(LayerOutputs) >
    layerSizes(const std::tuple< LayerOutputs... >& outputs) {
        return detail::layerSizeImpl< Var >(outputs,
                                            std::make_index_sequence< sizeof...(LayerOutputs) >{});
    }

    bool hip_available();

    template< typename Var >
    bool dot_hip(const Var* weights,
                 const Var* biases,
                 const Connection* connections,
                 const Var* const* layerData,
                 const std::size_t* layerSizes,
                 std::size_t numLayers,
                 std::size_t neurons,
                 std::size_t inputs,
                 Var* dotProducts);

    template< typename Var, typename OutputsTuple >
    inline void dot(const DotParams< Var, OutputsTuple >& p) {
        if constexpr(std::is_same_v< Var, float >) {
            if constexpr(requires { std::get< 0 >(*p.outputs).device_data(); }) {
                if(hip_available()) {
                    const auto data = layerData< Var >(*p.outputs);
                    const auto sizes = layerSizes< Var >(*p.outputs);
                    if(dot_hip< Var >(p.weights,
                                      p.biases,
                                      p.connections,
                                      data.data(),
                                      sizes.data(),
                                      data.size(),
                                      p.neurons,
                                      p.inputs,
                                      p.dotProducts)) {
                        return;
                    }
                }
            }
        }
        dot_cpu(p);
    }

} // namespace nn::kernel
