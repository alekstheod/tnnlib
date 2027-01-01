#pragma once

#include <array>

namespace nn {

    template< typename Perceptron >
    struct ComplexLayer {
        using Var = typename Perceptron::Var;
        using OutputLayerType = typename Perceptron::OutputLayerType;
        using InputLayerType = typename Perceptron::InputLayerType;

        template< typename VarType >
        using use = ComplexLayer< typename Perceptron::template use< VarType > >;

        template< std::size_t inputs >
        using resize = ComplexLayer< typename Perceptron::template resize< inputs > >;

        ComplexLayer() = default;
        ComplexLayer(const Perceptron& perceptron) : m_perceptron(perceptron) {}

      private:
        Perceptron m_perceptron;
    };
} // namespace nn
