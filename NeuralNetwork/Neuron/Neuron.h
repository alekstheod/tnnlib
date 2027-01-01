#pragma once

#include "NeuralNetwork/Neuron/INeuron.h"

#include <System/Time.h>

#include <range/v3/all.hpp>

namespace nn {
    /**
     * Neuron class.
     * Represent the neuron in the Neural layer.
     * Contains equation for output value calculation
     * and list of accepted inputs.
     */
    namespace detail {
        template< typename OutputFunctionType, std::size_t inputsNumber >
        struct Neuron : INeuron< typename OutputFunctionType::Var > {
            using OutputFunction = OutputFunctionType;
            using Var = typename OutputFunction::Var;

            template< typename VarType >
            using use =
             Neuron< typename OutputFunctionType::template use< VarType >, inputsNumber >;

            template< typename NewNeuron >
            using replace = NewNeuron;

            template< std::size_t inputs >
            using resize = Neuron< OutputFunctionType, inputs >;

            static_assert(inputsNumber > 0, "Invalid number of inputs");

            static constexpr auto size() {
                return inputsNumber;
            }

            template< typename Iterator >
            Var calculateOutput(const Var& dotProduct, Iterator begin, Iterator end) const {
                return m_activationFunction.calculate(dotProduct, begin, end);
            }

            const OutputFunction& activationFunction() const {
                return m_activationFunction;
            }

          private:
            OutputFunction m_activationFunction{};
        };
    } // namespace detail

    template< template< class > class OutputFunctionType, typename VarType = float, std::size_t inputsNumber = 1 >
    using Neuron = detail::Neuron< OutputFunctionType< VarType >, inputsNumber >;
} // namespace nn
