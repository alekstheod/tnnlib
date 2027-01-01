#pragma once

#include "NeuralNetwork/Neuron/Neuron.h"
#include <cstddef>

namespace nn {

    template< template< class > typename OutputFunctionType, typename Var = float, std::size_t inputsNumber = 1 >
    struct RecurrentNeuron : private nn::Neuron< OutputFunctionType, Var, inputsNumber + 1 > {
        using Neuron = nn::Neuron< OutputFunctionType, Var, inputsNumber + 1 >;
        using Neuron::calculateOutput;
        using Neuron::size;
        using Neuron::use;

        template< std::size_t newSize >
        using resize = RecurrentNeuron< OutputFunctionType, Var, newSize + 1 >;
    };

} // namespace nn
