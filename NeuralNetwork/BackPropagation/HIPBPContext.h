#pragma once

#include "NeuralNetwork/BackPropagation/BPContext.h"
#include "NeuralNetwork/BackPropagation/HIPArray.h"

namespace nn::bp {

    template< typename Var, typename LayersTuple >
    using HIPBPContext = BPContextImpl< Var, LayersTuple, HIPArray >;

} // namespace nn::bp
