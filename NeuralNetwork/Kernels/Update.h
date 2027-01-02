#pragma once

#include "cpu/Update.h"

namespace nn::kernel {

    template< typename Var, typename OutputsTuple >
    inline void calc_weights(const CalcWeightsParams< Var, OutputsTuple >& p) {
        calc_weights_cpu(p);
    }

    template< typename Var, typename OutputsTuple >
    inline void accumulate_gradients(const AccumulateGradientsParams< Var, OutputsTuple >& p) {
        accumulate_gradients_cpu(p);
    }

    template< typename Var >
    inline void apply_gradients(const ApplyGradientsParams< Var >& p) {
        apply_gradients_cpu(p);
    }

} // namespace nn::kernel
