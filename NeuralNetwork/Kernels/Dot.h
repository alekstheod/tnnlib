#pragma once

#include "cpu/Dot.h"

#if defined(NN_WITH_HIP)
#include "rocm/Dot.h"
#endif

#if !defined(NN_WITH_HIP)
namespace nn::kernel {

    template< typename Var, typename OutputsTuple >
    inline void dot(const DotParams< Var, OutputsTuple >& p) {
        dot_cpu(p);
    }

} // namespace nn::kernel
#endif
