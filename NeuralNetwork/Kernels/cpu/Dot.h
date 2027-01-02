#pragma once

#include <ConnectionData.h>

#include <cstddef>
#include <tuple>

namespace nn::kernel {

    template< typename Var, typename OutputsTuple >
    struct DotParams {
        const Var* weights{nullptr};
        const Var* biases{nullptr};
        const Connection* connections{nullptr};
        const OutputsTuple* outputs{nullptr};
        std::size_t neurons{0};
        std::size_t inputs{0};
        Var* dotProducts{nullptr};
    };

    template< typename Var, typename OutputsTuple >
    inline void dot_cpu(const DotParams< Var, OutputsTuple >& p) {
        for(std::size_t n = 0; n < p.neurons; ++n) {
            Var dot = p.biases[n];
            const std::size_t base = n * p.inputs;
            for(std::size_t s = 0; s < p.inputs; ++s) {
                const auto& connection = p.connections[base + s];
                if(const Var* input = outputOf< Var >(*p.outputs, connection)) {
                    dot += *input * p.weights[base + s];
                }
            }
            p.dotProducts[n] = dot;
        }
    }

} // namespace nn::kernel
