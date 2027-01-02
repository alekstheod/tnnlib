#pragma once

#include <ConnectionData.h>

#include <cstddef>

namespace nn::kernel {

    /// Parameters of the SGD weight update: w -= lr * input * delta, b -= lr * delta.
    template< typename Var, typename OutputsTuple >
    struct CalcWeightsParams {
        Var* weights{nullptr};
        Var* biases{nullptr};
        const Connection* connections{nullptr};
        const OutputsTuple* outputs{nullptr};
        const Var* deltas{nullptr};
        std::size_t neurons{0};
        std::size_t inputs{0};
        Var learningRate{};
    };

    /// Parameters of the gradient accumulation: wg += input * delta, bg += delta.
    template< typename Var, typename OutputsTuple >
    struct AccumulateGradientsParams {
        const Connection* connections{nullptr};
        const OutputsTuple* outputs{nullptr};
        const Var* deltas{nullptr};
        Var* weightGrads{nullptr};
        Var* biasGrads{nullptr};
        std::size_t neurons{0};
        std::size_t inputs{0};
    };

    /// Parameters of the batch update: w -= lr * wg (then wg = 0), same for biases.
    template< typename Var >
    struct ApplyGradientsParams {
        Var* weights{nullptr};
        Var* biases{nullptr};
        Var* weightGrads{nullptr};
        Var* biasGrads{nullptr};
        std::size_t neurons{0};
        std::size_t inputs{0};
        Var learningRate{};
    };

    template< typename Var, typename OutputsTuple >
    inline void calc_weights_cpu(const CalcWeightsParams< Var, OutputsTuple >& p) {
        for(std::size_t n = 0; n < p.neurons; ++n) {
            const Var delta = p.deltas[n];
            const std::size_t base = n * p.inputs;
            for(std::size_t s = 0; s < p.inputs; ++s) {
                const auto& connection = p.connections[base + s];
                if(const Var* input = outputOf< Var >(*p.outputs, connection)) {
                    p.weights[base + s] -= p.learningRate * (*input) * delta;
                }
            }
            p.biases[n] -= p.learningRate * delta;
        }
    }

    template< typename Var, typename OutputsTuple >
    inline void accumulate_gradients_cpu(const AccumulateGradientsParams< Var, OutputsTuple >& p) {
        for(std::size_t n = 0; n < p.neurons; ++n) {
            const Var delta = p.deltas[n];
            const std::size_t base = n * p.inputs;
            for(std::size_t s = 0; s < p.inputs; ++s) {
                const auto& connection = p.connections[base + s];
                if(const Var* input = outputOf< Var >(*p.outputs, connection)) {
                    p.weightGrads[base + s] += (*input) * delta;
                }
            }
            p.biasGrads[n] += delta;
        }
    }

    template< typename Var >
    inline void apply_gradients_cpu(const ApplyGradientsParams< Var >& p) {
        for(std::size_t n = 0; n < p.neurons; ++n) {
            const std::size_t base = n * p.inputs;
            for(std::size_t s = 0; s < p.inputs; ++s) {
                p.weights[base + s] -= p.learningRate * p.weightGrads[base + s];
                p.weightGrads[base + s] = Var{};
            }
            p.biases[n] -= p.learningRate * p.biasGrads[n];
            p.biasGrads[n] = Var{};
        }
    }

} // namespace nn::kernel
