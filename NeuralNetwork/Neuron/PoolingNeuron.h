#pragma once

#include "NeuralNetwork/Neuron/INeuron.h"

#include <algorithm>
#include <numeric>

namespace nn {
    template< typename T >
    struct Avg {
        template< typename I >
        T operator()(I begin, I end) const {
            T sum = std::accumulate(begin, end, T{});
            return sum / std::distance(begin, end);
        }
    };

    template< typename T >
    struct Max {
        template< typename I >
        T operator()(I begin, I end) const {
            return *std::max_element(begin, end);
        }
    };

    namespace detail {

        template< typename VarType, typename PoolingAlgo, std::size_t inputsNumber >
        struct PoolingNeuron : INeuron< VarType > {
            using Var = VarType;
            using OutputFunction = PoolingAlgo;

            template< typename V >
            using use = PoolingNeuron< V, PoolingAlgo, inputsNumber >;

            template< std::size_t inputs >
            using resize = PoolingNeuron< Var, PoolingAlgo, inputs >;

            static_assert(inputsNumber > 0, "Invalid number of inputs");

            static constexpr auto size() {
                return inputsNumber;
            }

            template< typename Iterator >
            Var calculateOutput(const Var&, Iterator begin, Iterator end) const {
                return PoolingAlgo{}(begin, end);
            }
        };
    } // namespace detail

    template< template< class > class PoolingAlgo = nn::Avg, typename VarType = float, std::size_t inputsNumber = 1 >
    using PoolingNeuron =
     detail::PoolingNeuron< VarType, PoolingAlgo< VarType >, inputsNumber >;
} // namespace nn
