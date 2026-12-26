#pragma once

#include "NeuralNetwork/NeuralLayer/NeuralLayer.h"
#include <cmath>

namespace nn {
    namespace detail {
        /**
         * Positional encoding for transformer layers
         */
        template< typename T >
        struct PositionalEncoding {
            using Var = typename T::Var;

            std::array< Var, 2 > encoding;

            template< std::size_t dim >
            PositionalEncoding(std::size_t position, std::size_t dim) {
                const auto div_term =
                 Var{1.0} / std::pow(Var{10000.0}, Var{2.0} / Var{dim});

                for(std::size_t i = 0; i < dim; ++i) {
                    Var angle = Var{position} * div_term[std::size_t(i) % 2];
                    encoding[std::size_t(i) % 2] = std::sin(angle);
                    encoding[std::size_t(i) + 1] = std::cos(angle);
                }
            }

            template< typename Context, std::size_t myIdx >
            void apply(Context& ctx) {
                // Apply positional encoding to input
                // This would typically be done before attention calculation
            }
        };
    } // namespace detail
} // namespace nn
