#pragma once

#include "NeuralNetwork/NeuralLayer/NeuralLayer.h"
#include "NeuralNetwork/NeuralLayer/PositionalEncoding.h"
#include <cmath>

namespace nn {
    namespace detail {
        /**
         * Feed-forward layer for transformer architecture
         */
        template< typename T >
        struct FeedForwardLayer : public NeuralLayer< T > {
            using Base = NeuralLayer< T >;
            using Container = typename Base::Container;
            using Var = typename Base::Var;

            // Feed-forward network parameters
            std::array< Var, 2 > ffWeights; // First and second layer weights

            // Constructor
            template< std::size_t neurons, std::size_t inputs >
            FeedForwardLayer() : ffWeights({Var{0}, Var{0}}) {
                // Initialize weights if needed
            }

            // Main calculation method
            template< typename Context, std::size_t myIdx >
            void calculateOutputs(Context& ctx) {
                auto& input = std::get< myIdx >(ctx);
                auto& output = std::get< myIdx >(ctx);

                // First linear transformation
                std::array< Var, size() > hidden =
                 calculateProjection(input, ffWeights[0]);

                // Non-linearity (ReLU)
                for(std::size_t i = 0; i < size(); ++i) {
                    hidden[i] = std::max(Var{0}, hidden[i]);
                }

                // Second linear transformation
                output = calculateProjection(hidden, ffWeights[1]);
            }

            // Helper method for linear projection
            template< typename Input, typename Weight >
            std::array< Var, size() >
            calculateProjection(const Input& input, const Weight& weight) {
                std::array< Var, size() > projection;
                for(std::size_t i = 0; i < size(); ++i) {
                    projection[i] =
                     std::inner_product(input.begin(), input.end(), weight.begin(), Var{0});
                }
                return projection;
            }
        };
    } // namespace detail
} // namespace nn
