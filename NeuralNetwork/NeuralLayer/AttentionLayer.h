#pragma once

#include "NeuralNetwork/NeuralLayer/NeuralLayer.h"
#include <cmath>

namespace nn {
    namespace detail {
        /**
         * Transformer attention layer implementation
         */
        template< typename T >
        struct AttentionLayer : public NeuralLayer< T > {
            using Base = NeuralLayer< T >;
            using Container = typename Base::Container;
            using Var = typename Base::Var;

            // Attention mechanism parameters
            std::array< Var, 3 > attentionWeights; // Query, Key, Value weights

            // Constructor
            template< std::size_t neurons, std::size_t inputs >
            AttentionLayer() : attentionWeights({Var{0}, Var{0}, Var{0}}) {
                // Initialize weights if needed
            }

            // Override calculateOutputs for attention mechanism
            template< typename Context, std::size_t myIdx >
            void calculateOutputs(Context& ctx) {
                // Apply positional encoding to input
                PositionalEncoding< T > posEncoding(0, 2); // Example position
                posEncoding.apply(ctx);

                // Implement self-attention logic
                auto& myOutputs = std::get< myIdx >(ctx);
                const auto& inputs = std::get< myIdx - 1 >(ctx);

                // 1. Query, Key, Value projections
                std::array< Var, size() > Q =
                 calculateProjection(inputs, attentionWeights[0]);
                std::array< Var, size() > K =
                 calculateProjection(inputs, attentionWeights[1]);
                std::array< Var, size() > V =
                 calculateProjection(inputs, attentionWeights[2]);

                // 2. Compute attention scores
                std::array< Var, size() > scores;
                for(std::size_t i = 0; i < size(); ++i) {
                    Var sum = Var{0};
                    for(std::size_t j = 0; j < size(); ++j) {
                        sum += Q[i] * K[j];
                    }
                    scores[i] =
                     Var{1.0} / (Var{2.0} * std::sqrt(Var{size()})) * std::exp(-sum);
                }

                // 3. Weighted sum of value vectors
                for(std::size_t i = 0; i < size(); ++i) {
                    Var weightedSum = Var{0};
                    for(std::size_t j = 0; j < size(); ++j) {
                        weightedSum += scores[j] * V[i];
                    }
                    myOutputs[i] = weightedSum;
                }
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
