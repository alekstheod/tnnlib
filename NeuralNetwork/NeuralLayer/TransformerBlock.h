#pragma once

#include "NeuralNetwork/NeuralLayer/NeuralLayer.h"
#include "NeuralNetwork/NeuralLayer/PositionalEncoding.h"
#include <cmath>

namespace nn {
    namespace detail {
        /**
         * Transformer block with attention and feed-forward layers
         */
        template< typename T >
        struct TransformerBlock : public NeuralLayer< T > {
            using Base = NeuralLayer< T >;
            using Container = typename Base::Container;
            using Var = typename Base::Var;

            // Attention layer
            AttentionLayer< T > attention;

            // Feed-forward layer
            FeedForwardLayer< T > feedForward;

            // Normalization layers
            LayerNorm< T > norm1;
            LayerNorm< T > norm2;

            // Residual connection parameters
            bool residualEnabled = true;

            // Constructor
            template< std::size_t neurons, std::size_t inputs >
            TransformerBlock() : attention(), feedForward(), norm1(), norm2() {
                // Initialize layers if needed
            }

            // Main calculation method
            template< typename Context, std::size_t myIdx >
            void calculateOutputs(Context& ctx) {
                // 1. Self-attention with residual connection
                auto& input = std::get< myIdx >(ctx);
                auto& attentionOutput = std::get< myIdx >(ctx);

                // Apply attention
                attention.calculateOutputs(ctx);

                // Add residual connection
                if(residualEnabled) {
                    for(std::size_t i = 0; i < size(); ++i) {
                        attentionOutput[i] += input[i];
                    }
                }

                // 2. Layer normalization
                norm1.calculateOutputs(ctx);

                // 3. Feed-forward network
                feedForward.calculateOutputs(ctx);

                // 4. Second layer normalization
                norm2.calculateOutputs(ctx);
            }
        };
    } // namespace detail
} // namespace nn
