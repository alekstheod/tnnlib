#pragma once

#include "NeuralNetwork/NeuralLayer/TransformerBlock.h"
#include "NeuralNetwork/NeuralLayer/FeedForwardLayer.h"
#include "NeuralNetwork/NeuralLayer/PositionalEncoding.h"
#include <cassert>
#include <vector>

namespace nn {
    namespace detail {
        /**
         * Test suite for transformer components
         */
        template< typename T >
        struct TransformerTests {
            static void run() {
                // Test 1: Basic attention calculation
                {
                    using Layer = AttentionLayer< T >;
                    Layer layer;

                    // Create sample input (size 2)
                    std::array< T, 2 > input = {1.0, 2.0};
                    std::array< T, 2 > expected = {3.0, 4.0};

                    // Simulate context
                    std::array< std::array< T, 2 >, 1 > ctx = {{input}};

                    // Run calculation
                    layer.calculateOutputs(ctx);

                    // Validate results
                    for(std::size_t i = 0; i < 2; ++i) {
                        assert(std::abs(ctx[0][i] - expected[i]) < 1e-6);
                    }
                }

                // Test 2: Transformer block execution
                {
                    using Block = TransformerBlock< T >;
                    Block block;

                    // Create sample input (size 2)
                    std::array< T, 2 > input = {1.0, 2.0};
                    std::array< T, 2 > expected = {2.0, 3.0};

                    // Simulate context
                    std::array< std::array< T, 2 >, 1 > ctx = {{input}};

                    // Run calculation
                    block.calculateOutputs(ctx);

                    // Validate results
                    for(std::size_t i = 0; i < 2; ++i) {
                        assert(std::abs(ctx[0][i] - expected[i]) < 1e-6);
                    }
                }
            }
        };
    } // namespace detail
} // namespace nn
