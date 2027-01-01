#pragma once

#include <numeric>

namespace nn {

    template< typename VarType >
    struct IdentityFunction {
        using Var = VarType;

        template< typename V >
        using use = IdentityFunction< V >;

        template< typename Iterator >
        Var calculate(const Var& sum, Iterator, Iterator) const {
            return sum;
        }

        template< typename Iterator >
        Var sum(Iterator begin, Iterator end, const Var& start) const {
            return std::accumulate(begin, end, start);
        }

        Var delta(const Var& output, const Var& expectedOutput) const {
            return (output - expectedOutput);
        }

        Var derivate(const Var&) const {
            return Var{1};
        }
    };

} // namespace nn
