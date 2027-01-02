#include "NeuralNetwork/Kernels/rocm/Dot.h"
#include "NeuralNetwork/Kernels/rocm/Stage.h"

#include <hip/hip_runtime.h>

namespace nn::kernel {

    namespace {
        detail::ManagedBuffer< float >& dotProductsBuffer() {
            static detail::ManagedBuffer< float > buf;
            return buf;
        }
    } // namespace

    bool hip_available() {
        int deviceCount = 0;
        return hipGetDeviceCount(&deviceCount) == hipSuccess && deviceCount > 0;
    }

    constexpr unsigned int dotBlockSize = 256;

    __global__ void dot_kernel(const float* weights,
                               const float* biases,
                               const Connection* connections,
                               const float* const* layerData,
                               const std::size_t* offsets,
                               const std::size_t* sizes,
                               std::size_t numLayers,
                               std::size_t neurons,
                               std::size_t inputs,
                               float* dotProducts) {
        const std::size_t n = blockIdx.x;
        if(n >= neurons) {
            return;
        }
        const std::size_t base = n * inputs;
        float sum = 0.f;
        for(std::size_t s = threadIdx.x; s < inputs; s += dotBlockSize) {
            const auto& connection = connections[base + s];
            if(connection.is_connected() && connection.layer < numLayers) {
                const std::size_t layer = connection.layer;
                if(connection.neuron < sizes[layer]) {
                    sum += layerData[layer][offsets[layer] + connection.neuron] * weights[base + s];
                }
            }
        }
        __shared__ float partial[dotBlockSize];
        partial[threadIdx.x] = sum;
        __syncthreads();
        for(unsigned int stride = dotBlockSize / 2; stride > 0; stride >>= 1) {
            if(threadIdx.x < stride) {
                partial[threadIdx.x] += partial[threadIdx.x + stride];
            }
            __syncthreads();
        }
        if(threadIdx.x == 0) {
            dotProducts[n] = biases[n] + partial[0];
        }
    }

    template<>
    bool dot_hip< float >(const float* weights,
                          const float* biases,
                          const Connection* connections,
                          const float* const* layerData,
                          const std::size_t* layerSizes,
                          std::size_t numLayers,
                          std::size_t neurons,
                          std::size_t inputs,
                          float* dotProducts) {
        auto& st = detail::stage();
        auto& out = dotProductsBuffer();
        hipError_t err = st.update(layerData, layerSizes, numLayers);
        if(err == hipSuccess) err = out.ensure(neurons);
        if(err != hipSuccess) {
            return false;
        }

        hipLaunchKernelGGL(dot_kernel,
                           dim3(neurons),
                           dim3(dotBlockSize),
                           0,
                           0,
                           weights,
                           biases,
                           connections,
                           st.layerData.ptr,
                           st.offsets.ptr,
                           st.sizes.ptr,
                           numLayers,
                           neurons,
                           inputs,
                           out.ptr);
        err = hipGetLastError();
        if(err == hipSuccess) {
            err = hipDeviceSynchronize();
        }
        if(err != hipSuccess) {
            return false;
        }

        for(std::size_t i = 0; i < neurons; ++i) {
            dotProducts[i] = out.ptr[i];
        }
        return true;
    }

} // namespace nn::kernel
