#pragma once

#include <cstddef>
#include <hip/hip_runtime.h>

namespace nn::kernel::detail {

    template< typename T >
    struct ManagedBuffer {
        T* ptr{nullptr};
        std::size_t capacity{0};

        hipError_t ensure(std::size_t count) {
            if(count > capacity) {
                if(ptr) {
                    (void)hipFree(ptr);
                    ptr = nullptr;
                    capacity = 0;
                }
                hipError_t err = hipMallocManaged(&ptr, count * sizeof(T));
                if(err != hipSuccess) {
                    ptr = nullptr;
                    return err;
                }
                capacity = count;
            }
            return hipSuccess;
        }

        ~ManagedBuffer() {
            if(ptr) {
                (void)hipFree(ptr);
            }
        }
    };

    struct LayerStage {
        ManagedBuffer< const float* > layerData;
        ManagedBuffer< std::size_t > offsets;
        ManagedBuffer< std::size_t > sizes;

        hipError_t update(const float* const* data,
                          const std::size_t* layerSizes,
                          std::size_t numLayers) {
            hipError_t err = layerData.ensure(numLayers);
            if(err == hipSuccess) err = offsets.ensure(numLayers);
            if(err == hipSuccess) err = sizes.ensure(numLayers);
            if(err != hipSuccess) {
                return err;
            }
            std::size_t offset = 0;
            for(std::size_t i = 0; i < numLayers; ++i) {
                layerData.ptr[i] = data[i];
                offsets.ptr[i] = offset;
                sizes.ptr[i] = layerSizes[i];
                offset += layerSizes[i];
            }
            return hipSuccess;
        }
    };

    inline LayerStage& stage() {
        static LayerStage s;
        return s;
    }

} // namespace nn::kernel::detail
