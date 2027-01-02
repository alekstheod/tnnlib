#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>

#include <cereal/types/array.hpp>

namespace nn::bp {

    template< typename T, std::size_t N >
    class HIPArray {
      public:
        using value_type = T;
        using size_type = std::size_t;
        using iterator = T*;
        using const_iterator = const T*;

        HIPArray() {
            allocate();
        }

        HIPArray(const HIPArray& other) {
            allocate();
            std::copy(other.m_host, other.m_host + N, m_host);
        }

        HIPArray(HIPArray&& other) noexcept
         : m_host(other.m_host), m_device(other.m_device) {
            other.m_host = nullptr;
            other.m_device = nullptr;
        }

        HIPArray& operator=(const HIPArray& other) {
            if(this != &other) {
                if(!m_host) {
                    allocate();
                }
                std::copy(other.m_host, other.m_host + N, m_host);
            }
            return *this;
        }

        HIPArray& operator=(HIPArray&& other) noexcept {
            if(this != &other) {
                release();
                m_host = other.m_host;
                m_device = other.m_device;
                other.m_host = nullptr;
                other.m_device = nullptr;
            }
            return *this;
        }

        ~HIPArray() {
            release();
        }

        T* data() noexcept { return m_host; }
        const T* data() const noexcept { return m_host; }
        T* device_data() noexcept { return m_device; }
        const T* device_data() const noexcept { return m_device; }

        constexpr std::size_t size() const noexcept { return N; }
        T& operator[](std::size_t idx) noexcept { return m_host[idx]; }
        const T& operator[](std::size_t idx) const noexcept { return m_host[idx]; }

        iterator begin() noexcept { return m_host; }
        iterator end() noexcept { return m_host + N; }
        const_iterator begin() const noexcept { return m_host; }
        const_iterator end() const noexcept { return m_host + N; }
        const_iterator cbegin() const noexcept { return m_host; }
        const_iterator cend() const noexcept { return m_host + N; }

      private:
        void allocate() {
            void* host = nullptr;
            if(hipHostMalloc(&host, N * sizeof(T), hipHostMallocMapped) != hipSuccess) {
                throw std::runtime_error("hipHostMalloc failed");
            }
            void* device = nullptr;
            if(hipHostGetDevicePointer(&device, host, 0) != hipSuccess) {
                (void)hipFreeHost(host);
                throw std::runtime_error("hipHostGetDevicePointer failed");
            }
            m_host = static_cast< T* >(host);
            m_device = static_cast< T* >(device);
        }

        void release() {
            if(m_host) {
                (void)hipFreeHost(m_host);
                m_host = nullptr;
                m_device = nullptr;
            }
        }

        T* m_host{nullptr};
        T* m_device{nullptr};
    };

    template< typename Archive, typename T, std::size_t N >
    void serialize(Archive& ar, HIPArray< T, N >& arr) {
        std::array< T, N > tmp{};
        if constexpr(Archive::is_loading::value) {
            ar(tmp);
            std::copy(tmp.begin(), tmp.end(), arr.begin());
        } else {
            std::copy(arr.begin(), arr.end(), tmp.begin());
            ar(tmp);
        }
    }

} // namespace nn::bp
