#pragma once

#include <cpgeo.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace cpgeo::api
{
    /// Exception raised by the CPGEO C API.
    class Error final : public std::runtime_error
    {
    public:
        /// Report the operation and its native status.
        /// @param[in] p_status Error code returned by CPGEO.
        /// @param[in] p_operation Name of the failed operation.
        Error(cpgeo_status p_status, const char *p_operation)
            : std::runtime_error(std::string(p_operation) + " failed with CPGEO status " + std::to_string(p_status)),
              m_status(p_status)
        {
        }

        /// Return the original status code.
        /// @return Native CPGEO status.
        [[nodiscard]] cpgeo_status status() const noexcept { return this->m_status; }

    private:
        cpgeo_status m_status;
    };

    /// Read the ABI revision of the linked library.
    /// @return Runtime ABI revision.
    [[nodiscard]] inline std::uint32_t abi_version() noexcept
    {
        return cpgeo_abi_version();
    }

    namespace detail
    {
        /// Destroy a top-level C result or surface through its matching C API.
        template <auto Destroy> struct Deleter
        {
            /// Release an owned pointer.
            /// @param[in] p_value Pointer returned by CPGEO.
            void operator()(auto *p_value) const noexcept { Destroy(p_value); }
        };

        template <class T, auto Destroy> using Handle = std::unique_ptr<T, Deleter<Destroy>>;

        /// Verify the loaded library before exposing caller-owned buffers.
        inline void check_abi()
        {
            static const auto version = abi_version();
            if (version != CPGEO_ABI_VERSION)
            {
                throw std::runtime_error("Incompatible CPGEO ABI");
            }
        }

        /// Call the library after checking the buffer layout expected by the ABI.
        /// @param[in] p_operation Name used in error reports.
        /// @param[in] p_function C function returning a status.
        /// @param[in] p_args Arguments in ABI order.
        template <class Function, class... Args>
        inline void call(const char *p_operation, Function p_function, Args... p_args)
        {
            check_abi();
            const auto status = p_function(p_args...);
            if (status != CPGEO_OK)
            {
                throw Error(status, p_operation);
            }
        }

        /// Adopt an independent result produced in the last output slot.
        /// @param[in] p_operation Name used in error reports.
        /// @param[in] p_function C function returning an owned result.
        /// @param[in] p_args Inputs in ABI order.
        /// @return Unique owner of the result.
        template <class Owner, class Function, class... Args>
        [[nodiscard]] inline Owner acquire(const char *p_operation, Function p_function, Args... p_args)
        {
            typename Owner::pointer result = nullptr;
            call(p_operation, p_function, p_args..., &result);
            return Owner(result);
        }

        /// Validate a flat input buffer before the native code reads it.
        /// @param[in] p_size Number of scalar entries.
        /// @param[in] p_width Number of entries per row.
        /// @return Number of complete rows.
        [[nodiscard]] inline std::size_t rows(std::size_t p_size, std::size_t p_width)
        {
            if (p_size % p_width)
            {
                throw Error(CPGEO_INVALID_ARGUMENT, "Incomplete array row");
            }
            return p_size / p_width;
        }
    }
}
