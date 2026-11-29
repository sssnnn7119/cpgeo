#pragma once

#include <stdexcept>

namespace cpgeo
{
    // The C boundary translates these two kernel failures to NUMERICAL_FAILURE
    // and BACKEND_UNAVAILABLE. Argument, allocation and file errors use the
    // standard exception types; unexpected exceptions map to INTERNAL_ERROR.
    class NumericalError : public std::runtime_error
    {
    public:
        using std::runtime_error::runtime_error;
    };
} // namespace cpgeo
