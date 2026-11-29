#pragma once

#include <stdexcept>

namespace cpgeo
{
    // The C boundary reports numerical failures as CPGEO_NUMERICAL_FAILURE.
    class NumericalError : public std::runtime_error
    {
    public:
        using std::runtime_error::runtime_error;
    };
} // namespace cpgeo
