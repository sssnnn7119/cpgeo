#pragma once

#include <stdexcept>

namespace cpgeo
{
    class BackendUnavailableError : public std::runtime_error
    {
    public:
        using std::runtime_error::runtime_error;
    };
} // namespace cpgeo
