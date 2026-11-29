#include "detail/serial_region.h"

namespace cpgeo::detail
{
    static thread_local unsigned depth = 0;
    SerialRegion::SerialRegion() noexcept
    {
        ++depth;
    }
    SerialRegion::~SerialRegion()
    {
        --depth;
    }
    bool SerialRegion::active() noexcept
    {
        return depth != 0;
    }
} // namespace cpgeo::detail
