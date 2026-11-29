#include "detail/surface_reconstructor.h"

namespace cpgeo::detail
{
    SurfaceReconstructor::SurfaceReconstructor(const SurfaceBuilder &builder, const SurfaceMapper &mapper)
        : builder_(builder), mapper_(mapper)
    {
    }
} // namespace cpgeo::detail
