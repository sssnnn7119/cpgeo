#pragma once

#include "types/spline_patch.h"

#include <filesystem>
#include <span>
#include <stdexcept>

namespace cpgeo::utils
{
    /// The target platform requires a Gmsh SDK for STEP export.
    class GmshUnavailable final : public std::runtime_error
    {
    public:
        using std::runtime_error::runtime_error;
    };

    /// Sew the fitted bicubic faces into a single solid and write it in millimetres.
    /// @param[in] p_patches Clamped bicubic control nets in [u][v] order.
    /// @param[in] p_path Destination for the complete STEP document.
    void write_step(std::span<const SplinePatch> p_patches, const std::filesystem::path &p_path);
} // namespace cpgeo::utils
