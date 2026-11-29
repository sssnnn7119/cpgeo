#pragma once

#include "sampling_options.h"

namespace cpgeo
{
    struct ReconstructionOptions
    {
        SamplingOptions sampling;
        bool fit_controls = true;
        double matching_alpha = 0.1; // When fitting: nonnegative, zero for ordinary least squares.
    };
} // namespace cpgeo
