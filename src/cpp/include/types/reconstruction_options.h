#pragma once

#include "sampling_options.h"

namespace cpgeo
{
    struct ReconstructionOptions
    {
        SamplingOptions m_sampling;
        bool m_fit_controls = true;
        double m_matching_alpha = 0.1; // When fitting: nonnegative, zero for ordinary least squares.
    };
} // namespace cpgeo
