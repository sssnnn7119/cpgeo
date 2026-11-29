#pragma once

#include "../types/cg_options.h"
#include "../types/cg_result.h"
#include "../types/csr_matrix_view.h"

#include <span>

namespace cpgeo::utils
{
    /// Solves the CSR system from a zero initial guess.
    ///
    /// @param[in] matrix Square symmetric positive-definite coefficient matrix in CSR format.
    /// @param[in] rhs Right-hand side with one entry per matrix row.
    /// @param[in] options Residual tolerance, breakdown threshold, and iteration limit.
    /// @return The stop reason and the last finite iterate, including on breakdown or at the
    ///     iteration limit.
    [[nodiscard]] CgResult conjugate_gradient(CsrMatrixView matrix, std::span<const double> rhs,
                                              const CgOptions &options);
} // namespace cpgeo::utils
