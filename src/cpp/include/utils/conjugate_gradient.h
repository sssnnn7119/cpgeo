#pragma once

#include "../types/cg_options.h"
#include "../types/cg_result.h"
#include "../types/csr_matrix_view.h"

#include <span>

namespace cpgeo::utils
{
    /// Solves the CSR system from a zero initial guess.
    ///
    /// @param[in] p_matrix Square symmetric positive-definite coefficient matrix in CSR format.
    /// @param[in] p_right_hand_side Right-hand side with one entry per matrix row.
    /// @param[in] p_options Residual tolerance, breakdown threshold, and iteration limit.
    /// @return The stop reason and the last finite iterate, including on breakdown or at the
    ///     iteration limit.
    [[nodiscard]] CgResult conjugate_gradient(CsrMatrixView p_matrix, std::span<const double> p_right_hand_side,
                                              const CgOptions &p_options);
} // namespace cpgeo::utils
