#include "types/basis_value.h"
#include "types/symmetry_map.h"
#include "check.h"

/// Checks symmetry-group and sparse-row counts for empty and populated results.
///
/// @return Zero when all acceptance checks pass.
int main()
{
    cpgeo::SymmetryMap symmetry_map;
    CHECK(symmetry_map.m_fixed_count == 0 && symmetry_map.m_relations.empty() && symmetry_map.m_transforms.empty());

    cpgeo::BasisValue basis;
    CHECK(basis.query_count() == 0 && basis.nonzero_count() == 0);
    basis.m_query_point_offsets = {0, 2, 2, 3};
    basis.m_control_indices = {1, 4, 0};
    CHECK(basis.query_count() == 3 && basis.nonzero_count() == 3);
    basis.m_query_point_offsets.clear();
    CHECK(basis.query_count() == 0);
}
