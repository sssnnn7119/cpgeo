#pragma once

#include "mesh.hpp"

#include <array>
#include <vector>

namespace cpgeo::api
{
    using Point3 = std::array<double, 3>;
    using AffineTransform = std::array<double, 12>; ///< Row-major [3,4] matrix with translation in the last column.
    using SymmetricMesh = detail::Handle<const cpgeo_symmetric_mesh, cpgeo_symmetric_mesh_destroy>;

    /// Coordinate axis for a mirror normal or rotation.
    enum class Axis
    {
        x = CPGEO_AXIS_X,
        y = CPGEO_AXIS_Y,
        z = CPGEO_AXIS_Z
    };

    /// Borrow an archived correspondence for an already stitched control mesh.
    struct SymmetryMapView
    {
        std::span<const Index> m_relations;   ///< Primary, image and transform indices [N,3].
        std::span<const double> m_transforms; ///< Affine isometries [G,3,4] with identity first.
        std::size_t m_fixed_count = 0;        ///< Fixed prefix of the control mesh.

        /// Borrow the map from an existing snapshot or preview.
        /// @param[in] p_map Correspondence whose owner remains alive.
        /// @return Non-owning view of its rows and affine transformations.
        [[nodiscard]] static SymmetryMapView from(const cpgeo_symmetry_map &p_map) noexcept
        {
            return {{p_map.m_relations, p_map.m_relation_count * 3},
                    {p_map.m_transforms, p_map.m_transform_count * 12},
                    p_map.m_fixed_count};
        }

        /// Describe the archived rows for an immediate C call.
        /// @return C descriptor referencing the original buffers.
        [[nodiscard]] cpgeo_symmetry_map native() const
        {
            return {detail::rows(this->m_relations.size(), 3), this->m_relations.data(),
                    detail::rows(this->m_transforms.size(), 12), this->m_transforms.data(), this->m_fixed_count};
        }
    };

    /// Define physical symmetries and fixed control indices for a surface.
    struct SymmetryGroup
    {
        std::vector<double> m_generators;           ///< Flattened affine generators [N,3,4].
        double m_spacing = 1.;                      ///< Physical control spacing along seams.
        std::vector<Index> m_fixed_control_indices; ///< Fixed control labels on the input mesh.
        Point3 m_primary_direction{1., 0.3535533905932738, 0.24743582965269675};
        double m_min_triangle_angle_degrees = 0.1;
        double m_max_normal_angle_degrees = 150.;

        /// Append one affine generator in closure order.
        /// @param[in] p_generator A mirror or rotation matrix.
        void add_generator(const AffineTransform &p_generator)
        {
            this->m_generators.insert(this->m_generators.end(), p_generator.begin(), p_generator.end());
        }

        /// Describe the group for an immediate C call.
        /// @return C descriptor borrowing the vectors held by this group.
        [[nodiscard]] cpgeo_symmetry_group native() const
        {
            return {this->m_generators.data(),
                    detail::rows(this->m_generators.size(), 12),
                    this->m_spacing,
                    this->m_fixed_control_indices.data(),
                    this->m_fixed_control_indices.size(),
                    {this->m_primary_direction[0], this->m_primary_direction[1], this->m_primary_direction[2]},
                    this->m_min_triangle_angle_degrees,
                    this->m_max_normal_angle_degrees};
        }
    };

    /// Reflect in a coordinate plane.
    /// @param[in] p_axis Normal axis.
    /// @param[in] p_offset Plane coordinate.
    /// @return Row-major affine reflection.
    [[nodiscard]] inline AffineTransform symmetry_mirror(Axis p_axis, double p_offset = 0.)
    {
        AffineTransform matrix;
        detail::call(__func__, cpgeo_symmetry_mirror_axis, static_cast<cpgeo_axis>(p_axis), p_offset, matrix.data());
        return matrix;
    }

    /// Reflect in a plane with arbitrary normal.
    /// @param[in] p_normal Nonzero normal vector.
    /// @param[in] p_offset Signed offset along the normalized direction.
    /// @return Row-major affine reflection.
    [[nodiscard]] inline AffineTransform symmetry_mirror(const Point3 &p_normal, double p_offset = 0.)
    {
        AffineTransform matrix;
        detail::call(__func__, cpgeo_symmetry_mirror_plane, p_normal.data(), p_offset, matrix.data());
        return matrix;
    }

    /// Rotate by one sector about a coordinate axis.
    /// @param[in] p_axis Positive axis direction.
    /// @param[in] p_periods Number of sectors.
    /// @param[in] p_point A point on the axis.
    /// @return Row-major affine rotation.
    [[nodiscard]] inline AffineTransform symmetry_rotation(Axis p_axis, std::size_t p_periods,
                                                           const Point3 &p_point = {})
    {
        AffineTransform matrix;
        detail::call(__func__, cpgeo_symmetry_rotation_axis, static_cast<cpgeo_axis>(p_axis), p_point.data(), p_periods,
                     matrix.data());
        return matrix;
    }

    /// Rotate by one sector about a line in physical space.
    /// @param[in] p_direction Nonzero axis direction.
    /// @param[in] p_periods Number of sectors.
    /// @param[in] p_point A point on the axis.
    /// @return Row-major affine rotation.
    [[nodiscard]] inline AffineTransform symmetry_rotation(const Point3 &p_direction, std::size_t p_periods,
                                                           const Point3 &p_point = {})
    {
        AffineTransform matrix;
        detail::call(__func__, cpgeo_symmetry_rotation, p_direction.data(), p_point.data(), p_periods, matrix.data());
        return matrix;
    }
}
