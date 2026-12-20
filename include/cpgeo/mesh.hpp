#pragma once

#include "detail/handle.hpp"

#include <span>

namespace cpgeo::api
{
    using Index = std::int32_t;
    using TriangleMesh = detail::Handle<const cpgeo_mesh, cpgeo_mesh_destroy>;

    /// Borrow flat XYZ and index triples for a mesh operation.
    struct MeshView
    {
        std::span<const double> m_vertices; ///< Physical or reference vertices [N,3].
        std::span<const Index> m_triangles; ///< Oriented faces [M,3].

        /// Borrow arrays from an existing mesh whose owner remains alive.
        /// @param[in] p_mesh Source mesh or snapshot member.
        /// @return Non-owning mesh view.
        [[nodiscard]] static MeshView from(const cpgeo_mesh &p_mesh) noexcept
        {
            return {{p_mesh.m_vertices, 3 * p_mesh.m_vertex_count}, {p_mesh.m_triangles, 3 * p_mesh.m_triangle_count}};
        }

        /// Describe the borrowed arrays for an immediate C call.
        /// @return Mesh descriptor referencing the original buffers.
        [[nodiscard]] cpgeo_mesh native() const
        {
            return {detail::rows(this->m_vertices.size(), 3), this->m_vertices.data(),
                    detail::rows(this->m_triangles.size(), 3), this->m_triangles.data()};
        }
    };

    /// Triangulate unit directions enclosing the origin.
    /// @param[in] p_nodes Flat reference coordinates [N,3].
    /// @return Owned outward triangle mesh in input vertex order.
    [[nodiscard]] inline TriangleMesh triangulate_reference(std::span<const double> p_nodes)
    {
        return detail::acquire<TriangleMesh>(__func__, cpgeo_triangulate_reference, p_nodes.data(),
                                             detail::rows(p_nodes.size(), 3));
    }

    /// Reduce the largest local triangle angle by flipping edges.
    /// @param[in] p_mesh Oriented physical mesh.
    /// @param[in] p_max_iterations Maximum number of sweeps.
    /// @return Owned mesh with unchanged vertex order.
    [[nodiscard]] inline TriangleMesh optimize_mesh_edges(MeshView p_mesh, std::size_t p_max_iterations)
    {
        const auto mesh = p_mesh.native();
        return detail::acquire<TriangleMesh>(__func__, cpgeo_optimize_mesh_edges, &mesh, p_max_iterations);
    }
}
