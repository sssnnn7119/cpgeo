#pragma once

#include <map>
#include <set>
#include <span>
#include <utility>
#include <vector>

#include "../types/surface_snapshot.h"
#include "../types/symmetric_mesh.h"
#include "../types/symmetry_group.h"
#include "../types/mesh_quality_options.h"

namespace cpgeo::detail
{
    /// Cuts complete source faces, copies the primary patch and stitches its open boundaries.
    class SurfaceSymmetry
    {
      public:
        /// Builds a symmetric control mesh with a fixed prefix and copy-time correspondence.
        /// @param[in] p_source Original physical control mesh.
        /// @param[in] p_options Finite generators, primary direction, spacing and fixed controls.
        /// @return Closed mesh and indexed homogeneous transformations.
        [[nodiscard]] SymmetricMesh build_group(const SurfaceSnapshot &p_source,
                                                const SymmetryGroup &p_options) const;

      private:
        /// Face-first primary selection and its directed source boundary provenance.
        struct CutRegion
        {
            std::vector<char> m_retained_faces;
            std::vector<char> m_retained_vertices;
            /// Omitted-face edge start, edge end and opposite source vertex.
            std::vector<std::array<Index, 3>> m_boundary_edges;
        };

        /// Source vertices and complete faces retained inside one fundamental region.
        struct SymmetryPatch
        {
            TriangleMesh m_mesh;
            std::vector<Index> m_source_indices;
            /// Preferred prescribed connections crossing the cut, indexed in deterministic copy numbering.
            HalfEdgeMesh m_fixed_topology;
            /// Directed source edges bounding omitted triangles: start, end, neighboring group element.
            std::vector<std::array<Index, 3>> m_boundary_edges;
            /// Primary vertices whose source fan reaches a wall: vertex, neighboring group element.
            std::vector<std::array<Index, 2>> m_corner_neighbors;
        };

        /// Supported source plane used by planar multi-port junction triangulation.
        struct PlanarSeamFeature
        {
            Point3 m_normal{};
            double m_offset = 0.;
        };

        /// Soft angle targets, supporting source planes and prescribed-connectivity preference.
        struct StitchingLimits
        {
            MeshQualityOptions m_quality;
            std::vector<PlanarSeamFeature> m_planar_features;
            bool m_preserve_fixed_connectivity = true;
        };

        /// Region-local edge incidence and face bounds using stable source face indices.
        struct StitchingContext
        {
            std::map<std::pair<Index, Index>, std::vector<Index>> m_incident_faces;
            std::vector<Index> m_face_indices;
            /// Matching face bounds: minimum X/Y/Z followed by maximum X/Y/Z.
            std::vector<std::array<double, 6>> m_face_bounds;
        };

        /// Directed network port paired by a symmetry element and its inverse.
        struct SeamInterface
        {
            Index m_source_copy = -1;
            Index m_target_copy = -1;
            Index m_source_neighbor = -1;
            Index m_target_neighbor = -1;
            bool m_reverse_faces = false;
            std::vector<Index> m_first_chain;
            /// A bounded ordered set of cyclic alignments in reverse boundary traversal.
            std::vector<std::vector<Index>> m_second_candidates;
        };

        /// Face positions of an interior intersection in one candidate patch.
        struct SeamConflict
        {
            Index m_first_face = -1;
            Index m_second_face = -1;
        };

        /// Plane data used exclusively to delimit the primary symmetry region.
        struct CuttingPlane
        {
            Point3 m_normal{1., 0., 0.};
            double m_offset = 0.;

            /// Measures a point's signed physical distance from the plane.
            /// @param[in] p_point Physical control position.
            /// @return Positive distance on the retained side.
            [[nodiscard]] double signed_distance(const Point3 &p_point) const noexcept;
        };

        /// Extracts supported source planes for constrained multi-port junction triangulation.
        /// @param[in] p_mesh Original physical control mesh.
        /// @return Unit normals and physical plane offsets supported by at least four source faces.
        [[nodiscard]] static std::vector<PlanarSeamFeature> planar_features(const TriangleMesh &p_mesh);

        /// Locates the first interior crossing among proposed faces, including shared-control cases.
        /// @param[in] p_mesh Physical positions used by all proposed faces.
        /// @param[in] p_triangles Candidate patch connectivity.
        /// @return Conflicting face positions, or two invalid indices for a valid patch.
        [[nodiscard]] static SeamConflict seam_conflict(const TriangleMesh &p_mesh, std::span<const Triangle> p_triangles);

        /// Builds reusable topology and collision data for a bounded seam solve.
        /// @param[in] p_mesh Existing physical triangles.
        /// @param[in] p_first First rim or complete junction loop containing its candidate controls.
        /// @param[in] p_second Optional other rim; both rims together cover every candidate control.
        /// @param[in] p_excluded_faces Existing faces omitted from this local replacement solve.
        /// @return Edge incidence and existing faces overlapping the rim region.
        [[nodiscard]] static StitchingContext stitching_context(const TriangleMesh &p_mesh, std::span<const Index> p_first,
                                           std::span<const Index> p_second = {}, std::span<const Index> p_excluded_faces = {});

        /// Checks a candidate against existing edge incidence, winding and adjoining face normals.
        /// @param[in] p_mesh Existing physical triangles.
        /// @param[in] p_context Existing edge incidence and nearby face bounds.
        /// @param[in] p_triangle Proposed triangle in final physical winding.
        /// @param[in] p_limits Soft normal-angle and minimum triangle-angle targets.
        /// @return Whether the triangle has positive area and extends only open boundary edges.
        [[nodiscard]] static bool boundary_compatible(const TriangleMesh &p_mesh, const StitchingContext &p_context,
                                 const Triangle &p_triangle, const StitchingLimits &p_limits);

        /// Delegates adjacent-normal scoring to the shared mesh quality standard.
        /// @param[in] p_mesh Physical positions of both faces.
        /// @param[in] p_first First oriented face.
        /// @param[in] p_second Second oriented face.
        /// @param[in] p_limits Preferred adjoining-normal cosine.
        /// @return Finite soft cost, including for a fully folded pair.
        [[nodiscard]] static double normal_transition_cost(const TriangleMesh &p_mesh, const Triangle &p_first,
                                      const Triangle &p_second, const StitchingLimits &p_limits);

        /// Adds the shared face cost and shared normal costs across existing source edges.
        /// @param[in] p_mesh Physical controls and existing network faces.
        /// @param[in] p_context Existing edge incidence for this solve.
        /// @param[in] p_triangle Candidate in final physical winding.
        /// @param[in] p_limits Preferred minimum angle and adjacent normal cosine.
        /// @return Additive finite cost for positive-area candidates, infinity for degenerate faces.
        [[nodiscard]] static double candidate_cost(const TriangleMesh &p_mesh, const StitchingContext &p_context,
                              const Triangle &p_triangle, const StitchingLimits &p_limits);

        /// Scores a complete patch with each internal adjacent-normal term counted once.
        /// @param[in] p_mesh Physical controls and existing faces outside the patch.
        /// @param[in] p_context Existing boundary incidence for this patch.
        /// @param[in] p_triangles Proposed patch faces in physical winding.
        /// @param[in] p_limits Shared soft quality targets.
        /// @return Sum of face costs, external normal costs and unique internal normal costs.
        [[nodiscard]] static double patch_cost(const TriangleMesh &p_mesh, const StitchingContext &p_context,
                                                std::span<const Triangle> p_triangles,
                                                const StitchingLimits &p_limits);

        /// Triangulates a strip with a previous-face state and closed-loop normal compatibility.
        /// @param[in] p_first First rim in strip order.
        /// @param[in] p_second Other rim in reverse boundary order.
        /// @param[in] p_mesh Copied physical mesh including all previously committed faces.
        /// @param[in] p_reverse Reverses each proposed triangle for a reflected source tile.
        /// @param[in] p_limits Soft normal-angle and minimum triangle-angle targets.
        /// @return A minimum-total-distortion path with compatible normals and manifold edge incidence.
        [[nodiscard]] static HalfEdgeMesh stitch_strip_path(std::span<const Index> p_first,
                                                std::span<const Index> p_second, const TriangleMesh &p_mesh,
                                                const bool p_reverse, const StitchingLimits &p_limits);

        /// Optimizes a small disk with root-face states and soft adjoining-normal costs.
        /// @param[in] p_loop Existing boundary in incident-face winding order.
        /// @param[in] p_mesh Physical source mesh and already stitched strips.
        /// @param[in] p_limits Soft physical quality targets.
        /// @param[in] p_forbidden_triangles Canonical disk_triangles excluded by earlier local conflicts.
        /// @param[in] p_context Prepared incidence and collision data covering every disk control.
        /// @return Reverse-wound cap disk_triangles minimizing total distortion.
        [[nodiscard]] static HalfEdgeMesh stitch_small_disk(std::span<const Index> p_loop, const TriangleMesh &p_mesh,
                                                const StitchingLimits &p_limits,
                                                const std::set<Triangle> &p_forbidden_triangles,
                                                const StitchingContext &p_context);

        /// Triangulates an entire seam boundary with additive interval dynamic programming.
        /// @param[in] p_loop Directed source boundary including its cap teeth.
        /// @param[in] p_mesh Copied source mesh and previously completed holes.
        /// @param[in] p_limits Relaxed quality preferences for a topology-valid fallback.
        /// @return Minimum-total-distortion triangles over the complete boundary.
        [[nodiscard]] static HalfEdgeMesh stitch_complete_loop(std::span<const Index> p_loop, const TriangleMesh &p_mesh,
                                                   const StitchingLimits &p_limits);

        /// Verifies closed topology, positive-area seam faces and geometric intersections.
        /// @param[in] p_mesh Completed physical mesh.
        /// @param[in] p_preserved_faces Number of leading source faces and fixed input constraints.
        /// @param[in] p_limits Soft normal-angle and minimum triangle-angle targets.
        static void validate_seams(const TriangleMesh &p_mesh, const std::size_t p_preserved_faces,
                            const StitchingLimits &p_limits);

        /// Lists inward bisectors indexed by the neighboring group element.
        /// @param[in] p_group Finite group with identity first.
        /// @param[in] p_center Common fixed point.
        /// @param[in] p_direction Interior primary direction.
        /// @return One plane for every nonidentity element, in group order.
        [[nodiscard]] static std::vector<CuttingPlane> cutting_planes(
            std::span<const AffineTransform> p_group, const Point3 &p_center, const Point3 &p_direction);

        /// Identifies the bisectors with a two-dimensional boundary inside the primary cone.
        /// @param[in] p_planes All inward group bisectors.
        /// @param[in] p_direction Interior primary direction.
        /// @return A flag for each actual neighboring chamber.
        [[nodiscard]] static std::vector<char> active_boundaries(std::span<const CuttingPlane> p_planes,
                                                                 const Point3 &p_direction);

        /// Retains source faces and grows an optional collar from actual chamber boundaries.
        /// @param[in] p_mesh Closed oriented source mesh with unchanged physical positions.
        /// @param[in] p_clearance Minimum inward chamber-plane distance per source vertex.
        /// @param[in] p_margin Preferred collar width in physical units.
        /// @param[in] p_tolerance Distance below which a site belongs to a cutting seam.
        /// @param[in] p_fixed_indices Source controls protected from optional collar erosion.
        /// @return Used controls, retained faces and source provenance of each open boundary edge.
        /// @throws NumericalError The primary region contains neither a face nor a usable source edge.
        [[nodiscard]] static CutRegion cut_primary_region(const TriangleMesh &p_mesh,
                                                          std::span<const double> p_clearance,
                                                          double p_margin, double p_tolerance,
                                                          std::span<const Index> p_fixed_indices);

        /// Selects complete primary faces and grows a topology-protected boundary-connected collar.
        /// @param[in] p_source Source control mesh.
        /// @param[in] p_group Finite symmetry group, identity first.
        /// @param[in] p_center Common fixed point.
        /// @param[in] p_direction Interior primary direction.
        /// @param[in] p_spacing Physical control spacing near the cut.
        /// @param[in] p_margin Preferred boundary collar width, reduced locally at protected necks.
        /// @param[in] p_fixed_indices Input prescribed vertices retained inside the cut.
        /// @return Primary mesh, original vertex indices and directed boundary edges.
        [[nodiscard]] SymmetryPatch extract_patch(const SurfaceSnapshot &p_source,
                                                  std::span<const AffineTransform> p_group,
                                                  const Point3 &p_center, const Point3 &p_direction,
                                                  double p_spacing, double p_margin,
                                                  std::span<const Index> p_fixed_indices) const;

        /// Finds a minimum-cost bijection between equally sized seam-port sets.
        /// @param[in] p_costs Row-major square costs; infinity forbids a row/column pairing.
        /// @param[in] p_count Number of source and destination entries.
        /// @return Destination column for every source row, in source order.
        /// @throws NumericalError No finite complete assignment exists.
        [[nodiscard]] static std::vector<Index> minimum_assignment(std::span<const double> p_costs,
                                                                   std::size_t p_count);

        /// Pairs all network ports using group composition, inverse walls and a global bijection.
        /// @param[in] p_patch Retained primary topology and wall-labeled boundary chains.
        /// @param[in] p_group Enumerated group, identity first.
        /// @param[in] p_mesh Copied source faces and prescribed cross-wall connections.
        /// @return Disjoint interfaces with a bounded set of closed-loop alignments.
        [[nodiscard]] std::vector<SeamInterface> pair_interfaces(const SymmetryPatch &p_patch,
                                                                 std::span<const AffineTransform> p_group,
                                                                 const TriangleMesh &p_mesh) const;

        /// Subdivides a reference disk into shared quadrilateral blocks and solves its harmonic chart.
        /// @param[in] p_vertices Physical control positions, borrowed for this call.
        /// @param[in] p_boundary Unique disk boundary controls in counterclockwise chart order.
        /// @param[in] p_reference_topology Optional disk triangulation in local boundary numbering.
        /// @return Boundary UVs in input order after validation of temporary harmonic blocks.
        /// @throws NumericalError The reference is not a disk, the solve fails, or a block folds.
        [[nodiscard]] static std::vector<Point2> parameterize_seam_disk(
            std::span<const Point3> p_vertices, std::span<const Index> p_boundary,
            const HalfEdgeMesh &p_reference_topology = {});

        /// Triangulates a harmonic junction disk with additive interval dynamic programming.
        /// @param[in] p_loop Existing boundary in incident-face winding order.
        /// @param[in] p_mesh Physical source mesh and the current network candidate.
        /// @param[in] p_limits Soft angle and normal preferences.
        /// @param[in] p_reference_topology Optional reference disk in local boundary numbering.
        /// @param[in] p_excluded_faces Existing faces omitted from this local replacement solve.
        /// @return Reverse-wound disk triangles using only the original boundary controls.
        [[nodiscard]] static HalfEdgeMesh stitch_disk_candidate(
            std::span<const Index> p_loop, const TriangleMesh &p_mesh, const StitchingLimits &p_limits,
            const HalfEdgeMesh &p_reference_topology = {}, std::span<const Index> p_excluded_faces = {});

        /// Selects a valid disk with the common face and adjacent-normal costs.
        /// @param[in] p_loop Incident-face boundary order of the complete disk.
        /// @param[in] p_mesh Physical source and already established network faces.
        /// @param[in] p_limits Soft physical quality targets.
        /// @param[in] p_reference_topology Optional reference disk in local boundary numbering.
        /// @param[in] p_excluded_faces Existing faces omitted from this local replacement solve.
        /// @return Geometrically and topologically checked local disk connectivity.
        [[nodiscard]] static HalfEdgeMesh stitch_polygon(
            std::span<const Index> p_loop, const TriangleMesh &p_mesh, const StitchingLimits &p_limits,
            const HalfEdgeMesh &p_reference_topology = {}, std::span<const Index> p_excluded_faces = {});

        /// Solves a long interface as adjoining harmonic rectangular disk blocks.
        /// @param[in] p_first Source rail in strip traversal order.
        /// @param[in] p_second Target rail in reverse boundary traversal.
        /// @param[in] p_mesh Existing physical source and previously completed interfaces.
        /// @param[in] p_reverse Reverses output winding for a reflected source copy.
        /// @param[in] p_limits Soft physical quality targets.
        /// @return A checked strip using every input rail edge and no temporary control sites.
        [[nodiscard]] static HalfEdgeMesh stitch_rectangular_blocks(std::span<const Index> p_first,
                                                                             std::span<const Index> p_second,
                                                                             const TriangleMesh &p_mesh,
                                                                             const bool p_reverse,
                                                                             const StitchingLimits &p_limits);

        /// Separates planar end-face runs before solving the curved connecting strip.
        /// @param[in] p_first First directed rim.
        /// @param[in] p_second Opposite rim in reverse boundary order.
        /// @param[in] p_mesh Existing physical mesh.
        /// @param[in] p_reverse Reverses the strip winding for a reflected tile.
        /// @param[in] p_limits Soft normal-angle and minimum triangle-angle targets.
        /// @return Planar interval-DP triangles followed by the normal-compatible strip path.
        [[nodiscard]] static HalfEdgeMesh stitch_strip(std::span<const Index> p_first,
                                                                std::span<const Index> p_second,
                                                                const TriangleMesh &p_mesh,
                                                                const bool p_reverse,
                                                                const StitchingLimits &p_limits);

        /// Closes junction loops between stitched boundary strips using their existing rim vertices.
        /// @param[in,out] p_mesh Copied source faces and inter-patch strips.
        /// @param[in] p_patch Original boundary vertex provenance.
        /// @param[in] p_group Copy transformations.
        /// @param[in] p_limits Soft normal-angle and minimum triangle-angle targets.
        static void close_junctions(TriangleMesh &p_mesh, const SymmetryPatch &p_patch,
                                                          std::span<const AffineTransform> p_group,
                                                          const StitchingLimits &p_limits);

        /// Optimizes junctions and adjoining strips together through overlapping harmonic disk pockets.
        /// @param[in,out] p_mesh Borrowed complete network candidate edited in place.
        /// @param[in] p_preserved_faces Leading copied source and prescribed faces protected from changes.
        /// @param[in] p_limits Soft physical quality preferences.
        static void optimize_network(TriangleMesh &p_mesh,
                                                           const std::size_t p_preserved_faces,
                                                           const StitchingLimits &p_limits);

        /// Triangulates the planar convex hull while retaining prescribed noncrossing segments.
        /// @param[in] p_points Distinct planar sites in output vertex numbering.
        /// @param[in] p_segments Undirected constrained endpoint pairs, split at intermediate sites.
        /// @return Counterclockwise triangles covering the convex hull with every constraint present.
        /// @throws NumericalError Constraints cross or a segment cavity cannot be retriangulated.
        [[nodiscard]] static HalfEdgeMesh triangulate_constrained(
            std::span<const Point2> p_points, std::span<const std::array<Index, 2>> p_segments);

        /// Establishes constrained disk connectivity for supported planar multi-port junctions.
        /// @param[in,out] p_mesh Borrowed copied source topology extended in place.
        /// @param[in] p_limits Supported source planes and soft triangle preferences.
        static void complete_planar_junctions(TriangleMesh &p_mesh,
                                                                    const StitchingLimits &p_limits);

        /// Copies source faces and records each primary/image relation during vertex creation.
        /// Optimizes the complete stitched mesh with the shared edge-flip algorithm.
        /// @param[in] p_patch Retained source topology and boundary edges.
        /// @param[in] p_group Group transformations for all copies.
        /// @param[in] p_limits Soft angle targets and supported source planes.
        /// @return Stitched mesh and correspondence in copy order.
        [[nodiscard]] SymmetricMesh copy_and_stitch(const SymmetryPatch &p_patch,
                                                    std::span<const AffineTransform> p_group,
                                                    const StitchingLimits &p_limits) const;
    };
} // namespace cpgeo::detail
