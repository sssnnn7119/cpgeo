#pragma once

#include <array>
#include <exception>
#include <functional>
#include <map>
#include <numbers>
#include <optional>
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
    struct SurfaceState;

    /// Cuts complete source faces, copies the primary patch and stitches its open boundaries.
    class SurfaceSymmetry
    {
      public:
        /// Builds a symmetric control mesh with a fixed prefix and copy-time correspondence.
        /// @param[in] p_source Original physical control mesh.
        /// @param[in] p_options Finite generators, primary direction, spacing and fixed controls.
        /// @param[in] p_surface Original evaluator for reconstruction samples. Omit for control meshes.
        /// @return Closed mesh and indexed affine transformations.
        [[nodiscard]] SymmetricMesh build_group(const SurfaceSnapshot &p_source,
                                                const SymmetryGroup &p_options,
                                                std::optional<std::reference_wrapper<const SurfaceState>> p_surface = {}) const;

        static void validate_restored(const SurfaceSnapshot &p_snapshot);
        [[nodiscard]] static bool optimize_reconstruction_edges(SurfaceSnapshot &p_geometry, double p_spacing);
        static void validate_seams(const TriangleMesh &p_mesh, std::size_t p_preserved_faces);

      private:
        /// Face-first primary selection and its directed source boundary provenance.
        struct CutRegion
        {
            std::vector<char> m_retained_faces;
            std::vector<char> m_face_vertices; ///< Source vertices used by complete retained faces.
            /// Omitted-face edge start, edge end and opposite source vertex.
            std::vector<std::array<Index, 3>> m_boundary_edges;
        };

        /// Source vertices and complete faces retained inside one fundamental region.
        struct SymmetryPatch
        {
            TriangleMesh m_mesh;
            std::vector<Index> m_source_indices;
            /// Directed source edges bounding omitted triangles: start, end, neighboring group element.
            std::vector<std::array<Index, 3>> m_boundary_edges;
            /// Primary vertices whose source fan reaches a wall: vertex, neighboring group element.
            std::vector<std::array<Index, 2>> m_corner_neighbors;
        };

        /// Region-local edge incidence and face bounds using stable source face indices.
        struct StitchingContext
        {
            /// Boundary face index, or -1 when the edge already has multiple incident faces.
            std::map<std::pair<Index, Index>, Index> m_incident_faces;
            struct FaceBounds
            {
                Index m_face;
                std::array<double, 6> m_box;
                double m_prefix_max;
            };

            std::size_t m_sweep_axis = 0;
            std::vector<FaceBounds> m_faces;
        };

        /// Directed network port paired by a symmetry element and its inverse.
        struct SeamInterface
        {
            Index m_source_copy = -1;
            Index m_source_neighbor = -1;
            bool m_reverse_faces = false;
            std::vector<Index> m_first_chain;
            /// A bounded ordered set of cyclic alignments in reverse boundary traversal.
            std::vector<std::vector<Index>> m_second_candidates;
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

        /// Source ownership after joining rotational branches.
        enum class Membership : signed char { geometric, restored, excluded };

        /// Connected component of source faces in a single rotation sector.
        struct SectorRegion
        {
            std::size_t m_sector;
            Point3 m_center{};
            double m_area = 0.;
        };

        struct CutDomain
        {
            std::vector<AffineTransform> m_group;
            std::vector<Index> m_inverse_indices; ///< Group index of each inverse action.
            Point3 m_center{}, m_direction{};
            std::vector<CuttingPlane> m_planes;
            std::vector<char> m_active_planes; ///< Bisectors bounding the primary region.
            std::vector<char> m_fixed;
            /// One override per original control when a radial cut has been cancelled.
            std::vector<Membership> m_membership;
            MeshQualityOptions m_limits;
            std::size_t m_backtrack_limit = 64;
            std::optional<std::reference_wrapper<const SurfaceState>> m_surface;
            std::span<const Point3> m_sample_nodes;
        };

        /// Classifies a wall by its group action.
        /// @param[in] p_domain Symmetry group and inverse indices.
        /// @param[in] p_wall Neighboring copy index.
        /// @return True for a reflection across a physical plane.
        [[nodiscard]] static bool is_mirror(const CutDomain &p_domain, Index p_wall);

        /// Repositions retained near-mirror samples by evaluating the original surface.
        /// @param[in,out] p_patch Cut patch in primary numbering before group replication.
        /// @param[in] p_domain Mirror planes, reference samples and fixed controls.
        static void space_mirror_samples(SymmetryPatch &p_patch, const CutDomain &p_domain);

        struct SeamQuality
        {
            double m_longest_edge = 0.;
            double m_worst_normal_cost = 0.;
            double m_minimum_angle = std::numbers::pi;
            double m_cost = 0.;
        };

        struct CutCandidate
        {
            SymmetricMesh m_stitched;
            SeamQuality m_quality;
            std::vector<Index> m_source_indices;
        };

        /// Builds the group, bisectors, quality limits and source fixed mask for the cut search.
        static CutDomain prepare_cut_domain(const TriangleMesh &p_source, const SymmetryGroup &p_options);
        /// Compares complete stitched meshes across cut widths and boundary refinements.
        std::optional<CutCandidate> select_stitched_cut(
            const TriangleMesh &p_source, const SymmetryGroup &p_options, const CutDomain &p_domain,
            std::exception_ptr &p_last_failure) const;
        /// Stitches a single cut with both same-side and cross-strip moves.
        /// @param[in] p_patch Retained primary vertices, faces and seam boundaries.
        /// @param[in] p_original_count Number of original primary vertices preceding any inserted sites.
        /// @param[in] p_domain Group, quality targets and backtracking limit.
        /// @param[out] p_last_failure Most recent geometric failure if this cut cannot be stitched.
        /// @return A closed candidate and its quality, or an empty result on failure.
        std::optional<CutCandidate> stitch_candidate(const SymmetryPatch &p_patch, std::size_t p_original_count,
                                                     const CutDomain &p_domain, std::exception_ptr &p_last_failure) const;
        /// Restores or inserts boundary controls and evaluates the adjusted cut.
        std::optional<CutCandidate> stitch_refined_boundary(const TriangleMesh &p_source, const SymmetryPatch &p_patch,
            const CutDomain &p_domain, const SymmetryGroup &p_options, double p_width, std::exception_ptr &p_last_failure) const;
        /// Measures angles, edge lengths and costs on newly constructed faces.
        static SeamQuality seam_quality(const TriangleMesh &p_mesh, std::size_t p_order, std::size_t p_original_primaries,
                                        std::size_t p_faces_per_copy, const MeshQualityOptions &p_quality);
        /// Checks the retained seams and rejects coincident symmetry images.
        /// @param[in] p_candidate Stitched mesh before the fixed-prefix permutation.
        /// @param[in] p_domain Cutting planes and source membership.
        /// @param[in] p_tolerance Minimum physical seam clearance.
        static void validate_cut_clearance(const CutCandidate &p_candidate, const CutDomain &p_domain,
                                           double p_tolerance);
        /// Places fixed primary and image controls first in both the mesh and its correspondence table.
        static void index_fixed_orbits(SymmetricMesh &p_stitched, std::span<const Index> p_source_indices, std::span<const char> p_fixed);

        /// Checks a junction fan for repeated directed edges and interior intersections.
        /// @param[in] p_mesh Physical positions used by all proposed faces.
        /// @param[in] p_triangles Candidate patch connectivity.
        /// @return True if any pair of proposed faces conflicts.
        [[nodiscard]] static bool has_seam_conflict(const TriangleMesh &p_mesh, std::span<const Triangle> p_triangles);

        /// Builds reusable topology and collision data for a bounded seam solve.
        /// @param[in] p_mesh Existing physical triangles.
        /// @param[in] p_first First rim or complete junction loop containing its candidate controls.
        /// @param[in] p_second Optional other rim; both rims together cover every candidate control.
        /// @return Edge incidence and existing faces overlapping the rim region.
        [[nodiscard]] static StitchingContext stitching_context(const TriangleMesh &p_mesh, std::span<const Index> p_first,
                                           std::span<const Index> p_second = {});

        /// Checks a candidate against existing edge incidence, winding, positive area and intersections.
        /// @param[in] p_mesh Existing physical triangles.
        /// @param[in] p_context Existing edge incidence and nearby face bounds.
        /// @param[in] p_triangle Proposed triangle in final physical winding.
        /// @return Whether the triangle has positive area and extends only open boundary edges.
        [[nodiscard]] static bool boundary_compatible(const TriangleMesh &p_mesh, const StitchingContext &p_context,
                                 const Triangle &p_triangle);

        /// Adds the shared face cost and shared normal costs across existing source edges.
        /// @param[in] p_mesh Physical controls and existing network faces.
        /// @param[in] p_context Existing edge incidence for this solve.
        /// @param[in] p_triangle Candidate in final physical winding.
        /// @param[in] p_limits Preferred minimum angle and adjacent normal cosine.
        /// @return Additive finite cost for positive-area candidates, infinity for degenerate faces.
        [[nodiscard]] static double candidate_cost(const TriangleMesh &p_mesh, const StitchingContext &p_context,
                              const Triangle &p_triangle, const MeshQualityOptions &p_limits);

        /// Scores a complete patch with each internal adjacent-normal term counted once.
        /// @param[in] p_mesh Physical controls and existing faces outside the patch.
        /// @param[in] p_context Existing boundary incidence for this patch.
        /// @param[in] p_triangles Proposed patch faces in physical winding.
        /// @param[in] p_limits Shared soft quality targets.
        /// @return Mean cost of faces and their internal and boundary adjacencies.
        [[nodiscard]] static double patch_cost(const TriangleMesh &p_mesh, const StitchingContext &p_context,
                                                std::span<const Triangle> p_triangles,
                                                const MeshQualityOptions &p_limits);

        /// One reversible ear or bridge on the current pair of fronts.
        struct StripMove
        {
            double m_cost;
            Triangle m_face;
            std::size_t m_side;
            bool m_ear;
            Index m_removed;
        };

        /// Ranked choices at one depth of the iterative strip search.
        struct StripDecision
        {
            std::array<StripMove, 4> m_moves{};
            std::size_t m_count = 0, m_next = 0;
        };

        /// Greedily adds a bridge or ear, undoing failed choices on either rail.
        /// @param[in] p_first First rim in strip order.
        /// @param[in] p_second Second rim in reverse boundary order.
        /// @param[in] p_mesh Physical mesh with previous strips and junctions.
        /// @param[in] p_context Existing faces and edge incidences near this strip.
        /// @param[in] p_reverse Reverses winding on reflected copies.
        /// @param[in] p_domain Shared quality targets, fixed sites and backtracking limit.
        /// @param[in] p_sources Source index per primary site, in copy order.
        /// @return A complete strip with the supplied oriented boundary.
        [[nodiscard]] static HalfEdgeMesh stitch_strip_path(
            std::span<const Index> p_first, std::span<const Index> p_second, const TriangleMesh &p_mesh,
            const StitchingContext &p_context, bool p_reverse, const CutDomain &p_domain,
            std::span<const Index> p_sources);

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

        /// Tests one rotation orbit at a time on the region adjacency graph.
        /// @param[in] p_regions Face components of the fully cut mesh.
        /// @param[in] p_seams Unordered pairs of adjacent component indices.
        /// @param[in] p_step Rotation from the primary sector to the next sector.
        /// @param[in] p_order Number of rotation sectors.
        /// @return Component mask of the reconnected primary region.
        /// @throws NumericalError No single orbit separates the required copies.
        [[nodiscard]] static std::vector<char> select_seam_orbit(
            std::span<const SectorRegion> p_regions, const std::set<std::pair<Index, Index>> &p_seams,
            const AffineTransform &p_step, std::size_t p_order);

        /// Selects one orbit of rotation seams and restores all remaining interfaces.
        /// @param[in] p_mesh Closed source mesh with physical control coordinates.
        /// @param[in] p_domain Group, primary direction and active walls.
        /// @return Vertex membership overrides for branches crossing a cancelled cut.
        [[nodiscard]] static std::vector<Membership> select_primary_region(
            const TriangleMesh &p_mesh, const CutDomain &p_domain);

        /// Retains source faces and grows an optional collar from actual chamber boundaries.
        /// @param[in] p_mesh Closed oriented source mesh with unchanged physical positions.
        /// @param[in] p_clearance Effective clearance after joining cancelled cuts.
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
        /// @param[in] p_domain Prepared cutting planes, active walls and physical mesh spacing.
        /// @param[in] p_margin Preferred boundary collar width, reduced locally at protected necks.
        /// @param[in] p_collar_anchors Optional fixed and reusable controls protected during collar erosion.
        /// @return Primary mesh, source vertex indices and directed boundary edges.
        [[nodiscard]] SymmetryPatch extract_patch(const TriangleMesh &p_source, const CutDomain &p_domain,
                                                  double p_margin, std::span<const Index> p_collar_anchors) const;

        struct BoundaryRefinement
        {
            /// Source edge endpoints and interpolation weight measured from the smaller index.
            std::map<std::pair<Index, Index>, double> m_edge_fractions;
            /// Original controls close to the target rail, protected from optional collar erosion.
            std::set<Index> m_restore;
        };

        /// Plans local subdivisions and reuses controls on the cut-facing side.
        /// @param[in] p_source Source mesh before cutting.
        /// @param[in] p_patch Primary region with wall-labeled edges.
        /// @param[in] p_domain Cutting planes, inverse walls and fixed labels.
        /// @param[in] p_spacing Target physical spacing.
        /// @return Selected source edges and controls to retain.
        [[nodiscard]] static BoundaryRefinement plan_boundary_refinement(
            const TriangleMesh &p_source, const SymmetryPatch &p_patch,
            const CutDomain &p_domain, double p_spacing);

        /// Subdivide both incident triangles at each edge site, preserving original vertex numbering.
        [[nodiscard]] static TriangleMesh subdivide_boundary_edges(const TriangleMesh &p_source,
                                                                    const BoundaryRefinement &p_plan);

        /// Finds a minimum-cost bijection between equally sized seam-port sets.
        /// @param[in] p_costs Row-major square costs; infinity forbids a row/column pairing.
        /// @param[in] p_count Number of source and destination entries.
        /// @return Destination column for every source row, in source order.
        /// @throws NumericalError No finite complete assignment exists.
        [[nodiscard]] static std::vector<Index> minimum_assignment(std::span<const double> p_costs,
                                                                   std::size_t p_count);

        /// Signed incidence of each copied edge. Oppositely oriented faces cancel.
        using EdgeWindings = std::map<std::pair<Index, Index>, int>;

        /// Pairs all network ports using group composition, inverse walls and a global bijection.
        /// @param[in] p_patch Retained primary topology and wall-labeled boundary chains.
        /// @param[in] p_domain Group actions and inverse-wall indices.
        /// @param[in] p_mesh Copied primary faces.
        /// @param[in] p_windings Oriented edge use after copying the primary faces.
        /// @return Disjoint interfaces with a bounded set of closed-loop alignments.
        [[nodiscard]] std::vector<SeamInterface> pair_interfaces(const SymmetryPatch &p_patch,
                                                                 const CutDomain &p_domain,
                                                                 const TriangleMesh &p_mesh,
                                                                 const EdgeWindings &p_windings) const;

        /// Reserve strip boundaries, triangulate multi-way junctions about a common rim pole,
        /// and append any remaining mirrored ring interfaces to the zipper schedule.
        static void connect_junctions(TriangleMesh &p_mesh, const SymmetryPatch &p_patch,
                                      std::span<const AffineTransform> p_group,
                                      std::vector<SeamInterface> &p_interfaces, EdgeWindings p_windings,
                                      const MeshQualityOptions &p_limits);

        /// Copies the primary vertices and faces under every group action.
        static SymmetricMesh copy_primary_patch(const SymmetryPatch &p_patch, std::span<const AffineTransform> p_group);
        /// Collects oriented edge incidence for interface pairing.
        static EdgeWindings copied_edge_windings(const HalfEdgeMesh &p_topology);
        /// Compares both traversal directions at the first feasible alignment.
        /// @param[in] p_mesh Copied faces, junctions and completed strips.
        /// @param[in] p_interface Paired boundary chains and winding.
        /// @param[in] p_domain Quality targets, fixed sites and backtracking limit.
        /// @param[in] p_sources Original vertex indices in primary order.
        /// @return Valid strip with the lower mean patch cost.
        static HalfEdgeMesh select_zipper_strip(const TriangleMesh &p_mesh, const SeamInterface &p_interface,
                                               const CutDomain &p_domain, std::span<const Index> p_sources);
        /// Checks closure and optimizes seam diagonals with geometric rollback.
        static void optimize_closed_seams(TriangleMesh &p_mesh, std::size_t p_preserved_faces,
                                          std::size_t p_copy_size, const MeshQualityOptions &p_limits);

        /// Copies source faces and records each primary/image relation during vertex creation.
        /// Preserves copied faces and the validated junction and strip triangulations.
        /// @param[in] p_patch Retained source topology and boundary edges.
        /// @param[in] p_domain Group transformations, mesh quality targets and backtracking limit.
        /// @return Stitched mesh and correspondence in copy order.
        [[nodiscard]] SymmetricMesh copy_and_stitch(const SymmetryPatch &p_patch,
                                                    const CutDomain &p_domain) const;
    };
} // namespace cpgeo::detail
