<a id="section-reconstructor"></a>

<a id="type-detail-surfacereconstructor"></a>

# 采样、重建与样条拟合

[内核目录](../cpp_kernel.md) · [声明](../../src/include/detail/surface_reconstructor.h) · [实现](../../src/kernel/detail/surface_reconstructor.cpp)

重建器借用构建器与映射器，分别生成采样网格、候选控制网格和张量积样条面片。

| 入口 | 计算域 | 结果 |
| --- | --- | --- |
| `sample_reference_mesh` | 在参考球上布点，以物理边长控制采样密度 | 参考球坐标与三角连接 |
| `sample_mesh` | 将参考球采样点映射到源曲面 | 物理坐标与三角连接 |
| `reconstruct` | 由采样网格构建候选曲面，按选项匹配控制点 | 候选状态与固定点新编号 |
| `fit_spline_patches` | 在参数子区逐片拟合，评估验证点误差 | 样条面片、参数域与误差统计 |

## 重建入口与阶段

| 执行顺序 | 实现入口 | 阶段结果 |
| --- | --- | --- |
| 1. 曲面撒点 | `sample_mesh` | 调整参考种子密度，逐轮分片平滑与翻边，映射到物理曲面并恢复固定点坐标 |
| 2. 应用实例对称约束 | `apply_sample_symmetry` | 切出主区、复制网格、缝合接缝，生成控制点对应表 |
| 3. 参数化 | `SurfaceBuilder::build` | 按候选网格的连接建立参考域，登记固定点及群作用对应表 |
| 4. 全域翻边 | `SurfaceSymmetry::optimize_reconstruction_edges` | 按物理质量选取对角线，连接改变后重建参考域和支撑索引 |
| 5. 最小化匹配误差 | `fit_control_points` | 按拟合开关求解自由控制点位移，对称分支求解主区轨道自由度 |

独立采样和重建共用 `sample_mesh` 与 `sample_reference_mesh`。独立采样默认允许所有种子移动。重建传入曲面保存的固定控制点索引，将对应种子放在前缀。两条入口默认沿用源控制网格的半边连接，自定义参考种子使用球面三角剖分。

采样在 `refine_reference_mesh` 中先调用 `adapt_seed_density`。每轮密度调整按物理边长排列候选边，由 `apply_seed_edits` 收缩短边、分裂长边。随后每轮构造分片，调用 `run_patch_sweep` 最小化势能，待各分片提交后翻边。重建时，密度调整和每轮平滑后的翻边均采用固定点原物理坐标评价边长与三角形质量，其他种子使用曲面映射坐标。纯采样采用曲面映射坐标。普通模型与对称模型共用此采样阶段。实例的生成元决定采样后的切割、复制与缝合操作。

## 从采样网格到控制网格

设 $h$ 为目标物理边长。密度调整按映射后的位置量取边长。两个自由端点间短于 $0.5h$ 的边进入收缩队列，长于 $1.5h$ 且含自由端点的边进入分裂队列。两类操作都以参考球端点向量之和的单位方向作为中点。

平滑时将可动节点移入局部球极参数图。设 $X_i$ 为第 $i$ 个弹簧端点的物理位置，每片按 $E=\sum_{(i,j)\in E_{\rm patch}}\lVert X_i-X_j\rVert^4$ 优化图上坐标，再提升到参考球。

重建时，连接固定控制点的弹簧以该点的原始物理坐标为端点。自由端点取源曲面的映射坐标。独立采样时，两端均取映射坐标。含固定控制点的重建分片以本次分片优化开始时各弹簧的物理边长计算均方根。完整牛顿试步通过参考球定向和体积检查后，将各活动顶点映射回源曲面。所有活动顶点从当前物理位置到试步物理位置的直线距离均小于等于该均方根的 0.1% 时，触发小步停止。

翻边使用映射后的物理坐标计分，连接关系仍索引同一批参考节点。物理采样沿用这组连接，将顶点替换为源曲面的求值结果。

重建器在平滑结束后遍历整个候选网格的内边。翻边改变连接时，构建器按选定的半边拓扑重新生成参考球节点、支撑半径及邻域索引。启用拟合时，以 $P_0$ 表示候选控制点，$B$ 表示拟合查询行的稀疏基函数矩阵，$Y$ 表示查询行的目标位置。$R$ 将自由控制点位移 $d$ 展开为整张控制网格的位移，固定控制点在该映射中对应零行。两类曲面共用正则化共轭梯度最小二乘求解器（CGLS），目标为

$$
\min_d \; \lVert BRd-(Y-BP_0)\rVert_2^2 + \alpha\lVert d\rVert_2^2 .
$$

| 曲面 | 查询行与目标 $Y$ | 自由度与位移提交 |
| --- | --- | --- |
| 普通曲面 | 全部参考节点。固定行取源曲面采样位置，其余行取候选控制点坐标。 | 按三个坐标分量分别求解，自由点直接施加位移。 |
| 对称曲面 | 主区参考节点，各行均取相应主控制点的候选坐标。 | 自由主点的 XYZ 联合求解。固定轨道和接缝轨道锁定，各副本按对称变换的线性部分传递位移。提交前对复制后的网格做接缝有效性检查，按需折半回溯。 |

样条拟合使用独立的参数分区。每张子片在两个参数方向上依次解一维插值系统，得到张量积三次 B 样条控制网。面片上的位置可写为 $S(u,v)=\sum_{i,j}N_{i,3}(u)N_{j,3}(v)P_{ij}$。实现沿共享边协调相邻片，并用采样误差选择细分位置。

[参考球构建](surface_builder.md) · [曲面映射与基函数](surface_mapper.md)


**成员数据**

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_builder` | `const SurfaceBuilder &` | 负责构建参考域和候选状态的组件。 |
| `m_mapper` | `const SurfaceMapper &` | 负责曲面求值及基函数查询的组件。 |

<details>
<summary>完整类声明</summary>

```cpp
class SurfaceReconstructor
{
public:
    SurfaceReconstructor(const SurfaceBuilder &p_builder, const SurfaceMapper &p_mapper);
    [[nodiscard]] TriangleMesh sample_reference_mesh(
        const SurfaceState &p_source, const SamplingOptions &p_options, std::span<const Point3> p_initial_nodes,
        std::size_t p_fixed_count, std::span<const Index> p_fixed_control_indices = {}) const;
    [[nodiscard]] TriangleMesh sample_mesh(
        const SurfaceState &p_source, const SamplingOptions &p_options, std::span<const Point3> p_initial_nodes,
        std::size_t p_fixed_count, std::span<const Index> p_fixed_control_indices = {}) const;
    [[nodiscard]] SplineFit fit_spline_patches(const SurfaceState &p_source, const FitOptions &p_options) const;
    [[nodiscard]] SurfaceState reconstruct(const SurfaceState &p_source,
                                           const ReconstructionOptions &p_options) const;

private:
    static void apply_sample_symmetry(SymmetricMesh &p_controls, const SymmetryGroup &p_constraints);
    struct SmoothingPatch
    {
        std::vector<Index> m_vertex_indices;
        std::size_t m_active_count{};
        std::vector<std::array<Index, 2>> m_edges;
        std::vector<Triangle> m_faces;
        std::vector<Index> m_source_faces;
        double m_volume_budget6{};
    };
    struct SplineTile
    {
        Index m_face{};
        std::array<double, 4> m_bounds{};
        std::vector<Point2> m_nodes;
    };
    struct CubicBasis
    {
        Index m_first;
        std::array<double,4> m_value;
        std::array<double,4> m_derivative;
    };
    struct PatchEvaluation
    {
        Point3 m_position;
        Point3 m_tangent_u;
        Point3 m_tangent_v;
    };

    struct SeamProbe
    {
        Point2 m_parameters;
        Point3 m_normal;
    };
    struct SplineTileCheck
    {
        std::size_t m_sample_count{};
        double m_squared_error_sum{};
        double m_max_error{};
        std::array<std::vector<bool>, 2> m_split_intervals;
        std::vector<SeamProbe> m_seam_probes;
    };
    void refine_reference_mesh(const SurfaceState &p_state, const SamplingOptions &p_options,
                               TriangleMesh &p_mesh, std::size_t p_fixed,
                               std::span<const Index> p_fixed_control_indices) const;
    using SeedEdge = std::tuple<double, Index, Index>;
    enum class DensityChange { none, collapsed, split };
    static std::vector<SeedEdge> rank_seed_edges(const TriangleMesh &p_mesh, std::span<const Point3> p_positions,
                                                 double p_size, std::size_t p_fixed);
    static DensityChange apply_seed_edits(TriangleMesh &p_mesh, std::span<const SeedEdge> p_candidates);
    void adapt_seed_density(const SurfaceState &p_source, TriangleMesh &p_reference_mesh,
                                                  double p_seed_size, std::size_t p_fixed_count,
                            std::span<const Index> p_fixed_control_indices) const;
    [[nodiscard]] static std::vector<SmoothingPatch> build_smoothing_patches(std::span<const Point3> p_reference_vertices,
                                                                             const HalfEdgeMesh &p_topology, std::size_t p_fixed_count);
    [[nodiscard]] std::vector<Point3> run_patch_sweep(const SurfaceState &p_source,
                                                      std::span<const SmoothingPatch> p_patches,
                                                      std::vector<Point3> p_reference_vertices,
                                                      std::span<const Index> p_fixed_control_indices) const;
    [[nodiscard]] std::vector<Point3> smooth_patch(const SurfaceState &p_source, const SmoothingPatch &p_patch,
                                                   std::vector<Point3> p_local_vertices,
                                                   std::span<const Index> p_fixed_control_indices) const;
    void fit_control_points(SurfaceState &p_candidate, std::span<const Point3> p_fixed_targets,
                            double p_matching_alpha) const;
    [[nodiscard]] std::vector<SplineTile> partition_spline_tiles(const SurfaceState &p_source,
                                                                 const std::optional<AxialChart> &p_chart, const FitOptions &p_options) const;
    [[nodiscard]] SplineFit fit_spline_tiles(const SurfaceState &p_source, std::vector<SplineTile> p_tiles,
                                             const std::optional<AxialChart> &p_chart, const FitOptions &p_options) const;
    static void share_spline_boundaries(std::span<const SplineTile> p_tiles, std::span<SplinePatch> p_patches);
    [[nodiscard]] static SplineTileCheck check_spline_tile(const SurfaceState &p_state, const SplineTile &p_tile,
                                                           const SplinePatch &p_patch, const std::optional<AxialChart> &p_chart,
                                                           double p_tolerance);
    [[nodiscard]] static Point3 tile_cube_site(const SplineTile &p_tile, const Point2 &p_parameters);
    [[nodiscard]] static SphereFrame choose_patch_frame(std::span<const Point3> p_movable_vertices);
    [[nodiscard]] static Point3 normalize_chart_axis(Point3 p_direction);
    [[nodiscard]] static std::vector<SplineTile> split_strip(std::vector<SplineTile> p_tiles,
                                                             int p_axis, double p_split_coordinate);
    [[nodiscard]] static std::optional<AxialChart> select_axial_chart(const SurfaceSnapshot &p_geometry);
    [[nodiscard]] static Point3 to_cube(const Point3 &p_reference_point, const std::optional<AxialChart> &p_chart);
    [[nodiscard]] static Point3 from_cube(const Point3 &p_cube, const std::optional<AxialChart> &p_chart);
    [[nodiscard]] static std::array<int, 2> face_axes(Index p_face);
    [[nodiscard]] static Point3 cube_site(Index p_face, double p_u_parameter, double p_v_parameter);
    [[nodiscard]] static std::vector<double> spline_sites(std::span<const double> p_breaks);
    [[nodiscard]] static PatchEvaluation evaluate_patch(const SplinePatch &p_patch, const CubicBasis &p_u_basis,
                                                    const CubicBasis &p_v_basis, bool p_tangents);
    [[nodiscard]] static double spline_dot_product(const Point3 &p_first_vector,
                                                    const Point3 &p_second_vector);
    [[nodiscard]] static Point3 normalize_spline_direction(Point3 p_direction);
    [[nodiscard]] static double spline_knot(std::span<const double> p_breaks, int p_knot_index);
    [[nodiscard]] static CubicBasis evaluate_cubic_basis(std::span<const double> p_breaks,
                                                         double p_parameter);
    [[nodiscard]] static std::vector<Point3> solve_spline_axis(std::span<const double> p_breaks,
                                                               std::vector<Point3> p_values,
                                                               int p_stride, int p_lines);

    const SurfaceBuilder &m_builder;
    const SurfaceMapper &m_mapper;
};
```

</details>

<a id="reconstructor-public"></a>

## 公有接口

| 成员函数 | 访问级别 | 用途 |
| --- | --- | --- |
| [`SurfaceReconstructor`](#fn-cpgeo-detail-surfacereconstructor-surfacereconstructor) | 公有（`public`） | 借用构建器和映射器，建立供采样、拟合及重建使用的组件。 |
| [`sample_reference_mesh`](#fn-cpgeo-detail-surfacereconstructor-sample-reference-mesh) | 公有（`public`） | 在参考球上调整种子密度并执行指定轮数的分片平滑。 |
| [`sample_mesh`](#fn-cpgeo-detail-surfacereconstructor-sample-mesh) | 公有（`public`） | 把参考采样网格映射到物理空间。 |
| [`reconstruct`](#fn-cpgeo-detail-surfacereconstructor-reconstruct) | 公有（`public`） | 从原曲面构建候选状态，精确保留指定控制点的物理位置，供主类提交。 |
| [`fit_spline_patches`](#fn-cpgeo-detail-surfacereconstructor-fit-spline-patches) | 公有（`public`） | 在指定的采样位置公差内，以双三次 B 样条面片逼近曲面。 |

### 构造与借用关系

<a id="fn-cpgeo-detail-surfacereconstructor-surfacereconstructor"></a>

#### `SurfaceReconstructor`

```cpp
SurfaceReconstructor(const SurfaceBuilder &p_builder, const SurfaceMapper &p_mapper);
```

**功能**　借用构建器和映射器，建立供采样、拟合及重建使用的组件。

**所属类**　`cpgeo::detail::SurfaceReconstructor`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_builder` | 输入 | `const SurfaceBuilder &` | 借用的构建器。其生命周期覆盖本重建器。 |
| `p_mapper` | 输入 | `const SurfaceMapper &` | 借用的映射器。其生命周期覆盖本重建器。 |

**返回值**　构造函数，结果为当前实例。

### 采样与分片平滑

显式传入的有序种子的球面连接关系由 [`utils::triangulate_unit_sphere`](triangulation.md#fn-cpgeo-utils-triangulate-unit-sphere) 生成。采样器按物理边长调整种子密度，并在密度调整和分片平滑中保留固定种子的坐标和索引。每轮平滑开始时，把重叠三角面的体积额度分给涉及它的分片。独立分片可以并行，存在读写冲突的分片按序提交。所有分片提交后再翻边，进入下一轮。整轮 5% 的体积约束按轮次入口的参考球连接关系计算。

<a id="fn-cpgeo-detail-surfacereconstructor-sample-reference-mesh"></a>

#### `sample_reference_mesh`

```cpp
[[nodiscard]] TriangleMesh sample_reference_mesh(
    const SurfaceState &p_source, const SamplingOptions &p_options, std::span<const Point3> p_initial_nodes,
    std::size_t p_fixed_count, std::span<const Index> p_fixed_control_indices = {}) const;
```

**功能**　在参考球上调整种子密度并执行指定轮数的分片平滑。

**所属类**　`cpgeo::detail::SurfaceReconstructor`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceState &` | 提供本次操作所需几何和映射的原曲面。 |
| `p_options` | 输入 | `const SamplingOptions &` | 物理目标边长与分片平滑轮数。 |
| `p_initial_nodes` | 输入 | `std::span<const Point3>` | 单位参考球上的有序种子。空视图表示采用曲面当前参考节点。 |
| `p_fixed_count` | 输入 | `std::size_t` | 显式锁定参考坐标的种子前缀长度。默认普通采样取零。 |
| `p_fixed_control_indices` | 输入 | `std::span<const Index>` | 重建传入的源控制点索引，顺序决定固定前缀。此时采用源网格，`p_fixed_count` 取零。独立采样使用空视图。 |

**返回值**　`TriangleMesh`。拥有顶点和连接关系的参考球网格。固定参考种子或指定控制点占据输出网格的固定前缀。

<a id="fn-cpgeo-detail-surfacereconstructor-sample-mesh"></a>

#### `sample_mesh`

```cpp
[[nodiscard]] TriangleMesh sample_mesh(
    const SurfaceState &p_source, const SamplingOptions &p_options, std::span<const Point3> p_initial_nodes,
    std::size_t p_fixed_count, std::span<const Index> p_fixed_control_indices = {}) const;
```

**功能**　把参考采样网格映射到物理空间。

**所属类**　`cpgeo::detail::SurfaceReconstructor`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceState &` | 提供本次操作所需几何和映射的原曲面。 |
| `p_options` | 输入 | `const SamplingOptions &` | 物理目标边长与分片平滑轮数。 |
| `p_initial_nodes` | 输入 | `std::span<const Point3>` | 单位参考球上的有序种子。空视图表示采用曲面当前参考节点。 |
| `p_fixed_count` | 输入 | `std::size_t` | 显式锁定参考坐标的种子前缀长度。默认普通采样取零。 |
| `p_fixed_control_indices` | 输入 | `std::span<const Index>` | 重建传入的源控制点索引，顺序决定固定前缀。此时采用源网格，`p_fixed_count` 取零。独立采样使用空视图。 |

**返回值**　`TriangleMesh`。物理采样网格，相同输入产生与 `sample_reference_mesh` 相同的顶点顺序和连接关系。

### 控制网格重建

<a id="fn-cpgeo-detail-surfacereconstructor-reconstruct"></a>

#### `reconstruct`

```cpp
[[nodiscard]] SurfaceState reconstruct(const SurfaceState &p_source,
                                         const ReconstructionOptions &p_options) const;
```

**功能**　从原曲面构建候选状态，精确保留指定控制点的物理位置，供主类提交。

候选状态由 [`CPGEO::reconstruct()`](surface.md#fn-cpgeo-surface-reconstruct) 提交到曲面实例。

**所属类**　`cpgeo::detail::SurfaceReconstructor`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceState &` | 提供本次操作所需几何和映射的原曲面。 |
| `p_options` | 输入 | `const ReconstructionOptions &` | 采样选项、物理控制点拟合开关及正则化权重。 |

**返回值**　`SurfaceState`。候选状态包含物理网格、参考参数化、当前固定索引及群作用表。

#### 对称重建与主区优化

1. 将实例固定点的参考节点排在种子序列前部。根据映射后的物理边长分裂长边、收缩短边，按指定轮数最小化分片势能并翻边，求值生成采样控制网格，再恢复固定点的物理坐标。
2. 在采样网格中切出主区，复制保留面，在多路交口建立极点连接，沿成对边界缝合。反射副本交换顶点绕序。切割须保全已有固定轨道，缝合须通过闭合性和相交检查。检查失败时返回几何错误，曲面保留调用前的状态。
3. 对已缝合网格建立参考参数化，登记固定点前缀和主区到副本的对应关系。
4. 在平滑后的物理网格上执行一轮全域翻边。设 $E_{ac}$、$E_{bd}$ 为四边形沿两条对角线剖分时的局部质量代价，包含三角形形状与相邻面法向过渡项。候选对角线须降低代价，并使两面最小内角在数值容差内持平或增加。筛选条件包括参考球面正向、物理面内部相离和固定面片边界保护。涉及单个区域内部三角面的替换按群轨道一起提交。
5. 连接改变后，按选定的拓扑重建参考参数化和支撑索引，再由跨区面标记接缝控制点。设 $T_g(x)=R_g x+t_g$，主区自由点位移为 $d$，轨道扩展算子 $P$ 将 $d_i$ 映射到各副本的 $R_g d_i$。设 $B$ 为主区节点的稀疏基函数矩阵，目标残差 $r_i=x_i-S(q_i)$。共轭梯度最小二乘迭代求解

$$
\min_d\;\lVert BPd-r\rVert_2^2+\alpha\lVert d\rVert_2^2 .
$$

控制点匹配从主区坐标计算群像。以 $1, 1/2,\ldots,2^{-11}$ 尝试步长，对整网格检查面退化、闭合性和三角形相交，采用首个通过检查的步长。全部试探触发冲突时沿用本轮起始坐标。

### B 样条面片拟合

<a id="fn-cpgeo-detail-surfacereconstructor-fit-spline-patches"></a>

#### `fit_spline_patches`

```cpp
[[nodiscard]] SplineFit fit_spline_patches(const SurfaceState &p_source, const FitOptions &p_options) const;
```

**功能**　在指定的采样位置公差内，以双三次 B 样条面片逼近曲面。

**所属类**　`cpgeo::detail::SurfaceReconstructor`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceState &` | 提供本次操作所需几何和映射的原曲面。 |
| `p_options` | 输入 | `const FitOptions &` | 位置公差、单轴分段上限与每片目标节点数。 |

**返回值**　`SplineFit`。拟合面片、参数图以及位置误差与接缝误差统计。

[SplineTile](#type-detail-surfacereconstructor-splinetile)

<a id="reconstructor-private"></a>

## 私有函数

| 成员函数 | 访问级别 | 用途 |
| --- | --- | --- |
| [`adapt_seed_density`](#fn-cpgeo-detail-surfacereconstructor-adapt-seed-density) | 私有（`private`） | 根据物理边长分裂长边、收缩短边，同时保留固定种子前缀。 |
| [`build_smoothing_patches`](#fn-cpgeo-detail-surfacereconstructor-build-smoothing-patches) | 私有（`private`），静态（`static`） | 建立重叠分片。 |
| [`run_patch_sweep`](#fn-cpgeo-detail-surfacereconstructor-run-patch-sweep) | 私有（`private`） | 在翻边前执行一轮平滑。 |
| [`smooth_patch`](#fn-cpgeo-detail-surfacereconstructor-smooth-patch) | 私有（`private`） | 在分片自身的投影图中，用带回溯的牛顿迭代优化活动顶点。 |
| [`fit_control_points`](#fn-cpgeo-detail-surfacereconstructor-fit-control-points) | 私有（`private`） | 在候选基函数上进行正则化最小二乘拟合，并精确保持固定控制点位置。 |
| [`partition_spline_tiles`](#fn-cpgeo-detail-surfacereconstructor-partition-spline-tiles) | 私有（`private`） | 按每片目标控制节点数对参考域进行分片。 |
| [`fit_spline_tiles`](#fn-cpgeo-detail-surfacereconstructor-fit-spline-tiles) | 私有（`private`） | 拟合带公共边界曲线的相邻面片，并在规定分段上限内细化。 |

### 采样与分片平滑

<a id="fn-cpgeo-detail-surfacereconstructor-adapt-seed-density"></a>

#### `refine_reference_mesh`

```cpp
void refine_reference_mesh(const SurfaceState &p_state, const SamplingOptions &p_options,
                           TriangleMesh &p_mesh, std::size_t p_fixed,
                           std::span<const Index> p_fixed_control_indices) const;
```

**功能**　按物理边长调整参考网格密度，依次完成分片调和优化与整体翻边。全部阶段原地复用候选坐标和半边拓扑。

**访问级别**　`SurfaceReconstructor` 的私有成员函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_state` | 输入 | `const SurfaceState &` | 物理曲面求值的源状态。 |
| `p_options` | 输入 | `const SamplingOptions &` | 目标间距与分片优化轮数。 |
| `p_mesh` | 输入/输出 | `TriangleMesh &` | 原地编辑的参考球坐标和半边拓扑。 |
| `p_fixed` | 输入 | `std::size_t` | 保留原坐标的固定点前缀长度。 |
| `p_fixed_control_indices` | 输入 | `std::span<const Index>` | 重建时按固定种子顺序排列的源控制点索引，用于读取原始物理坐标。独立采样使用空视图。 |

**返回值**　`void`，结果保存在借用的网格对象中。

#### `adapt_seed_density`

```cpp
void adapt_seed_density(const SurfaceState &p_source, TriangleMesh &p_reference_mesh,
                                                      double p_seed_size, std::size_t p_fixed_count,
                            std::span<const Index> p_fixed_control_indices) const;
```

**功能**　根据物理边长分裂长边、收缩短边，同时保留固定种子前缀。

**所属类**　`cpgeo::detail::SurfaceReconstructor`。

**访问级别**　私有（`private`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceState &` | 提供本次操作所需几何和映射的原曲面。 |
| `p_reference_mesh` | 输入/输出 | `TriangleMesh &` | 借用并原地更新坐标或半边连接，保留固定点约定。 |
| `p_seed_size` | 输入 | `double` | 物理表面上的目标边长，采用模型单位。 |
| `p_fixed_count` | 输入 | `std::size_t` | 种子序列中需要保留参考坐标和索引的前缀长度。 |
| `p_fixed_control_indices` | 输入 | `std::span<const Index>` | 重建种子前缀对应的源控制点索引。边长与翻边评价采用这些点的原物理坐标。空数组采用曲面映射坐标。 |

**返回值**　`void`。更新写入借用的网格对象。

[SmoothingPatch](#type-detail-surfacereconstructor-smoothingpatch)

<a id="fn-cpgeo-detail-surfacereconstructor-build-smoothing-patches"></a>

#### `build_smoothing_patches`

```cpp
[[nodiscard]] static std::vector<SmoothingPatch> build_smoothing_patches(std::span<const Point3> p_reference_vertices,
                                                                         const HalfEdgeMesh &p_topology, std::size_t p_fixed_count);
```

**功能**　建立重叠分片。每个共有三角面的体积额度按涉及的分片数分摊。

**所属类**　`cpgeo::detail::SurfaceReconstructor`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_reference_vertices` | 输入 | `std::span<const Point3>` | 按拓扑顶点索引排列的参考球种子坐标。 |
| `p_topology` | 输入 | `const HalfEdgeMesh &` | 按原顶点和面索引组织的有向半边拓扑。 |
| `p_fixed_count` | 输入 | `std::size_t` | 种子序列中需要保留参考坐标和索引的前缀长度。 |

**返回值**　`std::vector<SmoothingPatch>`。按调度顺序排列的分片，各片包含活动顶点、只读邻域和局部体积额度。

<a id="fn-cpgeo-detail-surfacereconstructor-run-patch-sweep"></a>

#### `run_patch_sweep`

```cpp
[[nodiscard]] std::vector<Point3> run_patch_sweep(const SurfaceState &p_source,
                                                  std::span<const SmoothingPatch> p_patches,
                                                  std::vector<Point3> p_reference_vertices,
                                                  std::span<const Index> p_fixed_control_indices) const;
```

**功能**　在翻边前执行一轮平滑。独立片共享线程预算，冲突片按序提交。以轮次入口的连接关系计量参考网格体积相对变化，整轮上限为 5%。

**所属类**　`cpgeo::detail::SurfaceReconstructor`。

**访问级别**　私有（`private`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceState &` | 提供本次操作所需几何和映射的原曲面。 |
| `p_patches` | 输入 | `std::span<const SmoothingPatch>` | 按提交顺序排列的平滑分片，包含读写邻域及体积额度。 |
| `p_reference_vertices` | 输入 | `std::vector<Point3>` | 轮次入口处按网格顶点索引排列的单位球坐标。 |
| `p_fixed_control_indices` | 输入 | `std::span<const Index>` | 重建时按固定种子顺序排列的源控制点索引，用于读取原始物理坐标。独立采样使用空视图。 |

**返回值**　`std::vector<Point3>`。按原网格顶点顺序排列的一轮更新结果。

<a id="fn-cpgeo-detail-surfacereconstructor-choose-patch-frame"></a>

#### `choose_patch_frame`

```cpp
[[nodiscard]] static SphereFrame choose_patch_frame(std::span<const Point3> p_movable_vertices);
```

**功能**　为分片选择局部球极投影标架。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_movable_vertices` | 输入 | `std::span<const Point3>` | 参与局部优化的参考球顶点。 |

**返回值**　`SphereFrame`。正交标架，极点选在远离活动顶点的位置。

#### `normalize_chart_axis`

```cpp
[[nodiscard]] static Point3 normalize_chart_axis(Point3 p_direction);
```

**功能**　采用三维欧氏范数归一化分片球极图坐标轴。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_direction` | 输入 | `Point3` | 按值传入的长度大于零的参考空间方向。 |

**返回值**　`Point3`，单位坐标轴。

<a id="fn-cpgeo-detail-surfacereconstructor-smooth-patch"></a>

#### `smooth_patch`

```cpp
[[nodiscard]] std::vector<Point3> smooth_patch(const SurfaceState &p_source, const SmoothingPatch &p_patch,
                                               std::vector<Point3> p_local_vertices,
                                               std::span<const Index> p_fixed_control_indices) const;
```

**功能**　在分片自身的投影图中，用带回溯的牛顿迭代优化活动顶点。

**所属类**　`cpgeo::detail::SurfaceReconstructor`。

**访问级别**　私有（`private`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceState &` | 提供本次操作所需几何和映射的原曲面。 |
| `p_patch` | 输入 | `const SmoothingPatch &` | 本片的活动种子、固定邻域、关联边与面以及体积额度。 |
| `p_local_vertices` | 输入 | `std::vector<Point3>` | 按分片局部顺序排列的单位球顶点，可移动顶点位于前缀。 |
| `p_fixed_control_indices` | 输入 | `std::span<const Index>` | 重建时按固定种子顺序排列的源控制点索引，用于读取原始物理坐标。独立采样使用空视图。 |

**返回值**　`std::vector<Point3>`。按局部顺序排列的可移动顶点坐标，供调度器提交。

### 控制网格重建

<a id="fn-cpgeo-detail-surfacereconstructor-fit-control-points"></a>

#### `fit_control_points`

```cpp
void fit_control_points(SurfaceState &p_candidate, std::span<const Point3> p_fixed_targets,
                        double p_matching_alpha) const;
```

**功能**　在候选基函数上进行正则化最小二乘拟合，并精确保持固定控制点位置。

**所属类**　`cpgeo::detail::SurfaceReconstructor`。

**访问级别**　私有（`private`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_candidate` | 输入/输出 | `SurfaceState &` | 提供基函数、控制点与轨道映射，接收本次拟合的控制点坐标。 |
| `p_fixed_targets` | 输入 | `std::span<const Point3>` | 普通曲面固定前缀在源曲面上的采样位置。对称曲面各查询行的目标取初始主控制点坐标。 |
| `p_matching_alpha` | 输入 | `double` | 正则化权重（取值 ≥ 0）。0 表示普通最小二乘。 |

**返回值**　`void`。拟合结果保存在候选状态的物理控制网格中。

### B 样条面片拟合

<a id="fn-cpgeo-detail-surfacereconstructor-partition-spline-tiles"></a>

#### `partition_spline_tiles`

```cpp
[[nodiscard]] std::vector<SplineTile> partition_spline_tiles(const SurfaceState &p_source,
                                                             const std::optional<AxialChart> &p_chart, const FitOptions &p_options) const;
```

**功能**　按每片目标控制节点数对参考域进行分片。

**所属类**　`cpgeo::detail::SurfaceReconstructor`。

**访问级别**　私有（`private`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceState &` | 提供本次操作所需几何和映射的原曲面。 |
| `p_chart` | 输入 | `const std::optional<AxialChart> &` | 轴向参数图，空值选择标准立方体球面参数图。 |
| `p_options` | 输入 | `const FitOptions &` | 位置公差、单轴分段上限与每片目标节点数。 |

**返回值**　`std::vector<SplineTile>`。分配了节点的参数子区，各子区记录根面和 UV 范围。

<a id="fn-cpgeo-detail-surfacereconstructor-fit-spline-tiles"></a>

#### `fit_spline_tiles`

```cpp
[[nodiscard]] SplineFit fit_spline_tiles(const SurfaceState &p_source, std::vector<SplineTile> p_tiles,
                                         const std::optional<AxialChart> &p_chart, const FitOptions &p_options) const;
```

**功能**　拟合带公共边界曲线的相邻面片，并在规定分段上限内细化。每轮按库级线程上限并行求解各片的样条控制点。公共边界控制点按分片顺序统一后，各片并行检查位置误差、记录接缝法向和待细化的节点区间。误差平方和先在片内累计，再按分片顺序汇总。位置误差达标后比较接缝法向并应用角度细化判据。

**所属类**　`cpgeo::detail::SurfaceReconstructor`。

**访问级别**　私有（`private`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceState &` | 提供本次操作所需几何和映射的原曲面。 |
| `p_tiles` | 输入 | `std::vector<SplineTile>` | 待拟合参数子区及各自的范围和参考节点。 |
| `p_chart` | 输入 | `const std::optional<AxialChart> &` | 轴向参数图，空值选择标准立方体球面参数图。 |
| `p_options` | 输入 | `const FitOptions &` | 位置公差、单轴分段上限与每片目标节点数。 |

**返回值**　`SplineFit`。双三次面片及独立验证采样点上的误差。

#### `share_spline_boundaries`

```cpp
static void share_spline_boundaries(std::span<const SplineTile> p_tiles, std::span<SplinePatch> p_patches);
```

**功能**　按分片顺序遍历公共边和角点，同一立方体参数位置采用首次出现的样条控制点坐标。

**访问级别**　私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_tiles` | 输入 | `std::span<const SplineTile>` | 本轮有序参数子区。 |
| `p_patches` | 输入输出 | `std::span<SplinePatch>` | 与子区一一对应的拟合面片，原地统一边界控制点。 |

**返回值**　`void`。

#### `check_spline_tile`

```cpp
[[nodiscard]] static SplineTileCheck check_spline_tile(const SurfaceState &p_state, const SplineTile &p_tile,
                                                       const SplinePatch &p_patch, const std::optional<AxialChart> &p_chart,
                                                       double p_tolerance);
```

**功能**　逐点检查单片规则网格和该片的原参考节点，按行、列复用规则网格上的基函数。接缝采样点同时计算单位法向。

**访问级别**　私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_state` | 输入 | `const SurfaceState &` | 原曲面的物理坐标映射。 |
| `p_tile` | 输入 | `const SplineTile &` | 子区边界及所属参考节点。 |
| `p_patch` | 输入 | `const SplinePatch &` | 已统一边界控制点的面片。 |
| `p_chart` | 输入 | `const std::optional<AxialChart> &` | 参考球参数图，空值选择标准立方体球面图。 |
| `p_tolerance` | 输入 | `double` | 模型单位下的采样位置误差上限。 |

**返回值**　`SplineTileCheck`。采样点数、误差平方和、最大位置误差、两个方向的待细化区间标记及按采样顺序排列的接缝法向。

#### `tile_cube_site`

```cpp
[[nodiscard]] static Point3 tile_cube_site(const SplineTile &p_tile, const Point2 &p_parameters);
```

**功能**　将子区局部 UV 坐标转换为公共边界匹配所用的立方体坐标。

**访问级别**　私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_tile` | 输入 | `const SplineTile &` | 子区所在根面及其参数范围。 |
| `p_parameters` | 输入 | `const Point2 &` | 单位正方形内的局部 UV 坐标。 |

**返回值**　`Point3`。立方体表面上的三维坐标。

### 样条参数域与配点辅助函数

#### `select_axial_chart`

```cpp
[[nodiscard]] static std::optional<AxialChart> select_axial_chart(const SurfaceSnapshot &p_geometry);
```

**功能**　根据参考节点二阶矩和两极支撑半径，选择适合节点分布的轴向参数图。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_geometry` | 输入 | `const SurfaceSnapshot &` | 参考节点及其支撑半径。 |

**返回值**　`std::optional<AxialChart>`，轴向参数图或标准立方体球面图标记。

#### `to_cube`

```cpp
[[nodiscard]] static Point3 to_cube(const Point3 &p_reference_point, const std::optional<AxialChart> &p_chart);
```

**功能**　将参考球方向转换为拟合所用的立方体表面坐标。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_reference_point` | 输入 | `const Point3 &` | 世界坐标系中的单位参考球方向。 |
| `p_chart` | 输入 | `const std::optional<AxialChart> &` | 轴向参数图。空值选择标准立方体球面参数图。 |

**返回值**　`Point3`，位于 `[-1,1]³` 边界上的坐标。

#### `from_cube`

```cpp
[[nodiscard]] static Point3 from_cube(const Point3 &p_cube, const std::optional<AxialChart> &p_chart);
```

**功能**　将立方体表面坐标转换为参考球方向。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_cube` | 输入 | `const Point3 &` | 位于 `[-1,1]³` 边界上的坐标。 |
| `p_chart` | 输入 | `const std::optional<AxialChart> &` | 轴向参数图。空值选择标准立方体球面参数图。 |

**返回值**　`Point3`，参考球上的单位向量。

#### `face_axes`

```cpp
[[nodiscard]] static std::array<int, 2> face_axes(Index p_face);
```

**功能**　确定根面的两个面内坐标轴及其正向顺序。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_face` | 输入 | `Index` | 按 +X、−X、+Y、−Y、+Z、−Z 排列的根面编号。 |

**返回值**　`std::array<int,2>`，递增 U、V 对应的坐标轴编号。

#### `cube_site`

```cpp
[[nodiscard]] static Point3 cube_site(Index p_face, double p_u_parameter, double p_v_parameter);
```

**功能**　将归一化根面参数嵌入立方体表面。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_face` | 输入 | `Index` | 根面编号。 |
| `p_u_parameter` | 输入 | `double` | 根面 U 参数，范围 `[0,1]`。 |
| `p_v_parameter` | 输入 | `double` | 根面 V 参数，范围 `[0,1]`。 |

**返回值**　`Point3`，立方体表面坐标。

#### `spline_sites`

```cpp
[[nodiscard]] static std::vector<double> spline_sites(std::span<const double> p_breaks);
```

**功能**　计算夹持三次 B 样条的 Greville 配点。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_breaks` | 输入 | `std::span<const double>` | 单参数轴的有序互异节点，包含区间首尾值。 |

**返回值**　`std::vector<double>`，每个控制点对应一个配点参数。

#### `evaluate_patch`

```cpp
[[nodiscard]] static PatchEvaluation evaluate_patch(const SplinePatch &p_patch, const CubicBasis &p_u_basis,
                                                    const CubicBasis &p_v_basis, bool p_tangents);
```

**功能**　使用预先计算的单轴基函数求面片位置，并按需计算接缝切向量。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_patch` | 输入 | `const SplinePatch &` | 拟合面片及其两轴节点。 |
| `p_u_basis` | 输入 | `const CubicBasis &` | U 方向活跃基函数的起始索引、基值和一阶导数。 |
| `p_v_basis` | 输入 | `const CubicBasis &` | V 方向活跃基函数的起始索引、基值和一阶导数。 |
| `p_tangents` | 输入 | `bool` | 接缝采样取 `true`，同时计算 U、V 切向量。 |

**返回值**　`PatchEvaluation`，位置及请求的切向量。

#### `spline_dot_product`

```cpp
[[nodiscard]] static double spline_dot_product(const Point3 &p_first_vector,
                                                const Point3 &p_second_vector);
```

**功能**　按坐标轴顺序计算轴向参数图使用的向量内积。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_first_vector` | 输入 | `const Point3 &` | 第一个参考空间向量。 |
| `p_second_vector` | 输入 | `const Point3 &` | 第二个参考空间向量。 |

**返回值**　`double`，逐坐标乘积之和。

#### `normalize_spline_direction`

```cpp
[[nodiscard]] static Point3 normalize_spline_direction(Point3 p_direction);
```

**功能**　按轴向样条参数图的范数计算顺序归一化方向。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_direction` | 输入 | `Point3` | 按值传入的长度大于零的参考空间方向。 |

**返回值**　`Point3`，归一化方向。

#### `spline_knot`

```cpp
[[nodiscard]] static double spline_knot(std::span<const double> p_breaks, int p_knot_index);
```

**功能**　从互异节点读取含重复端点的完整夹持三次节点向量。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_breaks` | 输入 | `std::span<const double>` | 单参数轴的有序互异节点，包含区间首尾值。 |
| `p_knot_index` | 输入 | `int` | 完整节点向量中的节点编号。 |

**返回值**　`double`，对应节点值。

#### `evaluate_cubic_basis`

```cpp
[[nodiscard]] static CubicBasis evaluate_cubic_basis(std::span<const double> p_breaks,
                                                     double p_parameter);
```

**功能**　通过 Cox–de Boor 递推计算四个活动三次基函数及其一阶导数。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_breaks` | 输入 | `std::span<const double>` | 单参数轴的有序互异节点，包含区间首尾值。 |
| `p_parameter` | 输入 | `double` | 该参数轴上的归一化查询坐标。 |

**返回值**　`CubicBasis`，首个活动基函数编号、四个基函数值及一阶导数。

#### `solve_spline_axis`

```cpp
[[nodiscard]] static std::vector<Point3> solve_spline_axis(std::span<const double> p_breaks,
                                                           std::vector<Point3> p_values,
                                                           int p_stride, int p_lines);
```

**功能**　对一个参数轴分解带状配点矩阵，依次求解各条坐标线。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_breaks` | 输入 | `std::span<const double>` | 单参数轴的有序互异节点，包含区间首尾值。 |
| `p_values` | 输入 | `std::vector<Point3>` | 按值转移的物理采样点阵。 |
| `p_stride` | 输入 | `int` | 同一条线相邻采样点的存储间隔。 |
| `p_lines` | 输入 | `int` | 共享配点矩阵的采样线数量。 |

**返回值**　`std::vector<Point3>`，完成该轴求解的点阵。

#### `split_strip`

```cpp
[[nodiscard]] static std::vector<SplineTile> split_strip(std::vector<SplineTile> p_tiles,
                                                         int p_axis, double p_split_coordinate);
```

**功能**　沿公共立方体坐标切分经过该坐标的参数子区，维持相邻分片的共形分区。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_tiles` | 输入 | `std::vector<SplineTile>` | 按值转移的当前参数子区。 |
| `p_axis` | 输入 | `int` | 立方体坐标轴编号。 |
| `p_split_coordinate` | 输入 | `double` | 范围 `[0,1]` 内的根面切分位置。 |

**返回值**　`std::vector<SplineTile>`，各参考节点归属唯一子片的更新分区。

<a id="type-detail-surfacereconstructor-smoothingpatch"></a>

## 私有类型

### `SurfaceReconstructor::SmoothingPatch`

[头文件](../../src/include/detail/surface_reconstructor.h)

```cpp
struct SmoothingPatch
{
    std::vector<Index> m_vertex_indices;
    std::size_t m_active_count{};
    std::vector<std::array<Index, 2>> m_edges;
    std::vector<Triangle> m_faces;
    std::vector<Index> m_source_faces;
    double m_volume_budget6{};
};
```

**访问级别**　`SurfaceReconstructor` 的私有（`private`）嵌套结构体。

**功能**　记录分片的可移动种子、只读邻点、边、关联三角面和体积额度。

<a id="type-detail-surfacereconstructor-splinetile"></a>

### `SurfaceReconstructor::SplineTile`

[头文件](../../src/include/detail/surface_reconstructor.h)

```cpp
struct SplineTile
{
    Index m_face{};
    std::array<double, 4> m_bounds{};
    std::vector<Point2> m_nodes;
};
```

**访问级别**　`SurfaceReconstructor` 的私有（`private`）嵌套结构体。

**功能**　记录根面上的 UV 子区及分配给它的参考球节点。

### `SurfaceReconstructor::CubicBasis`

```cpp
struct CubicBasis
{
    Index m_first;
    std::array<double, 4> m_value;
    std::array<double, 4> m_derivative;
};
```

**访问级别**　`SurfaceReconstructor` 的私有（`private`）嵌套结构体。

**功能**　记录查询参数所在区间的首个活动基函数索引及四个三次基函数的值和一阶导数。

### `SurfaceReconstructor::PatchEvaluation`

```cpp
struct PatchEvaluation
{
    Point3 m_position;
    Point3 m_tangent_u;
    Point3 m_tangent_v;
};
```

**访问级别**　`SurfaceReconstructor` 的私有（`private`）嵌套结构体。

**功能**　记录单个面片参数点的位置与沿 U、V 方向的切向量。
