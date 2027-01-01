<a id="types"></a>

# 共享数据类型

[内核目录](../cpp_kernel.md) · [类型声明](../../src/include/types/)

结构体与枚举规定物理网格、参考域、稀疏权重、群作用与求解器之间的数据交换格式。

| 类别 | 类型 |
| --- | --- |
| 坐标与网格 | [坐标、索引与导数别名](#ref-types-coordinates)、[`TriangleMesh`](#type-trianglemesh)、[`MeshView`](#type-meshview)、[`SphereFrame`](#type-utils-sphereframe) |
| 曲面构建与求值 | [`SurfaceState`](#type-detail-surfacestate)、[`SurfaceOptions`](#type-surfaceoptions)、[`SurfaceSnapshot`](#type-surfacesnapshot)、[`EvaluationOrder`](#type-evaluationorder)、[`EvaluationResult`](#type-evaluationresult)、[`BasisValue`](#type-basisvalue) |
| 采样与重建 | [`SamplingOptions`](#type-samplingoptions)、[`ReconstructionOptions`](#type-reconstructionoptions) |
| 网格质量 | [`EdgeFlipCandidate`](#type-edgeflipcandidate)、[`MeshQualityOptions`](#type-meshqualityoptions) |
| 镜面与旋转对称 | [`SymmetryMap`](#type-symmetrymap)、[`SymmetricMesh`](#type-symmetricmesh)、[`SymmetryGroup`](#type-symmetrygroup) |
| B 样条拟合 | [`FitOptions`](#type-fitoptions)、[`SplinePatch`](#type-splinepatch)、[`AxialChart`](#type-axialchart)、[`SplineFit`](#type-splinefit) |
| 共轭梯度求解 | [`CsrMatrixView`](#type-utils-csrmatrixview)、[`CgOptions`](#type-utils-cgoptions)、[`CgStop`](#type-utils-cgstop)、[`CgResult`](#type-utils-cgresult) |
| 内核异常 | [`NumericalError`](#type-numericalerror) |

<a id="ref-types-coordinates"></a>

## 坐标、索引与导数类型别名

[头文件](../../src/include/types/coordinates.h)

<a id="type-index"></a>

### `Index`

```cpp
using Index = std::int32_t;
```

**功能**　从零开始的顶点或控制点索引。

<a id="type-point2"></a>

### `Point2`

```cpp
using Point2 = std::array<double, 2>;
```

**功能**　参数图坐标，两个分量依次为 u、v。

<a id="type-point3"></a>

### `Point3`

```cpp
using Point3 = std::array<double, 3>;
```

**功能**　三维坐标或方向，分量依次为 x、y、z。坐标空间由调用接口指定。

<a id="type-triangle"></a>

### `Triangle`

```cpp
using Triangle = std::array<Index, 3>;
```

**功能**　同一网格中三个顶点的索引，排列顺序决定面绕序。

### `AffineTransform`

```cpp
using AffineTransform = std::array<double, 12>;
```

**功能**　按行存储物理空间的 3 × 4 仿射矩阵。前三列为线性部分，第四列为平移。

<a id="type-firstderivative"></a>

### `FirstDerivative`

```cpp
using FirstDerivative = std::array<std::array<double, 2>, 3>;
```

**功能**　单个查询点的一阶 UV 导数，形状 [3,2]。第一维为三维坐标分量，第二维依次为 u、v。

<a id="type-secondderivative"></a>

### `SecondDerivative`

```cpp
using SecondDerivative = std::array<std::array<std::array<double, 2>, 2>, 3>;
```

**功能**　单个查询点的二阶 UV 导数，形状 [3,2,2]。每个坐标分量下按 `uu`、`uv`、`vu`、`vv` 排列。

<a id="type-trianglemesh"></a>

## `TriangleMesh`

[头文件](../../src/include/types/triangle_mesh.h)

```cpp
struct TriangleMesh
{
    std::vector<Point3> m_vertices;
    HalfEdgeMesh m_topology;
    TriangleMesh() = default;
    TriangleMesh(std::vector<Point3> p_vertices, std::vector<Triangle> p_triangles)
        : m_vertices(std::move(p_vertices)), m_topology(m_vertices.size(), std::move(p_triangles)) {}
    TriangleMesh(std::vector<Point3> p_vertices, HalfEdgeMesh p_topology)
        : m_vertices(std::move(p_vertices)), m_topology(std::move(p_topology)) {}
};
```

**功能**　拥有顶点坐标和半边拓扑的三角网格，可表示物理网格或参考球网格。索引三角面构造函数用于输入边界。半边构造函数转移已有拓扑。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_vertices` | `std::vector<Point3>` | 顶点坐标 `[V,3]`。 |
| `m_topology` | `HalfEdgeMesh` | 持有有向半边连接，顶点编号与 `m_vertices` 一致。 |

<a id="type-meshview"></a>

## `MeshView`

[头文件](../../src/include/types/mesh_view.h)

```cpp
struct MeshView
{
    std::span<const Point3> m_vertices;
    const HalfEdgeMesh &m_topology;
};
```

**功能**　借用坐标和半边拓扑的只读视图，有效期由原网格决定。函数调用期间原网格保持有效及稳定。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_vertices` | `std::span<const Point3>` | 顶点坐标 `[V,3]`。 |
| `m_topology` | `const HalfEdgeMesh &` | 只读借用原半边对象及其连接缓存。 |

<a id="type-utils-sphereframe"></a>

## `SphereFrame`

[头文件](../../src/include/types/sphere_frame.h)

```cpp
struct SphereFrame
{
    Point3 m_tangent{1, 0, 0};
    Point3 m_bitangent{0, 1, 0};
    Point3 m_pole{0, 0, 1};
};
```

**功能**　参考球坐标系中的正交标架，定义局部球极投影的切向基和极点。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_tangent` | `Point3` | 第一切向单位基。 |
| `m_bitangent` | `Point3` | 第二切向单位基。 |
| `m_pole` | `Point3` | 球极投影的极点方向。 |

<a id="type-surfaceoptions"></a>

## `SurfaceOptions`

[头文件](../../src/include/types/surface_options.h)

```cpp
struct SurfaceOptions
{
    std::size_t m_influence_count = 20;
    SymmetryGroup m_constraints{};
};
```

**功能**　规定参考球节点的影响邻域。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_influence_count` | `std::size_t` | 确定支撑半径的邻居序号，范围为 1 至 V−1。 |
| `m_constraints` | `SymmetryGroup` | 生成元、主区方向、切缝参数和本版网格的固定索引。 |

<a id="type-surfacesnapshot"></a>

## `SurfaceSnapshot`

[头文件](../../src/include/types/surface_snapshot.h)

```cpp
struct SurfaceSnapshot
{
    TriangleMesh m_control_mesh;
    std::vector<Point3> m_reference_nodes;
    std::vector<double> m_thresholds;
    SymmetryMap m_symmetry;
    SurfaceOptions m_options;
};
```

**功能**　保存同一版曲面的物理控制网格、参考域和构建选项。原曲面更新或析构后，快照仍可读取。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_control_mesh` | `TriangleMesh` | 物理控制网格。 |
| `m_reference_nodes` | `std::vector<Point3>` | 参考球节点 `[V,3]`，与物理控制点逐一对应。 |
| `m_thresholds` | `std::vector<double>` | 各节点的支撑半径 `[V]`，采用单位球上的弦长。 |
| `m_symmetry` | `SymmetryMap` | 当前控制网格的对称分组。 |
| `m_options` | `SurfaceOptions` | 曲面的当前构建选项。 |

<a id="type-evaluationorder"></a>

## `EvaluationOrder`

[头文件](../../src/include/types/evaluation_order.h)

```cpp
enum class EvaluationOrder
{
    position = 0,
    first = 1,
    second = 2
};
```

曲面求值的零阶字段为 `positions`，权重查询的零阶字段为 `value`。两类查询均按下表填充。

| 最高阶数 | 计算并返回的字段 | 空字段 |
| --- | --- | --- |
| `position`（默认） | 零阶字段 | `first`、`second` |
| `first` | 零阶字段、`first` | `second` |
| `second` | 零阶字段、`first`、`second` | — |

<a id="type-evaluationresult"></a>

## `EvaluationResult`

[头文件](../../src/include/types/evaluation_result.h)

```cpp
struct EvaluationResult
{
    std::vector<Point3> m_positions;
    std::vector<FirstDerivative> m_first;
    std::vector<SecondDerivative> m_second;
};
```

**功能**　按查询点顺序持有零阶至指定最高阶的结果。高于该阶的数组为空，空批次的三个数组均为空。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_positions` | `std::vector<Point3>` | 查询点对应的三维坐标 `[N,3]`。 |
| `m_first` | `std::vector<FirstDerivative>` | 一阶导数 `[N,3,2]`，省略该阶时为空数组。 |
| `m_second` | `std::vector<SecondDerivative>` | 二阶导数 `[N,3,2,2]`，省略该阶时为空数组。 |

<a id="type-basisvalue"></a>

## `BasisValue`

[头文件](../../src/include/types/basis_value.h) · [实现](../../src/kernel/types/basis_value.cpp)

```cpp
struct BasisValue
{
    std::vector<std::size_t> m_query_point_offsets{0};
    std::vector<Index> m_control_indices;
    std::vector<double> m_value;
    std::vector<double> m_first;
    std::vector<double> m_second;
    [[nodiscard]] std::size_t query_count() const noexcept;
    [[nodiscard]] std::size_t nonzero_count() const noexcept;
};
```

**功能**　以 CSR 格式持有查询点的活跃控制点索引及权重与截至指定阶数的 UV 导数。三个数组共用查询行偏移和控制点索引。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_query_point_offsets` | `std::vector<std::size_t>` | 长度 N+1，第 i 行的起止偏移分别为第 i 项与第 i+1 项，首值为 0，末值为 K。 |
| `m_control_indices` | `std::vector<Index>` | K 个活跃条目的控制点索引。 |
| `m_value` | `std::vector<double>` | `[K]`。每个活跃条目对应一个归一化权重。 |
| `m_first` | `std::vector<double>` | 一阶及以上填充 `[K,2]`，分量为 u、v，其余阶次为空。 |
| `m_second` | `std::vector<double>` | 二阶填充 `[K,2,2]`，分量为 uu、uv、vu、vv，其余阶次为空。 |

<a id="basis-value-public"></a>

### 公有接口

<a id="fn-cpgeo-basisvalue-query-count"></a>

#### `query_count`

```cpp
[[nodiscard]] std::size_t query_count() const noexcept;
```

**功能**　从 CSR 行偏移计算查询数。

**所属类**　`cpgeo::BasisValue`。

**访问级别**　公有（`public`）。

**参数**　空参数列表。

**返回值**　`std::size_t`。查询点数，包含活跃条目数为零的行。

<a id="fn-cpgeo-basisvalue-nonzero-count"></a>

#### `nonzero_count`

```cpp
[[nodiscard]] std::size_t nonzero_count() const noexcept;
```

**功能**　统计所有查询行存储的控制点条目。

**所属类**　`cpgeo::BasisValue`。

**访问级别**　公有（`public`）。

**参数**　空参数列表。

**返回值**　`std::size_t`。活跃控制点索引总数 K。

<a id="type-samplingoptions"></a>

## `SamplingOptions`

[头文件](../../src/include/types/sampling_options.h)

```cpp
struct SamplingOptions
{
    double m_seed_size = 1.0;
    std::size_t m_smoothing_sweeps = 10;
};
```

**功能**　规定物理目标边长与分片平滑轮数。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_seed_size` | `double` | 物理采样网格的目标边长。 |
| `m_smoothing_sweeps` | `std::size_t` | 分片平滑轮数。取 0 仅调整种子密度。 |

<a id="type-reconstructionoptions"></a>

## `ReconstructionOptions`

[头文件](../../src/include/types/reconstruction_options.h)

```cpp
struct ReconstructionOptions
{
    SamplingOptions m_sampling;
    bool m_fit_controls = true;
    double m_matching_alpha = 0.1;
};
```

**功能**　规定参考球采样及物理控制点拟合选项。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_sampling` | `SamplingOptions` | 重建所用的采样选项。 |
| `m_fit_controls` | `bool` | `true` 启用控制点匹配拟合。 |
| `m_matching_alpha` | `double` | 控制点匹配的正则化权重（取值 ≥ 0）。取 0 表示普通最小二乘。 |

<a id="type-edgeflipcandidate"></a>

### `EdgeFlipCandidate`

```cpp
struct EdgeFlipCandidate
{
    Index m_half_edge, m_twin;
    std::array<Triangle, 2> m_original_faces, m_replacement_faces;
};
```

**功能**　保存一条内部边的翻边候选，供质量评分、对称检查与拓扑提交共享。设当前边为 `a→b`，两侧对顶点依次为 `c` 和 `d`。

| 成员 | C++ 类型 | 作用 |
| --- | --- | --- |
| `m_half_edge`、`m_twin` | `Index` | 当前边的两条有向半边编号。 |
| `m_original_faces` | `std::array<Triangle, 2>` | 原面依次为 `(a,b,c)` 和 `(b,a,d)`。 |
| `m_replacement_faces` | `std::array<Triangle, 2>` | 对应面槽的替换面依次为 `(c,d,b)` 和 `(d,c,a)`。 |

<a id="type-meshqualityoptions"></a>

## `MeshQualityOptions`

[头文件](../../src/include/types/mesh_quality_options.h)

```cpp
struct MeshQualityOptions
{
    double m_minimum_angle = 0.;
    double m_normal_cosine = -1.;
    double m_target_edge_length = 0.;
};
```

**功能**　集中保存分边、缩边、翻边、补缝和接缝网络优化共同使用的软质量目标。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_minimum_angle` | `double` | 最小内角软目标，单位为弧度，默认 0°，取值范围 `[0, π/3)`。 |
| `m_normal_cosine` | `double` | 最大相邻法向夹角软目标的余弦，默认对应 180°，取值范围 `[-1,1]`。 |
| `m_target_edge_length` | `double` | 物理目标间距 h，采用模型单位。正值启用双向边长项，0 使用形状、法向及可选角度项。 |

对称操作从调用选项传入角度目标，以 `m_spacing` 作为 h。采样和重建中的翻边以 `m_seed_size` 作为 h。共享公式见[统一网格质量标准](mesh_quality.md#mesh-quality-standard)。

<a id="type-symmetrygroup"></a>

## `SymmetryGroup`

[头文件](../../src/include/types/symmetry_group.h)

```cpp
struct SymmetryGroup
{
    std::vector<AffineTransform> m_generators;
    double m_spacing = 1.;
    std::vector<Index> m_fixed_control_indices;
    Point3 m_primary_direction{1., .3535533905932738, .24743582965269675};
    double m_min_triangle_angle_degrees = 0.;
    double m_max_normal_angle_degrees = 180.;
};
```

**功能**　记录有限群生成元、切缝的标称控制点间距、输入固定点序列、主区域内部方向以及新增接缝的质量目标。`m_min_triangle_angle_degrees` 为最小内角目标，默认 0°。`m_max_normal_angle_degrees` 为相邻法向夹角目标上限，默认 180°。角度目标参与缝合代价计算。每个生成元使用 `AffineTransform`，按行存储 3 × 4 仿射矩阵。

<a id="type-symmetrymap"></a>

## `SymmetryMap`

[头文件](../../src/include/types/symmetry_map.h)

```cpp
struct SymmetryMap
{
    std::vector<std::array<Index, 3>> m_relations; ///< Primary, image, transform index.
    std::vector<AffineTransform> m_transforms; ///< Shared row-major affine isometries.
    std::size_t m_fixed_count = 0; ///< Fixed controls occupy [0, m_fixed_count).
    void copy_images(std::vector<Point3> &p_vertices, bool p_include_fixed) const;
};
```

**功能**　每个主点按矩阵编号依次记录 `{主点, 目标点, 变换编号}`。每个轨道拥有与群阶相等的独立顶点，各目标编号恰好出现一次。切缝与旋转轴上的输入控制点及固定标记一起移除。共享矩阵表由 3 × 4 仿射矩阵组成，第一项为恒等变换。`m_fixed_count` 给出结果网格的固定前缀长度。`copy_images` 按主点坐标更新 `p_vertices` 中的副本。常规更新与重建拟合保留固定前缀，强制更新传入 `p_include_fixed = true`，同步更新固定轨道。

<a id="type-symmetricmesh"></a>

## `SymmetricMesh`

[头文件](../../src/include/types/symmetric_mesh.h)

```cpp
struct SymmetricMesh
{
    TriangleMesh m_mesh;
    SymmetryMap m_correspondence;
};
```

**功能**　同时持有物理网格和引用该网格的控制点对应表。固定控制点、自由控制点的编号均对应最终网格。

<a id="type-fitoptions"></a>

## `FitOptions`

[头文件](../../src/include/types/fit_options.h)

```cpp
struct FitOptions
{
    double m_tolerance = 0.01;
    std::size_t m_max_spans = 64;
    std::size_t m_target_nodes = 64;
};
```

**功能**　规定拟合位置公差、分段上限和初始面片密度。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_tolerance` | `double` | 验证采样点最大位置误差的公差，采用模型单位。 |
| `m_max_spans` | `std::size_t` | 每张面片的单轴分段上限，取值 1 至 128。 |
| `m_target_nodes` | `std::size_t` | 每张初始面片期望分配的参考球节点数。 |

<a id="type-splinepatch"></a>

## `SplinePatch`

[头文件](../../src/include/types/spline_patch.h)

```cpp
struct SplinePatch
{
    std::vector<double> m_u_breaks;
    std::vector<double> m_v_breaks;
    std::vector<Point3> m_poles;
    Index m_root_face = 0;
    std::array<double, 4> m_bounds{0, 1, 0, 1};
    std::size_t m_source_node_count = 0;
};
```

**功能**　单张夹持双三次 B 样条面片。两轴分段值均严格递增，含 0 和 1。端点重数为 4，内部节点重数为 1。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_u_breaks` | `std::vector<double>` | u 轴分段值。 |
| `m_v_breaks` | `std::vector<double>` | v 轴分段值。 |
| `m_poles` | `std::vector<Point3>` | 面片控制点的物理坐标。按 u、v 排列，v 变化最快，每轴控制点数等于该轴分段值个数加 2。 |
| `m_root_face` | `Index` | 根面编号 0 至 5，依次对应 +X、−X、+Y、−Y、+Z、−Z 面。 |
| `m_bounds` | `std::array<double, 4>` | 面片在根面上的参数范围 `[u_min,u_max,v_min,v_max]`。 |
| `m_source_node_count` | `std::size_t` | 分配到本面片的参考球节点数。 |

<a id="type-axialchart"></a>

## `AxialChart`

[头文件](../../src/include/types/axial_chart.h)

```cpp
struct AxialChart
{
    Point3 m_north;
    Point3 m_tangent;
    Point3 m_bitangent;
    double m_inverse_pole;
    double m_north_radius;
    double m_south_radius;
};
```

**功能**　描述参考球上轴向参数图的坐标架及两极映射参数。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_north` | `Point3` | 参考球上的局部北极单位方向。 |
| `m_tangent` | `Point3` | 第一切向单位基。 |
| `m_bitangent` | `Point3` | 第二切向单位基。 |
| `m_inverse_pole` | `double` | 定位另一极的轴向映射系数。 |
| `m_north_radius` | `double` | 北端参数区的投影半径参数。 |
| `m_south_radius` | `double` | 南端参数区的投影半径参数。 |

<a id="type-splinefit"></a>

## `SplineFit`

[头文件](../../src/include/types/spline_fit.h)

```cpp
struct SplineFit
{
    std::vector<SplinePatch> m_patches;
    std::optional<AxialChart> m_chart;
    double m_max_error = 0.0;
    double m_rms_error = 0.0;
    double m_max_seam_angle_deg = 0.0;
};
```

**功能**　拥有面片序列、可选的轴向参数图以及验证采样的误差统计。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_patches` | `std::vector<SplinePatch>` | 拟合所得的面片序列。 |
| `m_chart` | `std::optional<AxialChart>` | 轴向参数图。空值表示标准立方体球面参数图。 |
| `m_max_error` | `double` | 验证点上的最大位置误差，采用模型单位。 |
| `m_rms_error` | `double` | 验证点上的均方根位置误差，采用模型单位。 |
| `m_max_seam_angle_deg` | `double` | 接缝两侧法向的最大夹角，单位为度。 |

<a id="type-utils-csrmatrixview"></a>

## `CsrMatrixView`

[头文件](../../src/include/types/csr_matrix_view.h)

```cpp
struct CsrMatrixView
{
    std::span<const std::size_t> m_row_offsets;
    std::span<const Index> m_column_indices;
    std::span<const double> m_values;
};
```

**功能**　方阵的 CSR 只读视图。行、列索引从零开始。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_row_offsets` | `std::span<const std::size_t>` | 行的起止偏移，n 行方阵对应 n+1 个偏移量。 |
| `m_column_indices` | `std::span<const Index>` | 与矩阵系数逐项对应的列索引。 |
| `m_values` | `std::span<const double>` | 按 CSR 行顺序存储的矩阵系数。 |

<a id="type-utils-cgoptions"></a>

## `CgOptions`

[头文件](../../src/include/types/cg_options.h)

```cpp
struct CgOptions
{
    std::size_t m_max_iterations = 1000;
    double m_residual_tolerance = 1e-6;
    double m_curvature_floor = 1e-20;
};
```

**功能**　规定共轭梯度迭代的残差判据、曲率阈值和迭代上限。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_max_iterations` | `std::size_t` | 迭代次数上限。 |
| `m_residual_tolerance` | `double` | 绝对残差二范数 ‖b−Ax‖₂ 的收敛阈值。 |
| `m_curvature_floor` | `double` | 搜索方向曲率绝对值的数值中断阈值。 |

<a id="type-utils-cgstop"></a>

## `CgStop`

[头文件](../../src/include/types/cg_stop.h)

```cpp
enum class CgStop
{
    converged,
    iteration_limit,
    breakdown
};
```

**功能**　`converged` 表示满足残差判据，`iteration_limit` 表示达到迭代上限，`breakdown` 表示发生数值中断。

<a id="type-utils-cgresult"></a>

## `CgResult`

[头文件](../../src/include/types/cg_result.h)

```cpp
struct CgResult
{
    CgStop m_stop;
    std::vector<double> m_solution;
};
```

**功能**　同时返回停止原因和最后一个有限迭代解。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_stop` | `CgStop` | 共轭梯度停止原因。 |
| `m_solution` | `std::vector<double>` | 最后一个有限迭代解，顺序与右端项一致。 |

<a id="type-numericalerror"></a>

## `NumericalError`

[头文件](../../src/include/types/numerical_error.h)

```cpp
class NumericalError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};
```

**功能**　表示几何或数值算法失败，通过 `using` 继承 `std::runtime_error` 的构造函数。C 边界将其转换为 `CPGEO_NUMERICAL_FAILURE`。

<a id="numericalerror-public"></a>

### 公有接口

**构造函数访问级别**　公有（`public`）。

<a id="type-detail-surfacestate"></a>

## `detail::SurfaceState`

[头文件](../../src/include/types/surface_state.h)

```cpp
struct SurfaceState
{
    SurfaceSnapshot m_geometry;
    SupportIndex m_support_index;
};
```

**功能**　将几何快照与同一参考域的搜索索引作为一个状态提交。仅移动物理控制点时复用索引。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_geometry` | `SurfaceSnapshot` | 一版曲面的几何快照。 |
| `m_support_index` | `SupportIndex` | 与当前参考节点及支撑半径配套的搜索索引。 |
