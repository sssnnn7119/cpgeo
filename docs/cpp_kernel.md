# CPGEO C++ 内核参考

本手册按类型列出 C++ 内核的声明、成员和参数约定。模块间共享的数据类型位于 `src/cpp/include/types/`；单类内部的中间数据和存储结构作为该类的私有嵌套类型。结构体承载数据及简单查询。构建、映射、重建及对称操作由类负责。各内核头文件在 `src/cpp/src/` 下都有相同相对路径和基本文件名的翻译单元。公开 C 接口见 [C API 参考](api.md)。

<a id="section-overview"></a>

## 内核概览

`Surface` 是曲面的操作入口。它通过私有实现拥有当前几何、读写锁及四个组件。构建器生成配套的几何状态和搜索索引，映射器读取这份状态，重建器借用二者完成采样与重建。对称组件由物理控制网格生成候选网格和对应表。

```mermaid
classDiagram
    Surface *-- SurfaceImpl : m_impl
    SurfaceImpl *-- SurfaceState : m_state
    SurfaceState *-- SupportIndex : m_support_index
    SurfaceImpl *-- SurfaceBuilder : m_builder
    SurfaceImpl *-- SurfaceMapper : m_mapper
    SurfaceImpl *-- SurfaceReconstructor : m_reconstructor
    SurfaceImpl *-- SurfaceSymmetry : m_symmetry
    SurfaceReconstructor --> SurfaceBuilder : 借用
    SurfaceReconstructor --> SurfaceMapper : 借用
```

图中的 `SurfaceImpl` 表示 `Surface::Impl`。

### 术语、索引与生命周期

| 术语 | 约定 |
| --- | --- |
| 命名空间 | 曲面及共享类型位于 `cpgeo`，内部组件位于 `cpgeo::detail`，通用算法位于 `cpgeo::utils`。代码块保留各声明所在作用域中的名字。 |
| 计数与坐标 | V、F、N、K 分别表示顶点数、三角面数、查询点数、所有查询行的活跃控制点条目总数。物理坐标采用模型单位，参考球点为单位向量。 |
| 参考球与 UV | 固定球极投影为 (u,v)=(2x,2y)/(1−z)。参考球位置与基函数值查询接受北极 (0,0,1)。固定 UV 图的投影及其导数定义域为北极以外的参考球。分片局部求值的导数以传入的标架为准。 |
| 借用与所有权 | `std::span<const T>` 和只读引用借用输入存储。按值返回的网格、快照和数组拥有结果。重建器在自身生命周期内借用构建器与映射器。移动索引转移其内部存储。 |
| 并发与提交 | 同一曲面允许并发读取，修改时独占。一个操作观察同一版状态。拓扑更新先构建候选状态，成功后连同搜索索引一并提交。失败时保留入口状态。 |
| 接口层级 | 类章节先按公有接口和私有函数分组，组内按功能组织成员条目。`detail` 和 `utils` 中的公开成员供内核组件调用。私有嵌套类型的成员仍受外层类型可见范围约束。 |

### 章节目录

- [公共数据类型](#types)
  - [BasisValue](#type-basisvalue)
    - [公有接口](#basis-value-public)
  - [SymmetryMap](#type-symmetrymap)
  - [NumericalError](#type-numericalerror)
    - [公有接口](#numericalerror-public)
- [HalfEdgeMesh · 半边网格](#ref-half-edge-mesh)
  - [公有接口](#half-edge-mesh-public)
- [Surface · 曲面入口](#section-surface)
  - [公有接口](#surface-public)
  - [Surface::Impl](#section-impl)
    - [公有接口](#surface-impl-public)
- [SurfaceBuilder · 曲面构建](#section-builder)
  - [公有接口](#builder-public)
  - [私有函数](#builder-private)
- [SurfaceMapper · 映射与基函数](#section-mapper)
  - [公有接口](#mapper-public)
  - [私有函数](#mapper-private)
- [SurfaceReconstructor · 采样与重建](#section-reconstructor)
  - [公有接口](#reconstructor-public)
  - [私有函数](#reconstructor-private)
- [SurfaceSymmetry · 对称处理](#section-symmetry)
  - [公有接口](#symmetry-public)
  - [私有函数](#symmetry-private)
- [曲面状态与支撑域索引](#section-search)
  - [SupportIndex](#type-detail-supportindex)
    - [公有接口](#support-index-public)
- [公共函数](#section-utils)

| 类或组件 | 相关类型 |
| --- | --- |
| [`Surface`](#section-surface) | [`Surface::Impl`](#section-impl)、[`SurfaceState`](#type-detail-surfacestate) |
| [`SurfaceBuilder`](#section-builder) | [`SurfaceBuilder::DiskCut`](#type-detail-surfacebuilder-diskcut) |
| [`SurfaceMapper`](#section-mapper) | [`EvaluationOrder`](#type-evaluationorder) |
| [`SurfaceReconstructor`](#section-reconstructor) | [`Reconstruction`](#type-detail-reconstruction)、[`SurfaceReconstructor::SmoothingPatch`](#type-detail-surfacereconstructor-smoothingpatch)、[`SurfaceReconstructor::SplineTile`](#type-detail-surfacereconstructor-splinetile) |
| [`SurfaceSymmetry`](#section-symmetry) | [`SurfaceSymmetry::SymmetryPatch`](#type-symmetrypatch)、[`SurfaceSymmetry::CutRegion`](#type-cutregion)、[`SurfaceSymmetry::SeamInterface`](#type-seaminterface)、[`SurfaceSymmetry::SeamConflict`](#type-seamconflict) |
| [`SupportIndex`](#type-detail-supportindex) | [`SupportIndex::SupportIndexImpl`](#ref-detail-support-index-impl)、[`SupportIndex::SupportCell`](#type-detail-supportcell)、[`SurfaceState`](#type-detail-surfacestate) |

<a id="types"></a>

## 公共数据类型

| 类别 | 类型 |
| --- | --- |
| 坐标与网格 | [坐标、索引与导数别名](#ref-types-coordinates)、[`TriangleMesh`](#type-trianglemesh)、[`MeshView`](#type-meshview)、[`SphereFrame`](#type-utils-sphereframe) |
| 曲面构建与求值 | [`SurfaceOptions`](#type-surfaceoptions)、[`SurfaceSnapshot`](#type-surfacesnapshot)、[`EvaluationOrder`](#type-evaluationorder)、[`EvaluationResult`](#type-evaluationresult)、[`BasisValue`](#type-basisvalue) |
| 采样与重建 | [`SamplingOptions`](#type-samplingoptions)、[`ReconstructionOptions`](#type-reconstructionoptions) |
| 网格质量 | [`MeshQualityOptions`](#type-meshqualityoptions) |
| 镜面与旋转对称 | [`SymmetryMap`](#type-symmetrymap)、[`SymmetricMesh`](#type-symmetricmesh)、[`SymmetryGroup`](#type-symmetrygroup) |
| B 样条拟合 | [`FitOptions`](#type-fitoptions)、[`SplinePatch`](#type-splinepatch)、[`AxialChart`](#type-axialchart)、[`SplineFit`](#type-splinefit) |
| 共轭梯度求解 | [`CsrMatrixView`](#type-utils-csrmatrixview)、[`CgOptions`](#type-utils-cgoptions)、[`CgStop`](#type-utils-cgstop)、[`CgResult`](#type-utils-cgresult) |
| 内核异常 | [`NumericalError`](#type-numericalerror) |

<a id="ref-types-coordinates"></a>

### 坐标、索引与导数类型别名

[头文件](../src/cpp/include/types/coordinates.h)

<a id="type-index"></a>

#### `Index`

```cpp
using Index = std::int32_t;
```

**功能**　从零开始的顶点或控制点索引。

<a id="type-point2"></a>

#### `Point2`

```cpp
using Point2 = std::array<double, 2>;
```

**功能**　参数图坐标，两个分量依次为 u、v。

<a id="type-point3"></a>

#### `Point3`

```cpp
using Point3 = std::array<double, 3>;
```

**功能**　三维坐标或方向，分量依次为 x、y、z。坐标空间由调用接口指定。

<a id="type-triangle"></a>

#### `Triangle`

```cpp
using Triangle = std::array<Index, 3>;
```

**功能**　同一网格中三个顶点的索引，排列顺序决定面绕序。

#### `AffineTransform`

```cpp
using AffineTransform = std::array<double, 12>;
```

**功能**　按行存储物理空间的 3 × 4 仿射矩阵。前三列为线性部分，第四列为平移。

<a id="type-firstderivative"></a>

#### `FirstDerivative`

```cpp
using FirstDerivative = std::array<std::array<double, 2>, 3>;
```

**功能**　单个查询点的一阶 UV 导数，形状 [3,2]。第一维为三维坐标分量，第二维依次为 u、v。

<a id="type-secondderivative"></a>

#### `SecondDerivative`

```cpp
using SecondDerivative = std::array<std::array<std::array<double, 2>, 2>, 3>;
```

**功能**　单个查询点的二阶 UV 导数，形状 [3,2,2]。每个坐标分量下按 `uu`、`uv`、`vu`、`vv` 排列。

<a id="type-trianglemesh"></a>

### `TriangleMesh`

[头文件](../src/cpp/include/types/triangle_mesh.h)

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

**功能**　拥有顶点坐标和半边拓扑的三角网格，可表示物理网格或参考球网格。索引三角面构造函数用于输入边界；半边构造函数转移已有拓扑。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_vertices` | `std::vector<Point3>` | 顶点坐标 `[V,3]`。 |
| `m_topology` | `HalfEdgeMesh` | 持有有向半边连接，顶点编号与 `m_vertices` 一致。 |

<a id="type-meshview"></a>

### `MeshView`

[头文件](../src/cpp/include/types/mesh_view.h)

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

### `SphereFrame`

[头文件](../src/cpp/include/types/sphere_frame.h)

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

### `SurfaceOptions`

[头文件](../src/cpp/include/types/surface_options.h)

```cpp
struct SurfaceOptions
{
    std::size_t m_influence_count = 20;
};
```

**功能**　规定参考球节点的影响邻域。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_influence_count` | `std::size_t` | 确定支撑半径的邻居序号，范围为 1 至 V−1。 |

<a id="type-surfacesnapshot"></a>

### `SurfaceSnapshot`

[头文件](../src/cpp/include/types/surface_snapshot.h)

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

### `EvaluationOrder`

[头文件](../src/cpp/include/types/evaluation_order.h)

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

### `EvaluationResult`

[头文件](../src/cpp/include/types/evaluation_result.h)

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

### `BasisValue`

[头文件](../src/cpp/include/types/basis_value.h) · [实现](../src/cpp/src/types/basis_value.cpp)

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

**功能**　以 CSR 格式持有查询点的活跃控制点索引及权重及截至指定阶数的 UV 导数。三个数组共用查询行偏移和控制点索引。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_query_point_offsets` | `std::vector<std::size_t>` | 长度 N+1，第 i 行的起止偏移分别为第 i 项与第 i+1 项，首值为 0，末值为 K。 |
| `m_control_indices` | `std::vector<Index>` | K 个活跃条目的控制点索引。 |
| `m_value` | `std::vector<double>` | `[K]`。每个活跃条目对应一个归一化权重。 |
| `m_first` | `std::vector<double>` | 一阶及以上填充 `[K,2]`，分量为 u、v，其余阶次为空。 |
| `m_second` | `std::vector<double>` | 二阶填充 `[K,2,2]`，分量为 uu、uv、vu、vv，其余阶次为空。 |

<a id="basis-value-public"></a>

#### 公有接口

<a id="fn-cpgeo-basisvalue-query-count"></a>

##### `query_count`

```cpp
[[nodiscard]] std::size_t query_count() const noexcept;
```

**功能**　从 CSR 行偏移计算查询数。

**所属类**　`cpgeo::BasisValue`。

**访问级别**　公有（`public`）。

**参数**　空参数列表。

**返回值**　`std::size_t`。查询点数，包含活跃条目数为零的行。

<a id="fn-cpgeo-basisvalue-nonzero-count"></a>

##### `nonzero_count`

```cpp
[[nodiscard]] std::size_t nonzero_count() const noexcept;
```

**功能**　统计所有查询行存储的控制点条目。

**所属类**　`cpgeo::BasisValue`。

**访问级别**　公有（`public`）。

**参数**　空参数列表。

**返回值**　`std::size_t`。活跃控制点索引总数 K。

<a id="type-samplingoptions"></a>

### `SamplingOptions`

[头文件](../src/cpp/include/types/sampling_options.h)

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

### `ReconstructionOptions`

[头文件](../src/cpp/include/types/reconstruction_options.h)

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
| `m_matching_alpha` | `double` | 控制点匹配的非负正则化权重。取 0 表示普通最小二乘。 |

<a id="type-meshqualityoptions"></a>

### `MeshQualityOptions`

[头文件](../src/cpp/include/types/mesh_quality_options.h)

```cpp
struct MeshQualityOptions
{
    double m_minimum_angle = std::numbers::pi / 1800.;
    double m_normal_cosine = -0.8660254037844386;
    double m_target_edge_length = 0.;
};
```

**功能**　集中保存翻边、补缝和接缝网络优化共同使用的软质量目标。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_minimum_angle` | `double` | 最小内角软目标，单位为弧度，默认 0.1°，取值范围 `[0, π/3)`。 |
| `m_normal_cosine` | `double` | 最大相邻法向夹角软目标的余弦，默认对应 150°，取值范围 `[-1,1]`。 |
| `m_target_edge_length` | `double` | 物理目标间距 h，采用模型单位；正值启用长边项，0 使用角度和法向项。 |

对称操作从调用选项传入角度目标，以 `m_spacing` 作为 h；采样和重建中的翻边以 `m_seed_size` 作为 h。共享公式见[统一网格质量标准](#mesh-quality-standard)。

<a id="type-symmetrygroup"></a>

### `SymmetryGroup`

```cpp
struct SymmetryGroup
{
    std::vector<AffineTransform> m_generators;
    double m_spacing = 1.;
    std::vector<Index> m_fixed_control_indices;
    bool m_replicate_primary = false;
    Point3 m_primary_direction{1., .3535533905932738, .24743582965269675};
    double m_min_triangle_angle_degrees = .1;
    double m_max_normal_angle_degrees = 150.;
};
```

**功能**　记录有限群生成元、切缝的标称控制点间距、输入固定点序列、固定标记复制策略、主区域内部方向以及新增接缝的质量目标。`m_min_triangle_angle_degrees` 为最小内角目标，默认 0.1°。`m_max_normal_angle_degrees` 为相邻法向夹角目标上限，默认 150°。角度目标用于分级优选，最终候选通过网格有效性条件验收。内核生成元 `AffineTransform` 保存齐次矩阵的前三行。

<a id="type-symmetrymap"></a>

### `SymmetryMap`

```cpp
struct SymmetryMap
{
    std::vector<std::array<Index, 3>> m_relations; ///< Primary, image, transform index.
    std::vector<std::array<double, 16>> m_transforms; ///< Shared row-major homogeneous isometries.
    std::size_t m_fixed_count = 0; ///< Fixed controls occupy [0, m_fixed_count).
};
```

**功能**　每个主点按矩阵编号依次记录 `{主点, 目标点, 变换编号}`。每个轨道拥有与群阶相等的独立顶点，各目标编号恰好出现一次。切缝与旋转轴上的输入控制点及固定标记一起移除。共享矩阵表第一项为恒等变换。`m_fixed_count` 给出结果网格的固定前缀长度。

<a id="type-symmetricmesh"></a>

### `SymmetricMesh`

```cpp
struct SymmetricMesh
{
    TriangleMesh m_mesh;
    SymmetryMap m_correspondence;
};
```

**功能**　同时持有物理网格和引用该网格的控制点对应表。固定控制点、自由控制点的编号均对应最终网格。

<a id="type-fitoptions"></a>

### `FitOptions`

[头文件](../src/cpp/include/types/fit_options.h)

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

### `SplinePatch`

[头文件](../src/cpp/include/types/spline_patch.h)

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

### `AxialChart`

[头文件](../src/cpp/include/types/axial_chart.h)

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

### `SplineFit`

[头文件](../src/cpp/include/types/spline_fit.h)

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

### `CsrMatrixView`

[头文件](../src/cpp/include/types/csr_matrix_view.h)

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

### `CgOptions`

[头文件](../src/cpp/include/types/cg_options.h)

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

### `CgStop`

[头文件](../src/cpp/include/types/cg_stop.h)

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

### `CgResult`

[头文件](../src/cpp/include/types/cg_result.h)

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

### `NumericalError`

[头文件](../src/cpp/include/types/numerical_error.h)

```cpp
class NumericalError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};
```

**功能**　表示几何或数值算法失败，通过 `using` 继承 `std::runtime_error` 的构造函数。C 边界将其转换为 `CPGEO_NUMERICAL_FAILURE`。

<a id="numericalerror-public"></a>

#### 公有接口

**构造函数访问级别**　公有（`public`）。

<a id="ref-half-edge-mesh"></a>

## `HalfEdgeMesh` · 半边拓扑与边界环

[头文件](../src/cpp/include/half_edge_mesh.h) · [实现](../src/cpp/src/half_edge_mesh.cpp)

```cpp
class HalfEdgeMesh
{
public:
    static constexpr Index m_invalid = -1;
    HalfEdgeMesh() = default;
    HalfEdgeMesh(std::size_t p_vertex_count, std::vector<Triangle> p_triangles);
    void validate() const;
    void append_faces(std::span<const Triangle> p_triangles, std::size_t p_vertex_count = 0);
    void replace_faces(std::span<const Index> p_face_indices, std::span<const Triangle> p_triangles);
    void replace_cavity(std::span<const Index> p_removed_faces, std::span<const Triangle> p_triangles);
    void remap_vertices(std::span<const Index> p_vertex_indices, std::size_t p_vertex_count);
    void reverse_winding();
    void remesh_edges(std::span<const std::array<Index, 3>> p_split_edges,
                      std::span<const Index> p_collapses, std::span<const Index> p_vertex_indices,
                      std::size_t p_vertex_count);
    [[nodiscard]] std::span<const Triangle> triangles() const noexcept;
    [[nodiscard]] std::size_t vertex_count() const noexcept;
    [[nodiscard]] Index outgoing(Index p_vertex) const;
    [[nodiscard]] Index origin(Index p_edge) const;
    [[nodiscard]] static Index next(Index p_edge) noexcept;
    [[nodiscard]] Index twin(Index p_edge) const;
    [[nodiscard]] std::vector<std::vector<Index>> boundary_loops() const;
    [[nodiscard]] bool flip_edge(Index p_edge);

private:
    void ensure_connectivity() const;

    std::size_t m_vertex_count = 0;
    std::vector<Triangle> m_triangles;
    mutable std::vector<Index> m_twins;
    mutable std::vector<Index> m_outgoing;
    mutable bool m_connectivity_dirty = false;
};
```

### 网格所有权与编辑批次

`TriangleMesh` 持有坐标和 `HalfEdgeMesh`，`MeshView` 通过引用借用拓扑。构建、参考球参数化、采样、重建、对称与翻边沿用半边对象；索引数组的导入导出集中在 C ABI 和文件边界。`triangles()` 借用所有者内部的面存储，供积分与质量评价使用。动态规划中的单面候选、回溯面和局部积分模板属于临时运算数据。

拓扑编辑通过可写引用独占进行。结构编辑批次完成后，`validate()` 或首次邻接查询建立一次有效连接缓存。原地翻边直接更新相关对偶与顶点入口。参考球节点初始化只生成节点坐标，连接借用控制网格的半边对象。对并行读者发布之前，独占阶段完成 `validate()`；并行工作线程只读共享同一连接。

### 半边编号与边界约定

保存有向三角网格的半边拓扑。顶点与面的编号沿用输入顺序。面 `f` 的第 `i` 条半边编号为 `3*f+i`，起点是该面的第 `i` 个顶点。各半边共享一张对偶索引表，各顶点保存一条出半边。边界顶点的入口为沿面绕序出发的边界半边。孤立顶点入口和边界半边的对偶索引取 `m_invalid`（−1）。

<a id="half-edge-mesh-public"></a>

### 公有接口

| 成员函数 | 访问级别 | 功能 | 输入及返回值 |
| --- | --- | --- | --- |
| `HalfEdgeMesh` | 公有（`public`） | 建立半边配对，验证边的绕序和顶点的一环连通性。 | `vertex_count` 为含孤立顶点的顶点总数，`triangles` 为按值传入的有向三角面。越界顶点、退化或重复面、绕序冲突及非流形拓扑引发 `std::invalid_argument`，索引容量溢出引发 `std::length_error`。 |
| `triangles` | 公有（`public`） | 读取当前三角面。 | 空参数。返回借用的只读视图，有效期至下一次拓扑编辑、赋值或销毁。 |
| `vertex_count` | 公有（`public`） | 读取顶点总数。 | 空参数。返回含孤立顶点的顶点数。 |
| `outgoing` | 公有（`public`） | 定位顶点的一环遍历入口。 | 输入顶点索引 `vertex`，返回出半边索引或 `m_invalid`。 |
| `origin` | 公有（`public`） | 读取半边起点。 | 输入半边索引 `edge`，返回顶点索引。 |
| `next` | 公有（`public`），静态（`static`） | 沿面绕序前进一条半边。 | 输入半边索引 `edge`，返回同一面内的下一条半边索引。 |
| `twin` | 公有（`public`） | 沿共享边跨面。 | 输入半边索引 `edge`，返回反向半边索引或 `m_invalid`。 |
| `boundary_loops` | 公有（`public`） | 沿面绕序追踪全部边界环。 | 空参数。返回各环的顶点序列，每个环的起点记录一次。闭合网格返回空序列。 |
| `flip_edge` | 公有（`public`） | 替换内部对角线，更新两侧三角面、对偶关系和顶点入口。 | 输入半边索引 `edge`。成功返回 `true`；边界边或已存在的目标对角线返回 `false`。几何质量和参考域定向由上层算法判定。 |

### 公有编辑接口

| 定义 | 功能 | 输入与结果 |
| --- | --- | --- |
| `HalfEdgeMesh()` | 建立空的拓扑所有者。 | 顶点数与面数均为零。 |
| `void validate() const` | 完成待提交编辑的邻接构建与流形校验。 | 成功后缓存供只读并行共享，非法边、绕序或顶点扇产生 `std::invalid_argument`。 |
| `void append_faces(std::span<const Triangle> p_triangles, std::size_t p_vertex_count = 0)` | 追加面批次并保留原面编号。 | `p_triangles` 借用本次追加的面；`p_vertex_count` 指定扩展顶点范围，零表示沿用当前范围。 |
| `void replace_faces(std::span<const Index> p_face_indices, std::span<const Triangle> p_triangles)` | 原地替换相同数量的面槽。 | 两个视图按行对应，其他面编号保持原值。 |
| `void replace_cavity(std::span<const Index> p_removed_faces, std::span<const Triangle> p_triangles)` | 移除面片并添加新的空腔剖分。 | 保留面的相对顺序，新增面位于末尾。 |
| `void remap_vertices(std::span<const Index> p_vertex_indices, std::size_t p_vertex_count)` | 重排顶点编号。 | `p_vertex_indices` 为旧编号到新编号的映射，已移除的孤立点取 `m_invalid`；有效缓存的对偶关系直接复用。 |
| `void reverse_winding()` | 反转整体面绕序。 | 面编号保持原值，对偶编号和顶点入口同步重排。 |
| `void remesh_edges(std::span<const std::array<Index, 3>> p_split_edges, std::span<const Index> p_collapses, std::span<const Index> p_vertex_indices, std::size_t p_vertex_count)` | 批量分裂、收缩独立边并压缩顶点编号。 | 分裂行包含两端点与新增点；收缩表记录原点的保留目标或 `m_invalid`；编号表覆盖扩展顶点范围。 |

编辑方法的返回类型为 `void`，调用方通过同一半边对象读取结果。批次中间的切割片可以暂时带有分离顶点扇，完整拼接后的 `validate()` 负责最终拓扑验收。面视图的有效期至下一次拓扑编辑、赋值或销毁。

### 私有函数

| 定义 | 功能 |
| --- | --- |
| `void ensure_connectivity() const` | 依据编辑标记刷新对偶与顶点入口缓存，验证边绕序、重复面及顶点扇连通性。只读阶段直接复用已准备的缓存。 |

### 顶点一环遍历

从 `outgoing(vertex_index)` 开始，以 `twin(next(next(half_edge_index)))` 访问同一顶点的下一张关联面。闭合一环以回到起始半边为终点，边界一环以 `m_invalid` 为终点。翻边后，半边编号仍指向同一面内的位置，该位置的端点可能改变。

<a id="section-surface"></a>

<a id="type-surface"></a>

## `Surface` · 曲面入口

[头文件](../src/cpp/include/surface.h)

`cpgeo::Surface` 表示一个闭合零亏格曲面，独占持有 [`Surface::Impl`](#type-surface-impl)。几何查询返回独立结果。控制网格、重建与对称更新在成功后提交。


**成员数据**

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_impl` | `std::unique_ptr<Impl>` | 独占持有私有实现对象。 |

<details>
<summary>完整类声明</summary>

```cpp
class Surface final
{
public:
    explicit Surface(MeshView p_control_mesh, const SurfaceOptions &p_options = {});
    explicit Surface(TriangleMesh p_control_mesh, const SurfaceOptions &p_options = {});
    ~Surface();
    Surface(const Surface &p_other) = delete;
    Surface &operator=(const Surface &p_other) = delete;
    [[nodiscard]] SurfaceSnapshot snapshot() const;
    void set_control_points(std::span<const Point3> p_control_points);
    void replace_control_mesh(MeshView p_control_mesh);
    void replace_control_mesh(TriangleMesh p_control_mesh);
    [[nodiscard]] EvaluationResult evaluate_reference(
        std::span<const Point3> p_reference_points,
        EvaluationOrder p_order = EvaluationOrder::position) const;
    [[nodiscard]] EvaluationResult evaluate_uv(
        std::span<const Point2> p_uv_points,
        EvaluationOrder p_order = EvaluationOrder::position) const;
    [[nodiscard]] BasisValue basis_reference(
        std::span<const Point3> p_reference_points,
        EvaluationOrder p_order = EvaluationOrder::position) const;
    [[nodiscard]] BasisValue basis_uv(
        std::span<const Point2> p_uv_points,
        EvaluationOrder p_order = EvaluationOrder::position) const;
    [[nodiscard]] TriangleMesh sample_reference_mesh(const SamplingOptions &p_options = {},
                                                     std::span<const Point3> p_initial_nodes = {}, std::size_t p_fixed_count = 0) const;
    [[nodiscard]] TriangleMesh sample_mesh(const SamplingOptions &p_options = {},
                                           std::span<const Point3> p_initial_nodes = {}, std::size_t p_fixed_count = 0) const;
    [[nodiscard]] SplineFit fit_spline_patches(const FitOptions &p_options = {}) const;
    [[nodiscard]] std::vector<Index> reconstruct(const ReconstructionOptions &p_options = {},
                                                 std::span<const Index> p_fixed_control_indices = {});
    [[nodiscard]] SymmetricMesh symmetry_preview(const SymmetryGroup &p_options) const;
    void symmetry_apply(const SymmetryGroup &p_options);

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};
```

</details>

<a id="surface-public"></a>

### 公有接口

| 成员函数 | 访问级别 | 用途 |
| --- | --- | --- |
| [`Surface`](#fn-cpgeo-surface-surface) | 公有（`public`） | 从闭合控制网格构建曲面与参考球参数化。 |
| [`~Surface`](#fn-cpgeo-surface-destruct-surface) | 公有（`public`） | 在当前实例的所有并发操作结束后释放其几何及组件。 |
| [`Surface（复制构造）`](#fn-cpgeo-surface-surface-copy) | 公有（`public`） | 复制构造已显式删除，每个曲面实例独占自己的状态与同步对象。 |
| [`operator=`](#fn-cpgeo-surface-operator-assign) | 公有（`public`） | 复制赋值已显式删除，替换控制网格使用 `replace_control_mesh`。 |
| [`snapshot`](#fn-cpgeo-surface-snapshot) | 公有（`public`） | 在同一版状态上取得几何和选项。 |
| [`set_control_points`](#fn-cpgeo-surface-set-control-points) | 公有（`public`） | 按现有控制点顺序更新物理坐标，复用参考球参数化。 |
| [`replace_control_mesh`](#fn-cpgeo-surface-replace-control-mesh) | 公有（`public`） | 替换物理控制网格，重建参考域并清空原对称分组。 |
| [`evaluate_reference`](#fn-cpgeo-surface-evaluate-reference) | 公有（`public`） | 按单位球坐标一次计算物理位置及截至指定阶数的固定 UV 导数。 |
| [`evaluate_uv`](#fn-cpgeo-surface-evaluate-uv) | 公有（`public`） | 按固定 UV 坐标一次计算物理位置及截至指定阶数的固定 UV 导数。 |
| [`basis_reference`](#fn-cpgeo-surface-basis-reference) | 公有（`public`） | 计算归一化权重及截至指定阶数的固定 UV 导数。 |
| [`basis_uv`](#fn-cpgeo-surface-basis-uv) | 公有（`public`） | 计算归一化权重及截至指定阶数的固定 UV 导数。 |
| [`sample_reference_mesh`](#fn-cpgeo-surface-sample-reference-mesh) | 公有（`public`） | 在参考球上调整种子密度并执行指定轮数的分片平滑。 |
| [`sample_mesh`](#fn-cpgeo-surface-sample-mesh) | 公有（`public`） | 把参考采样网格映射到物理空间。 |
| [`reconstruct`](#fn-cpgeo-surface-reconstruct) | 公有（`public`） | 重建物理控制网格，保留指定控制点的精确物理位置并清空原对称组。 |
| [`fit_spline_patches`](#fn-cpgeo-surface-fit-spline-patches) | 公有（`public`） | 在指定的采样位置公差内，以双三次 B 样条面片逼近曲面。 |
| [`symmetry_preview`](#surface-symmetry-preview) | 公有 | 生成候选网格和对应表。 |
| [`symmetry_apply`](#surface-symmetry-apply) | 公有 | 一次发布网格、参考参数化和对应表。 |

#### 构造与生命周期

<a id="fn-cpgeo-surface-surface"></a>

##### `Surface`

```cpp
explicit Surface(MeshView p_control_mesh, const SurfaceOptions &p_options = {});
```

**功能**　从闭合控制网格构建曲面与参考球参数化。曲面拥有构建后的几何。

**所属类**　`cpgeo::Surface`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_control_mesh` | 输入 | `MeshView` | 物理空间中闭合、亏格为零的控制网格。三角面索引引用网格顶点。 |
| `p_options` | 输入 | `const SurfaceOptions &` | 参考球节点的影响邻域大小。 |

**返回值**　构造函数，结果为当前实例。


**所有权重载**

```cpp
explicit Surface(TriangleMesh p_control_mesh, const SurfaceOptions &p_options = {});
```

接收已有坐标和半边拓扑的所有权，调用方通过 `std::move` 转移网格存储。`p_options` 为构建选项。

<a id="fn-cpgeo-surface-destruct-surface"></a>

##### `~Surface`

```cpp
~Surface();
```

**功能**　在当前实例的所有并发操作结束后释放其几何及组件。先前返回的快照继续有效。

**所属类**　`cpgeo::Surface`。

**访问级别**　公有（`public`）。

**参数**　空参数列表。

**返回值**　析构函数。

<a id="fn-cpgeo-surface-surface-copy"></a>

##### `Surface（复制构造）`

```cpp
Surface(const Surface &p_other) = delete;
```

**功能**　复制构造已显式删除，每个曲面实例独占自己的状态与同步对象。

**所属类**　`cpgeo::Surface`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_other` | 输入 | `const Surface &` | 复制操作的源曲面。 |

**返回值**　该声明标记为 `= delete`。

<a id="fn-cpgeo-surface-operator-assign"></a>

##### `operator=`

```cpp
Surface &operator=(const Surface &p_other) = delete;
```

**功能**　复制赋值已显式删除，替换控制网格使用 `replace_control_mesh`。

**所属类**　`cpgeo::Surface`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_other` | 输入 | `const Surface &` | 复制操作的源曲面。 |

**返回值**　该声明标记为 `= delete`。

#### 快照与控制网格

<a id="fn-cpgeo-surface-snapshot"></a>

##### `snapshot`

```cpp
[[nodiscard]] SurfaceSnapshot snapshot() const;
```

**功能**　在同一版状态上取得几何和选项。

**所属类**　`cpgeo::Surface`。

**访问级别**　公有（`public`）。

**参数**　空参数列表。

**返回值**　`SurfaceSnapshot`。独立持有控制网格、参考域、选项和对称映射的快照。

<a id="fn-cpgeo-surface-set-control-points"></a>

##### `set_control_points`

```cpp
void set_control_points(std::span<const Point3> p_control_points);
```

**功能**　按现有控制点顺序更新物理坐标，复用参考球参数化。

**所属类**　`cpgeo::Surface`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_control_points` | 输入 | `std::span<const Point3>` | 新的物理控制点坐标 `[V,3]`，数量和索引顺序与当前网格一致。 |

**返回值**　`void`。更新结果保存在当前曲面。

<a id="fn-cpgeo-surface-replace-control-mesh"></a>

##### `replace_control_mesh`

```cpp
void replace_control_mesh(MeshView p_control_mesh);
```

**功能**　替换物理控制网格，重建参考域并清空原对称分组。

**所属类**　`cpgeo::Surface`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_control_mesh` | 输入 | `MeshView` | 物理空间中闭合、亏格为零的控制网格。三角面索引引用网格顶点。 |

**返回值**　`void`。新状态在成功后提交。

**所有权重载**

```cpp
void replace_control_mesh(TriangleMesh p_control_mesh);
```

接收候选半边网格的所有权，完成参考节点与搜索索引重建后发布。

#### 曲面位置与导数

<a id="fn-cpgeo-surface-evaluate-reference"></a>

##### `evaluate_reference`

```cpp
[[nodiscard]] EvaluationResult evaluate_reference(
    std::span<const Point3> p_reference_points,
    EvaluationOrder p_order = EvaluationOrder::position) const;
```

**功能**　按单位球坐标一次计算物理位置及截至指定阶数的固定 UV 导数。

**所属类**　`cpgeo::Surface`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_reference_points` | 输入 | `std::span<const Point3>` | 单位球查询点 `[N,3]`。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高导数阶数，默认值为 `m_position`。 |

**返回值**　[`EvaluationResult`](#type-evaluationresult)。包含位置及截至 `order` 的各阶导数。

**异常**　`std::invalid_argument`。参考球北极支持位置求值，选择一阶或二阶导数时触发此异常。

<a id="fn-cpgeo-surface-evaluate-uv"></a>

##### `evaluate_uv`

```cpp
[[nodiscard]] EvaluationResult evaluate_uv(
    std::span<const Point2> p_uv_points,
    EvaluationOrder p_order = EvaluationOrder::position) const;
```

**功能**　按固定 UV 坐标一次计算物理位置及截至指定阶数的固定 UV 导数。

**所属类**　`cpgeo::Surface`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_uv_points` | 输入 | `std::span<const Point2>` | 固定参数图上的 UV 查询点 `[N,2]`。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高导数阶数，默认值为 `m_position`。 |

**返回值**　[`EvaluationResult`](#type-evaluationresult)。包含位置及截至 `order` 的各阶导数。

#### 稀疏基函数与导数

<a id="fn-cpgeo-surface-basis-reference"></a>

##### `basis_reference`

```cpp
[[nodiscard]] BasisValue basis_reference(
    std::span<const Point3> p_reference_points,
    EvaluationOrder p_order = EvaluationOrder::position) const;
```

**功能**　计算归一化权重及截至指定阶数的固定 UV 导数。

**所属类**　`cpgeo::Surface`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_reference_points` | 输入 | `std::span<const Point3>` | 参考球查询点 `[N,3]`，每个点为单位向量。零阶支持北极查询。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高导数阶数，默认返回零阶权重。 |

**返回值**　[`BasisValue`](#type-basisvalue)。每个查询点对应一行，`value`、`first`、`second` 按最高阶连续填充。

**异常**　`std::invalid_argument`。在固定参数图的北极查询一阶或二阶导数。

<a id="fn-cpgeo-surface-basis-uv"></a>

##### `basis_uv`

```cpp
[[nodiscard]] BasisValue basis_uv(
    std::span<const Point2> p_uv_points,
    EvaluationOrder p_order = EvaluationOrder::position) const;
```

**功能**　计算归一化权重及截至指定阶数的固定 UV 导数。

**所属类**　`cpgeo::Surface`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_uv_points` | 输入 | `std::span<const Point2>` | 固定参数图上的查询点 `[N,2]`，分量依次为 u、v。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高导数阶数，默认返回零阶权重。 |

**返回值**　[`BasisValue`](#type-basisvalue)。每个查询点对应一行，`value`、`first`、`second` 按最高阶连续填充。

#### 采样、重建与拟合

<a id="fn-cpgeo-surface-sample-reference-mesh"></a>

##### `sample_reference_mesh`

```cpp
[[nodiscard]] TriangleMesh sample_reference_mesh(const SamplingOptions &p_options = {},
                                                 std::span<const Point3> p_initial_nodes = {}, std::size_t p_fixed_count = 0) const;
```

**功能**　在参考球上调整种子密度并执行指定轮数的分片平滑。

**所属类**　`cpgeo::Surface`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_options` | 输入 | `const SamplingOptions &` | 物理目标边长与分片平滑轮数。 |
| `p_initial_nodes` | 输入 | `std::span<const Point3>` | 单位参考球上的有序种子。空视图表示采用曲面当前参考节点。 |
| `p_fixed_count` | 输入 | `std::size_t` | 种子序列中需要保留参考坐标和索引的前缀长度。 |

**返回值**　`TriangleMesh`。拥有顶点和连接关系的参考球网格。前 `p_fixed_count` 个种子保留原坐标和索引。

<a id="fn-cpgeo-surface-sample-mesh"></a>

##### `sample_mesh`

```cpp
[[nodiscard]] TriangleMesh sample_mesh(const SamplingOptions &p_options = {},
                                       std::span<const Point3> p_initial_nodes = {}, std::size_t p_fixed_count = 0) const;
```

**功能**　把参考采样网格映射到物理空间。

**所属类**　`cpgeo::Surface`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_options` | 输入 | `const SamplingOptions &` | 物理目标边长与分片平滑轮数。 |
| `p_initial_nodes` | 输入 | `std::span<const Point3>` | 单位参考球上的有序种子。空视图表示采用曲面当前参考节点。 |
| `p_fixed_count` | 输入 | `std::size_t` | 种子序列中需要保留参考坐标和索引的前缀长度。 |

**返回值**　`TriangleMesh`。物理采样网格，相同输入产生与 `sample_reference_mesh` 相同的顶点顺序和连接关系。

<a id="fn-cpgeo-surface-reconstruct"></a>

##### `reconstruct`

```cpp
[[nodiscard]] std::vector<Index> reconstruct(const ReconstructionOptions &p_options = {},
                                             std::span<const Index> p_fixed_control_indices = {});
```

**功能**　重建物理控制网格，保留指定控制点的精确物理位置并清空原对称组。

候选状态由 [`SurfaceReconstructor::reconstruct()`](#fn-cpgeo-detail-surfacereconstructor-reconstruct) 构建。

**所属类**　`cpgeo::Surface`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_options` | 输入 | `const ReconstructionOptions &` | 采样选项、物理控制点拟合开关及正则化权重。 |
| `p_fixed_control_indices` | 输入 | `std::span<const Index>` | 原控制网格中需要精确保留物理位置的控制点索引，顺序决定返回索引的顺序。 |

**返回值**　`std::vector<Index>`。按 `p_fixed_control_indices` 顺序排列的新控制点索引。

<a id="fn-cpgeo-surface-fit-spline-patches"></a>

##### `fit_spline_patches`

```cpp
[[nodiscard]] SplineFit fit_spline_patches(const FitOptions &p_options = {}) const;
```

**功能**　在指定的采样位置公差内，以双三次 B 样条面片逼近曲面。

**所属类**　`cpgeo::Surface`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_options` | 输入 | `const FitOptions &` | 位置公差、单轴分段上限与每片目标节点数。 |

**返回值**　`SplineFit`。拟合面片、参数图以及位置误差与接缝误差统计。

#### 对称预览与提交

<a id="surface-symmetry-preview"></a>

##### `symmetry_preview`（公有）

```cpp
[[nodiscard]] SymmetricMesh symmetry_preview(const SymmetryGroup &p_options) const;
```

**功能**　以读锁生成独立的候选网格。`p_options` 为输入的有限群和固定点选项。返回值 `SymmetricMesh` 包含固定前缀、对应三元组与齐次矩阵。

<a id="surface-symmetry-apply"></a>

##### `symmetry_apply`（公有）

```cpp
void symmetry_apply(const SymmetryGroup &p_options);
```

**功能**　以写锁构建并发布候选几何状态。`p_options` 与预览相同，返回类型为 `void`。已提交的网格和对应表可由 `snapshot()` 读取。

<a id="section-impl"></a>

<a id="type-surface-impl"></a>

### 私有实现 `Surface::Impl`

[头文件](../src/cpp/include/detail/surface_impl.h)

`Surface` 的私有嵌套类型。它拥有读写锁、当前状态及四个组件。成员按声明顺序构造，使构建器和映射器的生命周期覆盖重建器。


**成员数据**

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_state_mutex` | `std::shared_mutex` | 当前曲面实例的读写锁。 |
| `m_builder` | `const detail::SurfaceBuilder` | 负责构建参考域和候选状态的组件。 |
| `m_mapper` | `const detail::SurfaceMapper` | 负责曲面求值及基函数查询的组件。 |
| `m_reconstructor` | `const detail::SurfaceReconstructor` | 执行采样、重建和拟合的组件。 |
| `m_symmetry` | `const detail::SurfaceSymmetry` | 构造对称候选网格的组件。 |
| `m_state` | `detail::SurfaceState` | 由读写锁保护的当前曲面状态。 |

<details>
<summary>完整类声明</summary>

```cpp
class Surface::Impl
{
public:
    Impl(TriangleMesh p_control_mesh, const SurfaceOptions &p_options);
    void apply_symmetry(SymmetricMesh p_candidate);

private:
    friend class Surface;

    mutable std::shared_mutex m_state_mutex;
    const detail::SurfaceBuilder m_builder;
    const detail::SurfaceMapper m_mapper;
    const detail::SurfaceReconstructor m_reconstructor;
    const detail::SurfaceSymmetry m_symmetry;
    detail::SurfaceState m_state;
};
```

</details>

<a id="surface-impl-public"></a>

#### 公有接口

| 成员函数 | 访问级别 | 用途 |
| --- | --- | --- |
| [`Impl`](#fn-cpgeo-surface-impl-impl) | 公有（`public`） | 构建初始曲面状态，建立四个组件间的依赖关系。 |
| [`apply_symmetry`](#fn-cpgeo-surface-impl-apply-symmetry) | 公有（`public`） | 在调用方持有写锁期间，一并发布候选网格、重建后的参考域及控制点对应表。 |

<a id="fn-cpgeo-surface-impl-impl"></a>

##### `Impl`

```cpp
Impl(TriangleMesh p_control_mesh, const SurfaceOptions &p_options);
```

**功能**　构建初始曲面状态，建立四个组件间的依赖关系。

**所属类**　`cpgeo::Surface::Impl`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_control_mesh` | 输入 | `TriangleMesh` | 转移物理控制坐标和已有半边拓扑的所有权。 |
| `p_options` | 输入 | `const SurfaceOptions &` | 参考球节点的影响邻域大小。 |

**返回值**　构造函数，结果为当前实例。

<a id="fn-cpgeo-surface-impl-apply-symmetry"></a>

##### `apply_symmetry`

```cpp
void apply_symmetry(SymmetricMesh p_candidate);
```

**功能**　在调用方持有写锁期间，一并发布候选网格、重建后的参考域及控制点对应表。

**所属类**　`cpgeo::Surface::Impl`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_candidate` | 输入 | `SymmetricMesh` | 待提交的对称网格与控制点对应表。 |

**返回值**　`void`。更新当前实现对象的曲面状态。

<a id="section-builder"></a>

<a id="type-detail-surfacebuilder"></a>

## `SurfaceBuilder` · 曲面构建

[头文件](../src/cpp/include/detail/surface_builder.h)

构建器根据物理控制网格的顶点和三角面连接关系计算参考球节点、校正绕序并建立支撑邻域，生成 [`detail::SurfaceState`](#type-detail-surfacestate)。


<details>
<summary>完整类声明</summary>

```cpp
class SurfaceBuilder
{
  public:
    [[nodiscard]] SurfaceState build(TriangleMesh p_control_mesh, const SurfaceOptions &p_options,
                                     SymmetryMap p_correspondence = {}) const;

  private:
    struct DiskCut
    {
        std::vector<std::uint8_t> m_inside;
        std::vector<Index> m_boundary; // Ordered vertices of the common loop.
    };
    static void validate_control_mesh(const HalfEdgeMesh &p_topology);
    [[nodiscard]] static std::vector<Point3> initialize_knots(const HalfEdgeMesh &p_topology);
    [[nodiscard]] static std::optional<DiskCut> split_into_disks(const HalfEdgeMesh &p_topology, Index p_seed);
    [[nodiscard]] static std::vector<Point3> embed_overlapping_charts(const DiskCut &p_cut,
                                                                      const HalfEdgeMesh &p_topology);
    [[nodiscard]] static std::vector<Point3> embed_polar_disk(const HalfEdgeMesh &p_topology);
    [[nodiscard]] static std::vector<Point2> solve_harmonic_chart(
        const HalfEdgeMesh &p_topology, std::span<const std::uint8_t> p_free_vertices,
        std::vector<Point2> p_initial_uv);
    [[nodiscard]] static std::optional<std::vector<Point3>> orient_reference_mesh(
        std::vector<Point3> p_knots, const HalfEdgeMesh &p_topology);
    [[nodiscard]] static std::vector<Point3> relax_hemisphere_charts(std::vector<Point3> p_nodes,
                                                                     const HalfEdgeMesh &p_topology);
    [[nodiscard]] static std::vector<double> compute_support_thresholds(std::span<const Point3> p_knots,
                                                                        std::size_t p_influence_count);
};
```

</details>

<a id="builder-public"></a>

### 公有接口

| 成员函数 | 访问级别 | 用途 |
| --- | --- | --- |
| [`build`](#fn-cpgeo-detail-surfacebuilder-build) | 公有（`public`） | 构建候选参数化，保留控制点索引及一致的物理绕序。 |

#### 构建入口

<a id="fn-cpgeo-detail-surfacebuilder-build"></a>

##### `build`

```cpp
[[nodiscard]] SurfaceState build(TriangleMesh p_control_mesh, const SurfaceOptions &p_options,
                                 SymmetryMap p_correspondence = {}) const;
```

**功能**　构建候选参数化，保留控制点索引及一致的物理绕序。应用对称时传入预览对应表。

**所属类**　`cpgeo::detail::SurfaceBuilder`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_control_mesh` | 输入 | `TriangleMesh` | 物理空间中闭合、亏格为零的控制网格。三角面索引引用网格顶点。 |
| `p_options` | 输入 | `const SurfaceOptions &` | 参考球节点的影响邻域大小。 |
| `p_correspondence` | 输入 | `SymmetryMap` | 候选网格上的对称控制点分组。空映射表示常规构建。 |

**返回值**　`SurfaceState`。拥有定向参考域、支撑半径、搜索索引及对称关系的曲面状态。

<a id="builder-private"></a>

### 私有函数

| 成员函数 | 访问级别 | 用途 |
| --- | --- | --- |
| [`validate_control_mesh`](#fn-cpgeo-detail-surfacebuilder-validate-control-mesh) | 私有（`private`），静态（`static`） | 校验控制网格的连通性、闭合性及零亏格拓扑。 |
| [`initialize_knots`](#fn-cpgeo-detail-surfacebuilder-initialize-knots) | 私有（`private`），静态（`static`） | 用重叠调和参数图构建参考节点。 |
| [`split_into_disks`](#fn-cpgeo-detail-surfacebuilder-split-into-disks) | 私有（`private`），静态（`static`） | 在控制拓扑上寻找两个盘形参数区的公共边界。 |
| [`embed_overlapping_charts`](#fn-cpgeo-detail-surfacebuilder-embed-overlapping-charts) | 私有（`private`），静态（`static`） | 将共享边界的两个盘形参数图嵌入单位球。 |
| [`embed_polar_disk`](#fn-cpgeo-detail-surfacebuilder-embed-polar-disk) | 私有（`private`），静态（`static`） | 利用极区盘形参数图构造备用球面嵌入。 |
| [`solve_harmonic_chart`](#fn-cpgeo-detail-surfacebuilder-solve-harmonic-chart) | 私有（`private`），静态（`static`） | 固定边界条件，求解自由顶点的调和 UV 坐标。 |
| [`orient_reference_mesh`](#fn-cpgeo-detail-surfacebuilder-orient-reference-mesh) | 私有（`private`），静态（`static`） | 检查单次球面覆盖，协调参考域定向与物理绕序。 |
| [`relax_hemisphere_charts`](#fn-cpgeo-detail-surfacebuilder-relax-hemisphere-charts) | 私有（`private`），静态（`static`） | 以球面 Z 坐标阈值交替求解南北重叠 harmonic 参数图。 |
| [`compute_support_thresholds`](#fn-cpgeo-detail-surfacebuilder-compute-support-thresholds) | 私有（`private`），静态（`static`） | 以第 k 个最近邻确定每个控制节点的支撑半径。 |

#### 网格校验与参考节点初始化

<a id="fn-cpgeo-detail-surfacebuilder-validate-control-mesh"></a>

##### `validate_control_mesh`

```cpp
static void validate_control_mesh(const HalfEdgeMesh &p_topology);
```

**功能**　校验控制网格的连通性、闭合性及零亏格拓扑。

**所属类**　`cpgeo::detail::SurfaceBuilder`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_topology` | 输入 | `const HalfEdgeMesh &` | 按原顶点和面索引组织的有向半边拓扑。 |

**返回值**　`void`。正常返回表示通过校验。

**异常**　`std::invalid_argument`。控制网格的拓扑与连通、闭合、零亏格条件不符。

<a id="fn-cpgeo-detail-surfacebuilder-initialize-knots"></a>

##### `initialize_knots`

```cpp
[[nodiscard]] static std::vector<Point3> initialize_knots(const HalfEdgeMesh &p_topology);
```

**功能**　通过赤道公共边界与南北重叠 harmonic 参数图建立参考节点。

**流程**

1. 闭合半边拓扑校验与 BFS 图距离分区。距离层按区域点数接近一半排序，必要时更换 BFS 起点。
2. 单一闭环切口校验与实际盘形顶点集合重建。赤道上的三顶点面对应退化球面三角形，此类切口进入后续候选重试。
3. 公共边界等角排列在赤道上；球极投影中的圆半径为 2，球面 Z 坐标为 0。
4. 固定公共边界，分别求解南、北两张 harmonic 参数图。UV 方程采用无权图 Laplacian，对应边长平方弹簧能量；两半球独立求解并提升到对应半球。
5. 按 `z < 0.7` 和 `z > -0.7` 交替选择自由点，固定另一端球冠，重新求解 harmonic 方程。重叠区参与两次求解。
6. 逐轮评估参考三角形的平均形状畸变。形状相对变化阈值为 `1e-4`，坐标变化阈值为 `1e-8`，最多 16 轮，采用质量最好的有效 harmonic 结果。
7. 逐面定向及总立体角 `4π` 验证。小规模特殊拓扑采用 harmonic 极区盘形备用嵌入。
8. 按最终参考节点计算第 k 近邻弦长支撑半径，构建支撑域搜索索引。

**所属类**　`cpgeo::detail::SurfaceBuilder`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_topology` | 输入 | `const HalfEdgeMesh &` | 按原顶点和面索引组织的有向半边拓扑。 |

**返回值**　`std::vector<Point3>`。按控制点顺序排列的定向参考球节点，连接复用输入半边对象。

#### 盘形分区与调和参数化

[DiskCut](#type-detail-surfacebuilder-diskcut)

<a id="fn-cpgeo-detail-surfacebuilder-split-into-disks"></a>

##### `split_into_disks`

```cpp
[[nodiscard]] static std::optional<DiskCut> split_into_disks(const HalfEdgeMesh &p_topology, Index p_seed);
```

**功能**　在控制拓扑上寻找两个盘形参数区的公共边界。

**所属类**　`cpgeo::detail::SurfaceBuilder`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_topology` | 输入 | `const HalfEdgeMesh &` | 按原顶点和面索引组织的有向半边拓扑。 |
| `p_seed` | 输入 | `Index` | 图距离分区的 BFS 起点编号。 |

**返回值**　`std::optional<DiskCut>`。分区及有序边界。划分失败返回空值。

<a id="fn-cpgeo-detail-surfacebuilder-embed-overlapping-charts"></a>

##### `embed_overlapping_charts`

```cpp
[[nodiscard]] static std::vector<Point3> embed_overlapping_charts(const DiskCut &p_cut,
                                                                  const HalfEdgeMesh &p_topology);
```

**功能**　将共享边界的两个盘形参数图嵌入单位球。

**所属类**　`cpgeo::detail::SurfaceBuilder`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_cut` | 输入 | `const DiskCut &` | 两个盘形参数区的划分及公共有序边界。 |
| `p_topology` | 输入 | `const HalfEdgeMesh &` | 按原顶点和面索引组织的有向半边拓扑。 |

**返回值**　`std::vector<Point3>`。按控制点顺序排列的单位球节点。

<a id="fn-cpgeo-detail-surfacebuilder-embed-polar-disk"></a>

##### `embed_polar_disk`

```cpp
[[nodiscard]] static std::vector<Point3> embed_polar_disk(const HalfEdgeMesh &p_topology);
```

**功能**　利用极区盘形参数图构造备用球面嵌入。

**所属类**　`cpgeo::detail::SurfaceBuilder`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_topology` | 输入 | `const HalfEdgeMesh &` | 按原顶点和面索引组织的有向半边拓扑。 |

**返回值**　`std::vector<Point3>`。按控制点顺序排列的单位球节点。

<a id="fn-cpgeo-detail-surfacebuilder-solve-harmonic-chart"></a>

##### `solve_harmonic_chart`

```cpp
[[nodiscard]] static std::vector<Point2> solve_harmonic_chart(const HalfEdgeMesh &p_topology, std::span<const std::uint8_t> p_free_vertices,
                                                              std::vector<Point2> p_initial_uv);
```

**功能**　固定边界条件，求解自由顶点的调和 UV 坐标。

**所属类**　`cpgeo::detail::SurfaceBuilder`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_topology` | 输入 | `const HalfEdgeMesh &` | 按原顶点和面索引组织的有向半边拓扑。 |
| `p_free_vertices` | 输入 | `std::span<const std::uint8_t>` | 按顶点排列的标记。非零项表示对应顶点的两个 UV 坐标参与求解。 |
| `p_initial_uv` | 输入 | `std::vector<Point2>` | 所有顶点的初始 UV 坐标，包含固定边界值。 |

**返回值**　`std::vector<Point2>`。按顶点排列的全体 UV 坐标，其中固定顶点取 `p_initial_uv` 的原值。

#### 参考域定向与支撑半径

<a id="fn-cpgeo-detail-surfacebuilder-orient-reference-mesh"></a>

##### `orient_reference_mesh`

```cpp
[[nodiscard]] static std::optional<std::vector<Point3>> orient_reference_mesh(
            std::vector<Point3> p_knots, const HalfEdgeMesh &p_topology);
```

**功能**　检查单次球面覆盖，协调参考域定向与物理绕序。整体参数图反向时反射参考节点。

**所属类**　`cpgeo::detail::SurfaceBuilder`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_knots` | 输入 | `std::vector<Point3>` | 按控制点索引排列的参考球节点。 |
| `p_topology` | 输入 | `const HalfEdgeMesh &` | 只读借用原控制网格的有向半边连接。 |

**返回值**　`std::optional<std::vector<Point3>>`。定向后的参考节点，覆盖检查失败返回空值。

<a id="fn-cpgeo-detail-surfacebuilder-relax-hemisphere-charts"></a>

##### `relax_hemisphere_charts`

```cpp
[[nodiscard]] static std::vector<Point3> relax_hemisphere_charts(std::vector<Point3> p_nodes,
                                                               const HalfEdgeMesh &p_topology);
```

**功能**　南北交替进行重叠 harmonic 松弛。南侧自由集为 `z < 0.7`，北侧自由集为 `z > -0.7`，另一侧球冠提供固定边界。参数图使用相反球极，投影奇点位于求解边界上时采用轻微倾斜的球极。

**所属类**　`cpgeo::detail::SurfaceBuilder`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_nodes` | 输入 | `std::vector<Point3>` | 已通过定向及单覆盖校验的初始参考节点。 |
| `p_topology` | 输入 | `const HalfEdgeMesh &` | 原控制点索引及有向三角面连接。 |

**迭代**　每次 harmonic 方程由 CG 求解到残差收敛。UV 步长回退用于保持参考面的方向及球面单覆盖。每轮按 `mean(1/q²)` 评估三角形形状，其中 `q = 4√3 A / Σl²`，`A` 为参考三角形弦平面面积、`l` 为弦边长。轮次终止使用形状变化或坐标变化，质量最好的 harmonic 结果作为输出。全部节点更新均来自 harmonic 方程。

**返回值**　`std::vector<Point3>`。按原控制点索引排列的参考球节点。

<a id="fn-cpgeo-detail-surfacebuilder-compute-support-thresholds"></a>

##### `compute_support_thresholds`

```cpp
[[nodiscard]] static std::vector<double> compute_support_thresholds(std::span<const Point3> p_knots,
                                                                    std::size_t p_influence_count);
```

**功能**　以第 k 个最近邻确定每个控制节点的支撑半径。

**所属类**　`cpgeo::detail::SurfaceBuilder`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_knots` | 输入 | `std::span<const Point3>` | 按控制点索引排列的参考球节点。 |
| `p_influence_count` | 输入 | `std::size_t` | 邻居序号，取值为 1 至其他节点总数。 |

**返回值**　`std::vector<double>`。按节点排列的弦长距离，k 取 `p_influence_count`。

<a id="type-detail-surfacebuilder-diskcut"></a>

### 私有类型

#### `SurfaceBuilder::DiskCut`

[头文件](../src/cpp/include/detail/surface_builder.h)

```cpp
struct DiskCut
{
    std::vector<std::uint8_t> m_inside;
    std::vector<Index> m_boundary;
};
```

**访问级别**　`SurfaceBuilder` 的私有（`private`）嵌套结构体。

**功能**　构建器的内部中间结果，描述两个盘形参数区和公共边界。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_inside` | `std::vector<std::uint8_t>` | 盘形参数区的归属标记。 |
| `m_boundary` | `std::vector<Index>` | 两区共用的有序边界顶点。 |

<a id="section-mapper"></a>

<a id="type-detail-surfacemapper"></a>

## `SurfaceMapper` · 映射与基函数

[头文件](../src/cpp/include/detail/surface_mapper.h)

映射器从传入的 [`detail::SurfaceState`](#type-detail-surfacestate) 读取几何和搜索索引。参考球和 UV 入口的导数都相对于固定 UV 图。分片平滑通过 `evaluate_in_chart()` 选择自己的局部坐标架。


<details>
<summary>完整类声明</summary>

```cpp
class SurfaceMapper
{
public:
    [[nodiscard]] EvaluationResult evaluate_reference(
        const SurfaceState &p_state, std::span<const Point3> p_reference_points,
        EvaluationOrder p_order = EvaluationOrder::position) const;

    [[nodiscard]] EvaluationResult evaluate_uv(
        const SurfaceState &p_state, std::span<const Point2> p_uv_points,
        EvaluationOrder p_order = EvaluationOrder::position) const;

    [[nodiscard]] BasisValue basis_reference(
        const SurfaceState &p_state, std::span<const Point3> p_reference_points,
        EvaluationOrder p_order = EvaluationOrder::position) const;

    [[nodiscard]] BasisValue basis_uv(
        const SurfaceState &p_state, std::span<const Point2> p_uv_points,
        EvaluationOrder p_order = EvaluationOrder::position) const;

    [[nodiscard]] EvaluationResult evaluate_in_chart(const SurfaceState &p_state,
                                                     std::span<const Point3> p_reference_points, const SphereFrame &p_frame,
                                                     EvaluationOrder p_order = EvaluationOrder::position) const;

private:

    [[nodiscard]] BasisValue assemble_basis(const SurfaceState &p_state, std::span<const Point3> p_reference_points,
                                            const SphereFrame &p_frame, EvaluationOrder p_order) const;

    [[nodiscard]] static BasisValue compute_basis_row(const SurfaceSnapshot &p_geometry,
                                                      const Point3 &p_reference_point, std::vector<Index> p_control_indices,
                                                      const SphereFrame &p_frame, EvaluationOrder p_order);
};
```

</details>

<a id="mapper-public"></a>

### 公有接口

| 成员函数 | 访问级别 | 用途 |
| --- | --- | --- |
| [`evaluate_reference`](#fn-cpgeo-detail-surfacemapper-evaluate-reference) | 公有（`public`） | 按单位球坐标一次计算物理位置及截至指定阶数的固定 UV 导数。 |
| [`basis_reference`](#fn-cpgeo-detail-surfacemapper-basis-reference) | 公有（`public`） | 计算归一化权重及截至指定阶数的固定 UV 导数。 |
| [`evaluate_uv`](#fn-cpgeo-detail-surfacemapper-evaluate-uv) | 公有（`public`） | 按固定 UV 坐标一次计算物理位置及截至指定阶数的固定 UV 导数。 |
| [`basis_uv`](#fn-cpgeo-detail-surfacemapper-basis-uv) | 公有（`public`） | 计算归一化权重及截至指定阶数的固定 UV 导数。 |
| [`evaluate_in_chart`](#fn-cpgeo-detail-surfacemapper-evaluate-in-chart) | 公有（`public`） | 使用分片自身的球极投影标架求值。 |

#### 参考球查询

<a id="fn-cpgeo-detail-surfacemapper-evaluate-reference"></a>

##### `evaluate_reference`

```cpp
[[nodiscard]] EvaluationResult evaluate_reference(
    const SurfaceState &p_state, std::span<const Point3> p_reference_points,
    EvaluationOrder p_order = EvaluationOrder::position) const;
```

**功能**　按单位球坐标一次计算物理位置及截至指定阶数的固定 UV 导数。

**所属类**　`cpgeo::detail::SurfaceMapper`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_state` | 输入 | `const SurfaceState &` | 同一版曲面的几何与搜索索引。 |
| `p_reference_points` | 输入 | `std::span<const Point3>` | 单位球查询点 `[N,3]`。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高导数阶数，默认值为 `m_position`。 |

**返回值**　[`EvaluationResult`](#type-evaluationresult)。包含位置及截至 `order` 的各阶导数。

**异常**　`std::invalid_argument`。参考球北极支持位置求值，选择一阶或二阶导数时触发此异常。

<a id="fn-cpgeo-detail-surfacemapper-basis-reference"></a>

##### `basis_reference`

```cpp
[[nodiscard]] BasisValue basis_reference(
    const SurfaceState &p_state, std::span<const Point3> p_reference_points,
    EvaluationOrder p_order = EvaluationOrder::position) const;
```

**功能**　计算归一化权重及截至指定阶数的固定 UV 导数。

**所属类**　`cpgeo::detail::SurfaceMapper`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_state` | 输入 | `const SurfaceState &` | 同一版曲面的几何及配套的参考域搜索索引。 |
| `p_reference_points` | 输入 | `std::span<const Point3>` | 参考球查询点 `[N,3]`，每个点为单位向量。零阶支持北极查询。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高导数阶数，默认返回零阶权重。 |

**返回值**　[`BasisValue`](#type-basisvalue)。每个查询点对应一行，`value`、`first`、`second` 按最高阶连续填充。

**异常**　`std::invalid_argument`。在固定参数图的北极查询一阶或二阶导数。

#### 固定 UV 参数图查询

<a id="fn-cpgeo-detail-surfacemapper-evaluate-uv"></a>

##### `evaluate_uv`

```cpp
[[nodiscard]] EvaluationResult evaluate_uv(
    const SurfaceState &p_state, std::span<const Point2> p_uv_points,
    EvaluationOrder p_order = EvaluationOrder::position) const;
```

**功能**　按固定 UV 坐标一次计算物理位置及截至指定阶数的固定 UV 导数。

**所属类**　`cpgeo::detail::SurfaceMapper`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_state` | 输入 | `const SurfaceState &` | 同一版曲面的几何与搜索索引。 |
| `p_uv_points` | 输入 | `std::span<const Point2>` | 固定参数图上的 UV 查询点 `[N,2]`。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高导数阶数，默认值为 `m_position`。 |

**返回值**　[`EvaluationResult`](#type-evaluationresult)。包含位置及截至 `order` 的各阶导数。

<a id="fn-cpgeo-detail-surfacemapper-basis-uv"></a>

##### `basis_uv`

```cpp
[[nodiscard]] BasisValue basis_uv(
    const SurfaceState &p_state, std::span<const Point2> p_uv_points,
    EvaluationOrder p_order = EvaluationOrder::position) const;
```

**功能**　计算归一化权重及截至指定阶数的固定 UV 导数。

**所属类**　`cpgeo::detail::SurfaceMapper`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_state` | 输入 | `const SurfaceState &` | 同一版曲面的几何及配套的参考域搜索索引。 |
| `p_uv_points` | 输入 | `std::span<const Point2>` | 固定参数图上的查询点 `[N,2]`，分量依次为 u、v。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高导数阶数，默认返回零阶权重。 |

**返回值**　[`BasisValue`](#type-basisvalue)。每个查询点对应一行，`value`、`first`、`second` 按最高阶连续填充。

#### 局部参数图求值

<a id="fn-cpgeo-detail-surfacemapper-evaluate-in-chart"></a>

##### `evaluate_in_chart`

```cpp
[[nodiscard]] EvaluationResult evaluate_in_chart(const SurfaceState &p_state,
                                                 std::span<const Point3> p_reference_points, const SphereFrame &p_frame,
                                                 EvaluationOrder p_order = EvaluationOrder::position) const;
```

**功能**　使用分片自身的球极投影标架求值。

**所属类**　`cpgeo::detail::SurfaceMapper`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_state` | 输入 | `const SurfaceState &` | 同一版曲面的几何及配套的参考域搜索索引。 |
| `p_reference_points` | 输入 | `std::span<const Point3>` | 参考球查询点 `[N,3]`，每个点为单位向量。 |
| `p_frame` | 输入 | `const SphereFrame &` | 指定切向基和投影极点的局部球极投影标架。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高导数阶数，返回零阶至该阶的全部结果。 |

**返回值**　`EvaluationResult`。物理位置及对该局部参数图的指定阶次导数。

<a id="mapper-private"></a>

### 私有函数

| 成员函数 | 访问级别 | 用途 |
| --- | --- | --- |
| [`assemble_basis`](#fn-cpgeo-detail-surfacemapper-assemble-basis) | 私有（`private`） | 按指定阶次装配一批参考点的稀疏基函数。 |
| [`compute_basis_row`](#fn-cpgeo-detail-surfacemapper-compute-basis-row) | 私有（`private`），静态（`static`） | 在一个参考球点计算归一化权重及截至指定阶数的局部导数。 |

#### 稀疏权重装配

<a id="fn-cpgeo-detail-surfacemapper-assemble-basis"></a>

##### `assemble_basis`

```cpp
[[nodiscard]] BasisValue assemble_basis(const SurfaceState &p_state, std::span<const Point3> p_reference_points,
                                        const SphereFrame &p_frame, EvaluationOrder p_order) const;
```

**功能**　按指定阶次装配一批参考点的稀疏基函数。

**所属类**　`cpgeo::detail::SurfaceMapper`。

**访问级别**　私有（`private`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_state` | 输入 | `const SurfaceState &` | 同一版曲面的几何及配套的参考域搜索索引。 |
| `p_reference_points` | 输入 | `std::span<const Point3>` | 参考球查询点 `[N,3]`，每个点为单位向量。 |
| `p_frame` | 输入 | `const SphereFrame &` | 指定切向基和投影极点的局部球极投影标架。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高阶数，包含零阶至该阶的全部结果。 |

**返回值**　`BasisValue`。每个查询点占一行，权重与各阶导数共享稀疏索引。

<a id="fn-cpgeo-detail-surfacemapper-compute-basis-row"></a>

##### `compute_basis_row`

```cpp
[[nodiscard]] static BasisValue compute_basis_row(const SurfaceSnapshot &p_geometry,
                                                  const Point3 &p_reference_point, std::vector<Index> p_control_indices,
                                                  const SphereFrame &p_frame, EvaluationOrder p_order);
```

**功能**　在一个参考球点计算归一化权重及截至指定阶数的局部导数。

**所属类**　`cpgeo::detail::SurfaceMapper`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_geometry` | 输入 | `const SurfaceSnapshot &` | 提供参考节点和支撑半径的曲面快照。 |
| `p_reference_point` | 输入 | `const Point3 &` | 单位参考球上的一个查询方向。 |
| `p_control_indices` | 输入 | `std::vector<Index>` | 移入结果行的候选控制点索引，顺序决定结果的排列。 |
| `p_frame` | 输入 | `const SphereFrame &` | 指定切向基和投影极点的局部球极投影标架。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高阶数，包含零阶至该阶的全部结果。 |

**返回值**　`BasisValue`。单行结果，权重和导数按 `p_control_indices` 顺序排列。

<a id="section-reconstructor"></a>

<a id="type-detail-surfacereconstructor"></a>

## `SurfaceReconstructor` · 采样、重建与拟合

[头文件](../src/cpp/include/detail/surface_reconstructor.h)

重建器借用 [`SurfaceBuilder`](#type-detail-surfacebuilder) 和 [`SurfaceMapper`](#type-detail-surfacemapper)。参考球采样生成种子与连接关系，物理采样把这些顶点映射到原曲面。重建返回新模型的候选状态，B 样条拟合返回独立的面片集合。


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
    [[nodiscard]] TriangleMesh sample_reference_mesh(const SurfaceState &p_source,
                                                     const SamplingOptions &p_options, std::span<const Point3> p_initial_nodes, std::size_t p_fixed_count) const;
    [[nodiscard]] TriangleMesh sample_mesh(const SurfaceState &p_source,
                                           const SamplingOptions &p_options, std::span<const Point3> p_initial_nodes, std::size_t p_fixed_count) const;
    [[nodiscard]] SplineFit fit_spline_patches(const SurfaceState &p_source, const FitOptions &p_options) const;
    [[nodiscard]] Reconstruction reconstruct(const SurfaceState &p_source,
                                             const ReconstructionOptions &p_options, std::span<const Index> p_fixed_control_indices) const;

private:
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
    void refine_reference_mesh(const SurfaceState &p_state, const SamplingOptions &p_options,
                                                     TriangleMesh &p_mesh, std::size_t p_fixed) const;
    void adapt_seed_density(const SurfaceState &p_source, TriangleMesh &p_reference_mesh,
                                                  double p_seed_size, std::size_t p_fixed_count) const;
    [[nodiscard]] static std::vector<SmoothingPatch> build_smoothing_patches(std::span<const Point3> p_reference_vertices,
                                                                             const HalfEdgeMesh &p_topology, std::size_t p_fixed_count);
    [[nodiscard]] std::vector<Point3> run_patch_sweep(const SurfaceState &p_source,
                                                      std::span<const SmoothingPatch> p_patches, std::vector<Point3> p_reference_vertices) const;
    [[nodiscard]] std::vector<Point3> smooth_patch(const SurfaceState &p_source, const SmoothingPatch &p_patch,
                                                   std::vector<Point3> p_local_vertices) const;
    [[nodiscard]] std::vector<Point3> fit_control_points(const SurfaceState &p_candidate,
                                                         std::span<const Point3> p_targets, std::span<const Point3> p_fixed_positions, double p_matching_alpha) const;
    [[nodiscard]] std::vector<SplineTile> partition_spline_tiles(const SurfaceState &p_source,
                                                                 const std::optional<AxialChart> &p_chart, const FitOptions &p_options) const;
    [[nodiscard]] SplineFit fit_spline_tiles(const SurfaceState &p_source, std::vector<SplineTile> p_tiles,
                                             const std::optional<AxialChart> &p_chart, const FitOptions &p_options) const;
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
    [[nodiscard]] static std::vector<Point3> interpolate_grid(std::span<const double> p_u_breaks,
                                                       std::span<const double> p_v_breaks,
                                                       std::vector<Point3> p_samples);
    [[nodiscard]] static PatchEvaluation evaluate_patch(const SplinePatch &p_patch, double p_u_parameter,
                                                 double p_v_parameter);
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

### 公有接口

| 成员函数 | 访问级别 | 用途 |
| --- | --- | --- |
| [`SurfaceReconstructor`](#fn-cpgeo-detail-surfacereconstructor-surfacereconstructor) | 公有（`public`） | 借用构建器和映射器，建立供采样、拟合及重建使用的组件。 |
| [`sample_reference_mesh`](#fn-cpgeo-detail-surfacereconstructor-sample-reference-mesh) | 公有（`public`） | 在参考球上调整种子密度并执行指定轮数的分片平滑。 |
| [`sample_mesh`](#fn-cpgeo-detail-surfacereconstructor-sample-mesh) | 公有（`public`） | 把参考采样网格映射到物理空间。 |
| [`reconstruct`](#fn-cpgeo-detail-surfacereconstructor-reconstruct) | 公有（`public`） | 从原曲面构建候选状态，精确保留指定控制点的物理位置，供主类提交。 |
| [`fit_spline_patches`](#fn-cpgeo-detail-surfacereconstructor-fit-spline-patches) | 公有（`public`） | 在指定的采样位置公差内，以双三次 B 样条面片逼近曲面。 |

#### 构造与借用关系

<a id="fn-cpgeo-detail-surfacereconstructor-surfacereconstructor"></a>

##### `SurfaceReconstructor`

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

#### 采样与分片平滑

有序种子的球面连接关系由 [`utils::triangulate_unit_sphere`](#fn-cpgeo-utils-triangulate-unit-sphere) 生成。采样器按物理边长调整种子密度，并在密度调整和分片平滑中保留固定种子的坐标和索引。每轮平滑开始时，把重叠三角面的体积额度分给涉及它的分片。独立分片可以并行，存在读写冲突的分片按序提交。所有分片提交后再翻边，进入下一轮。整轮 5% 的体积约束按轮次入口的参考球连接关系计算。

<a id="fn-cpgeo-detail-surfacereconstructor-sample-reference-mesh"></a>

##### `sample_reference_mesh`

```cpp
[[nodiscard]] TriangleMesh sample_reference_mesh(const SurfaceState &p_source,
                                                 const SamplingOptions &p_options, std::span<const Point3> p_initial_nodes, std::size_t p_fixed_count) const;
```

**功能**　在参考球上调整种子密度并执行指定轮数的分片平滑。

**所属类**　`cpgeo::detail::SurfaceReconstructor`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceState &` | 提供本次操作所需几何和映射的原曲面。 |
| `p_options` | 输入 | `const SamplingOptions &` | 物理目标边长与分片平滑轮数。 |
| `p_initial_nodes` | 输入 | `std::span<const Point3>` | 单位参考球上的有序种子。空视图表示采用曲面当前参考节点。 |
| `p_fixed_count` | 输入 | `std::size_t` | 种子序列中需要保留参考坐标和索引的前缀长度。 |

**返回值**　`TriangleMesh`。拥有顶点和连接关系的参考球网格。前 `p_fixed_count` 个种子保留原坐标和索引。

<a id="fn-cpgeo-detail-surfacereconstructor-sample-mesh"></a>

##### `sample_mesh`

```cpp
[[nodiscard]] TriangleMesh sample_mesh(const SurfaceState &p_source,
                                       const SamplingOptions &p_options, std::span<const Point3> p_initial_nodes, std::size_t p_fixed_count) const;
```

**功能**　把参考采样网格映射到物理空间。

**所属类**　`cpgeo::detail::SurfaceReconstructor`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceState &` | 提供本次操作所需几何和映射的原曲面。 |
| `p_options` | 输入 | `const SamplingOptions &` | 物理目标边长与分片平滑轮数。 |
| `p_initial_nodes` | 输入 | `std::span<const Point3>` | 单位参考球上的有序种子。空视图表示采用曲面当前参考节点。 |
| `p_fixed_count` | 输入 | `std::size_t` | 种子序列中需要保留参考坐标和索引的前缀长度。 |

**返回值**　`TriangleMesh`。物理采样网格，相同输入产生与 `sample_reference_mesh` 相同的顶点顺序和连接关系。

#### 控制网格重建

[Reconstruction](#type-detail-reconstruction)

<a id="fn-cpgeo-detail-surfacereconstructor-reconstruct"></a>

##### `reconstruct`

```cpp
[[nodiscard]] Reconstruction reconstruct(const SurfaceState &p_source,
                                         const ReconstructionOptions &p_options, std::span<const Index> p_fixed_control_indices) const;
```

**功能**　从原曲面构建候选状态，精确保留指定控制点的物理位置，供主类提交。

候选状态由 [`Surface::reconstruct()`](#fn-cpgeo-surface-reconstruct) 提交到曲面实例。

**所属类**　`cpgeo::detail::SurfaceReconstructor`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceState &` | 提供本次操作所需几何和映射的原曲面。 |
| `p_options` | 输入 | `const ReconstructionOptions &` | 采样选项、物理控制点拟合开关及正则化权重。 |
| `p_fixed_control_indices` | 输入 | `std::span<const Index>` | 原控制网格中需要精确保留物理位置的控制点索引，顺序决定返回索引的顺序。 |

**返回值**　`Reconstruction`。候选状态和按输入顺序排列的固定控制点新索引。

#### B 样条面片拟合

<a id="fn-cpgeo-detail-surfacereconstructor-fit-spline-patches"></a>

##### `fit_spline_patches`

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

### 私有函数

| 成员函数 | 访问级别 | 用途 |
| --- | --- | --- |
| [`adapt_seed_density`](#fn-cpgeo-detail-surfacereconstructor-adapt-seed-density) | 私有（`private`） | 根据物理边长分裂长边、收缩短边，同时保留固定种子前缀。 |
| [`build_smoothing_patches`](#fn-cpgeo-detail-surfacereconstructor-build-smoothing-patches) | 私有（`private`），静态（`static`） | 建立重叠分片。 |
| [`run_patch_sweep`](#fn-cpgeo-detail-surfacereconstructor-run-patch-sweep) | 私有（`private`） | 在翻边前执行一轮平滑。 |
| [`smooth_patch`](#fn-cpgeo-detail-surfacereconstructor-smooth-patch) | 私有（`private`） | 在分片自身的投影图中，用带回溯的牛顿迭代优化活动顶点。 |
| [`fit_control_points`](#fn-cpgeo-detail-surfacereconstructor-fit-control-points) | 私有（`private`） | 在候选基函数上进行正则化最小二乘拟合，并精确保持固定控制点位置。 |
| [`partition_spline_tiles`](#fn-cpgeo-detail-surfacereconstructor-partition-spline-tiles) | 私有（`private`） | 按每片目标控制节点数对参考域进行分片。 |
| [`fit_spline_tiles`](#fn-cpgeo-detail-surfacereconstructor-fit-spline-tiles) | 私有（`private`） | 拟合带公共边界曲线的相邻面片，并在规定分段上限内细化。 |

#### 采样与分片平滑

<a id="fn-cpgeo-detail-surfacereconstructor-adapt-seed-density"></a>

##### `refine_reference_mesh`

```cpp
void refine_reference_mesh(const SurfaceState &p_state, const SamplingOptions &p_options,
                           TriangleMesh &p_mesh, std::size_t p_fixed) const;
```

**功能**　按物理边长调整参考网格密度，依次完成分片调和优化与整体翻边。全部阶段原地复用候选坐标和半边拓扑。

**访问级别**　`SurfaceReconstructor` 的私有成员函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_state` | 输入 | `const SurfaceState &` | 物理曲面求值的源状态。 |
| `p_options` | 输入 | `const SamplingOptions &` | 目标间距与分片优化轮数。 |
| `p_mesh` | 输入/输出 | `TriangleMesh &` | 原地编辑的参考球坐标和半边拓扑。 |
| `p_fixed` | 输入 | `std::size_t` | 保留原坐标的固定点前缀长度。 |

**返回值**　`void`，结果保存在借用的网格对象中。

##### `adapt_seed_density`

```cpp
void adapt_seed_density(const SurfaceState &p_source, TriangleMesh &p_reference_mesh,
                                                      double p_seed_size, std::size_t p_fixed_count) const;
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

**返回值**　`void`。更新写入借用的网格对象。

[SmoothingPatch](#type-detail-surfacereconstructor-smoothingpatch)

<a id="fn-cpgeo-detail-surfacereconstructor-build-smoothing-patches"></a>

##### `build_smoothing_patches`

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

##### `run_patch_sweep`

```cpp
[[nodiscard]] std::vector<Point3> run_patch_sweep(const SurfaceState &p_source,
                                                  std::span<const SmoothingPatch> p_patches, std::vector<Point3> p_reference_vertices) const;
```

**功能**　在翻边前执行一轮平滑。独立片共享线程预算，冲突片按序提交。以轮次入口的连接关系计量参考网格体积相对变化，整轮上限为 5%。

**所属类**　`cpgeo::detail::SurfaceReconstructor`。

**访问级别**　私有（`private`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceState &` | 提供本次操作所需几何和映射的原曲面。 |
| `p_patches` | 输入 | `std::span<const SmoothingPatch>` | 按提交顺序排列的平滑分片，包含读写邻域及体积额度。 |
| `p_reference_vertices` | 输入 | `std::vector<Point3>` | 轮次入口处按网格顶点索引排列的单位球坐标。 |

**返回值**　`std::vector<Point3>`。按原网格顶点顺序排列的一轮更新结果。

<a id="fn-cpgeo-detail-surfacereconstructor-choose-patch-frame"></a>

##### `choose_patch_frame`

```cpp
[[nodiscard]] static SphereFrame choose_patch_frame(std::span<const Point3> p_movable_vertices);
```

**功能**　为分片选择局部球极投影标架。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_movable_vertices` | 输入 | `std::span<const Point3>` | 参与局部优化的参考球顶点。 |

**返回值**　`SphereFrame`。正交标架，极点选在远离活动顶点的位置。

##### `normalize_chart_axis`

```cpp
[[nodiscard]] static Point3 normalize_chart_axis(Point3 p_direction);
```

**功能**　采用三维欧氏范数归一化分片球极图坐标轴。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_direction` | 输入 | `Point3` | 按值传入的非零参考空间方向。 |

**返回值**　`Point3`，单位坐标轴。

<a id="fn-cpgeo-detail-surfacereconstructor-smooth-patch"></a>

##### `smooth_patch`

```cpp
[[nodiscard]] std::vector<Point3> smooth_patch(const SurfaceState &p_source, const SmoothingPatch &p_patch,
                                               std::vector<Point3> p_local_vertices) const;
```

**功能**　在分片自身的投影图中，用带回溯的牛顿迭代优化活动顶点。

**所属类**　`cpgeo::detail::SurfaceReconstructor`。

**访问级别**　私有（`private`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceState &` | 提供本次操作所需几何和映射的原曲面。 |
| `p_patch` | 输入 | `const SmoothingPatch &` | 本片的活动种子、固定邻域、关联边与面以及体积额度。 |
| `p_local_vertices` | 输入 | `std::vector<Point3>` | 按分片局部顺序排列的单位球顶点，可移动顶点位于前缀。 |

**返回值**　`std::vector<Point3>`。按局部顺序排列的可移动顶点坐标，供调度器提交。

#### 控制网格重建

<a id="fn-cpgeo-detail-surfacereconstructor-fit-control-points"></a>

##### `fit_control_points`

```cpp
[[nodiscard]] std::vector<Point3> fit_control_points(const SurfaceState &p_candidate,
                                                     std::span<const Point3> p_targets, std::span<const Point3> p_fixed_positions, double p_matching_alpha) const;
```

**功能**　在候选基函数上进行正则化最小二乘拟合，并精确保持固定控制点位置。

**所属类**　`cpgeo::detail::SurfaceReconstructor`。

**访问级别**　私有（`private`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_candidate` | 输入 | `const SurfaceState &` | 提供拟合基函数的候选曲面状态。 |
| `p_targets` | 输入 | `std::span<const Point3>` | 按拟合方程的行序排列的原曲面物理目标位置。 |
| `p_fixed_positions` | 输入 | `std::span<const Point3>` | 候选网格前缀控制点的精确物理坐标。 |
| `p_matching_alpha` | 输入 | `double` | 非负正则化权重。0 表示普通最小二乘。 |

**返回值**　`std::vector<Point3>`。按候选网格索引排列的物理控制点，前缀取 `p_fixed_positions` 的值。

#### B 样条面片拟合

<a id="fn-cpgeo-detail-surfacereconstructor-partition-spline-tiles"></a>

##### `partition_spline_tiles`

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

##### `fit_spline_tiles`

```cpp
[[nodiscard]] SplineFit fit_spline_tiles(const SurfaceState &p_source, std::vector<SplineTile> p_tiles,
                                         const std::optional<AxialChart> &p_chart, const FitOptions &p_options) const;
```

**功能**　拟合带公共边界曲线的相邻面片，并在规定分段上限内细化。

**所属类**　`cpgeo::detail::SurfaceReconstructor`。

**访问级别**　私有（`private`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceState &` | 提供本次操作所需几何和映射的原曲面。 |
| `p_tiles` | 输入 | `std::vector<SplineTile>` | 待拟合参数子区及各自的范围和参考节点。 |
| `p_chart` | 输入 | `const std::optional<AxialChart> &` | 轴向参数图，空值选择标准立方体球面参数图。 |
| `p_options` | 输入 | `const FitOptions &` | 位置公差、单轴分段上限与每片目标节点数。 |

**返回值**　`SplineFit`。双三次面片及独立验证采样点上的误差。

#### 样条参数域与配点辅助函数

##### `select_axial_chart`

```cpp
[[nodiscard]] static std::optional<AxialChart> select_axial_chart(const SurfaceSnapshot &p_geometry);
```

**功能**　根据参考节点二阶矩和两极支撑半径，选择适合节点分布的轴向参数图。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_geometry` | 输入 | `const SurfaceSnapshot &` | 参考节点及其支撑半径。 |

**返回值**　`std::optional<AxialChart>`，轴向参数图或标准立方体球面图标记。

##### `to_cube`

```cpp
[[nodiscard]] static Point3 to_cube(const Point3 &p_reference_point, const std::optional<AxialChart> &p_chart);
```

**功能**　将参考球方向转换为拟合所用的立方体表面坐标。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_reference_point` | 输入 | `const Point3 &` | 世界坐标系中的单位参考球方向。 |
| `p_chart` | 输入 | `const std::optional<AxialChart> &` | 轴向参数图；空值选择标准立方体球面参数图。 |

**返回值**　`Point3`，位于 `[-1,1]³` 边界上的坐标。

##### `from_cube`

```cpp
[[nodiscard]] static Point3 from_cube(const Point3 &p_cube, const std::optional<AxialChart> &p_chart);
```

**功能**　将立方体表面坐标转换为参考球方向。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_cube` | 输入 | `const Point3 &` | 位于 `[-1,1]³` 边界上的坐标。 |
| `p_chart` | 输入 | `const std::optional<AxialChart> &` | 轴向参数图；空值选择标准立方体球面参数图。 |

**返回值**　`Point3`，参考球上的单位向量。

##### `face_axes`

```cpp
[[nodiscard]] static std::array<int, 2> face_axes(Index p_face);
```

**功能**　确定根面的两个面内坐标轴及其正向顺序。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_face` | 输入 | `Index` | 按 +X、−X、+Y、−Y、+Z、−Z 排列的根面编号。 |

**返回值**　`std::array<int,2>`，递增 U、V 对应的坐标轴编号。

##### `cube_site`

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

##### `spline_sites`

```cpp
[[nodiscard]] static std::vector<double> spline_sites(std::span<const double> p_breaks);
```

**功能**　计算夹持三次 B 样条的 Greville 配点。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_breaks` | 输入 | `std::span<const double>` | 单参数轴的有序互异节点，包含区间首尾值。 |

**返回值**　`std::vector<double>`，每个控制点对应一个配点参数。

##### `interpolate_grid`

```cpp
[[nodiscard]] static std::vector<Point3> interpolate_grid(std::span<const double> p_u_breaks,
                                                   std::span<const double> p_v_breaks,
                                                   std::vector<Point3> p_samples);
```

**功能**　沿两个参数方向求解配点方程，生成双三次控制点阵。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_u_breaks` | 输入 | `std::span<const double>` | U 轴归一化互异节点。 |
| `p_v_breaks` | 输入 | `std::span<const double>` | V 轴归一化互异节点。 |
| `p_samples` | 输入 | `std::vector<Point3>` | 按值转移的物理采样网格，V 下标变化最快。 |

**返回值**　`std::vector<Point3>`，按采样点阵顺序排列的样条控制点。

##### `evaluate_patch`

```cpp
[[nodiscard]] static PatchEvaluation evaluate_patch(const SplinePatch &p_patch, double p_u_parameter,
                                             double p_v_parameter);
```

**功能**　在面片局部参数中计算位置与两个一阶切向量。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_patch` | 输入 | `const SplinePatch &` | 拟合面片及其两轴节点。 |
| `p_u_parameter` | 输入 | `double` | 局部 U 参数。 |
| `p_v_parameter` | 输入 | `double` | 局部 V 参数。 |

**返回值**　`PatchEvaluation`，位置、U 切向量和 V 切向量。

##### `spline_dot_product`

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

##### `normalize_spline_direction`

```cpp
[[nodiscard]] static Point3 normalize_spline_direction(Point3 p_direction);
```

**功能**　按轴向样条参数图的范数计算顺序归一化方向。

**访问级别**　`SurfaceReconstructor` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_direction` | 输入 | `Point3` | 按值传入的非零参考空间方向。 |

**返回值**　`Point3`，归一化方向。

##### `spline_knot`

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

##### `evaluate_cubic_basis`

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

##### `solve_spline_axis`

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

##### `split_strip`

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

<a id="type-detail-reconstruction"></a>

### `detail::Reconstruction`

[头文件](../src/cpp/include/types/reconstruction.h)

```cpp
struct Reconstruction
{
    SurfaceState m_candidate;
    std::vector<Index> m_new_fixed_control_indices;
};
```

**功能**　用于提交的候选状态及固定控制点的新索引。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_candidate` | `SurfaceState` | 重建得到的候选状态。 |
| `m_new_fixed_control_indices` | `std::vector<Index>` | 各固定控制点在候选网格中的索引，顺序与输入一致。 |

<a id="type-detail-surfacereconstructor-smoothingpatch"></a>

### 私有类型

#### `SurfaceReconstructor::SmoothingPatch`

[头文件](../src/cpp/include/detail/surface_reconstructor.h)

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

#### `SurfaceReconstructor::SplineTile`

[头文件](../src/cpp/include/detail/surface_reconstructor.h)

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

#### `SurfaceReconstructor::CubicBasis`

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

#### `SurfaceReconstructor::PatchEvaluation`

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


<a id="section-symmetry"></a>

<a id="type-detail-surfacesymmetry"></a>

## `SurfaceSymmetry` · 对称处理

[头文件](../src/cpp/include/detail/surface_symmetry.h) · [实现](../src/cpp/src/detail/surface_symmetry.cpp)

<a id="symmetry-public"></a>

### 公有接口

#### `build_group`

```cpp
[[nodiscard]] SymmetricMesh build_group(const SurfaceSnapshot &p_source, const SymmetryGroup &p_options) const;
```

**功能**　对镜面、旋转和组合生成元求有限闭包。保留主区域的原控制点和完整三角形，按群元素复制。镜面两侧用三角带连接对应边，周期边界用有序边界链缝合，交汇处使用已有边界点封口。创建副本顶点的同时写入主点、目标点和变换编号。最终按固定前缀排列顶点，同步重编号三角面和对应三元组。输入固定点按 X 坐标排序，通过范围查找和三维距离核对验证固定轨道。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceSnapshot &` | 原物理曲面。 |
| `p_options` | 输入 | `const SymmetryGroup &` | 生成元、主区域和固定点选项。 |

**返回值**　`SymmetricMesh`，包含成果网格和共享变换表。

<a id="symmetry-private"></a>

### 私有函数

#### `planar_features`（私有静态函数）

```cpp
[[nodiscard]] static std::vector<PlanarSeamFeature> planar_features(const TriangleMesh &p_mesh);
```

**功能**　从源面中提取至少四个三角面共同支撑的物理平面，供共面交口连接使用。

**访问级别**　`SurfaceSymmetry` 的私有（`private`）静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `const TriangleMesh &` | 只读借用物理控制点及当前已有三角面。 |

**返回值**　`std::vector<PlanarSeamFeature>`，单位法向及平面偏移。

#### `seam_conflict`（私有静态函数）

```cpp
[[nodiscard]] static SeamConflict seam_conflict(const TriangleMesh &p_mesh, std::span<const Triangle> p_triangles);
```

**功能**　定位候选片内首对相交三角面，并检查共享控制点的相交情况。

**访问级别**　`SurfaceSymmetry` 的私有（`private`）静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `const TriangleMesh &` | 只读借用物理控制点及当前已有三角面。 |
| `p_triangles` | 输入 | `std::span<const Triangle>` | 待检查的候选三角面，采用网格控制点编号。 |

**返回值**　`SeamConflict`，冲突面的局部编号；通过检查的结果包含两个无效编号。

#### `stitching_context`（私有静态函数）

```cpp
[[nodiscard]] static StitchingContext stitching_context(const TriangleMesh &p_mesh, std::span<const Index> p_first,
                                           std::span<const Index> p_second = {}, std::span<const Index> p_excluded_faces = {});
```

**功能**　按接缝边界的包围区域整理已有面的关联和碰撞范围，供同一局部求解复用。

**访问级别**　`SurfaceSymmetry` 的私有（`private`）静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `const TriangleMesh &` | 只读借用物理控制点及当前已有三角面。 |
| `p_first` | 输入 | `std::span<const Index>` | 第一个面或第一侧有序边界，具体类型与函数声明一致。 |
| `p_second` | 输入 | `std::span<const Index>` | 第二个面或第二侧有序边界；接缝上下文的空边界表示单侧输入。 |
| `p_excluded_faces` | 输入 | `std::span<const Index>` | 当前局部替换区的面编号，几何评分跳过这些原面；原网格通过引用复用。 |

**返回值**　`StitchingContext`，边关联、候选源面编号及对应包围盒。

#### `boundary_compatible`（私有静态函数）

```cpp
[[nodiscard]] static bool boundary_compatible(const TriangleMesh &p_mesh, const StitchingContext &p_context,
                         const Triangle &p_triangle, const StitchingLimits &p_limits);
```

**功能**　检查候选三角面的正面积、已有边关联、绕序和局部几何相交。

**访问级别**　`SurfaceSymmetry` 的私有（`private`）静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `const TriangleMesh &` | 只读借用物理控制点及当前已有三角面。 |
| `p_context` | 输入 | `const StitchingContext &` | 本次局部求解复用的边关联及相邻面范围。 |
| `p_triangle` | 输入 | `const Triangle &` | 采用最终物理绕序的候选三角面。 |
| `p_limits` | 输入 | `const StitchingLimits &` | 最小角、相邻法向及支撑平面的软目标。 |

**返回值**　`bool`，候选面连接的可行标记。

#### `normal_transition_cost`（私有静态函数）

```cpp
[[nodiscard]] static double normal_transition_cost(const TriangleMesh &p_mesh, const Triangle &p_first,
                              const Triangle &p_second, const StitchingLimits &p_limits);
```

**功能**　调用 `utils::normal_difference_cost`，计算相邻单位法向差及目标夹角超限的连续软代价。

**访问级别**　`SurfaceSymmetry` 的私有（`private`）静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `const TriangleMesh &` | 只读借用物理控制点及当前已有三角面。 |
| `p_first` | 输入 | `const Triangle &` | 第一个面或第一侧有序边界，具体类型与函数声明一致。 |
| `p_second` | 输入 | `const Triangle &` | 第二个面或第二侧有序边界；接缝上下文的空边界表示单侧输入。 |
| `p_limits` | 输入 | `const StitchingLimits &` | 最小角、相邻法向及支撑平面的软目标。 |

**返回值**　`double`，相邻面法向的软代价。

#### `candidate_cost`（私有静态函数）

```cpp
[[nodiscard]] static double candidate_cost(const TriangleMesh &p_mesh, const StitchingContext &p_context,
                      const Triangle &p_triangle, const StitchingLimits &p_limits);
```

**功能**　累加 `utils::triangle_quality_cost` 和候选面与已有相邻面之间的 `utils::normal_difference_cost`，作为统一目标的单面贡献。

**访问级别**　`SurfaceSymmetry` 的私有（`private`）静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `const TriangleMesh &` | 只读借用物理控制点及当前已有三角面。 |
| `p_context` | 输入 | `const StitchingContext &` | 本次局部求解复用的边关联及相邻面范围。 |
| `p_triangle` | 输入 | `const Triangle &` | 采用最终物理绕序的候选三角面。 |
| `p_limits` | 输入 | `const StitchingLimits &` | 最小角、相邻法向及支撑平面的软目标。 |

**返回值**　`double`，正面积候选面的累计代价；退化面对应无穷大。

#### `patch_cost`（私有静态函数）

```cpp
[[nodiscard]] static double patch_cost(const TriangleMesh &p_mesh, const StitchingContext &p_context,
                                        std::span<const Triangle> p_triangles,
                                        const StitchingLimits &p_limits);
```

**功能**　对完整候选片累加统一面代价、与已有边界的法向代价及片内每条共享边的一次法向代价，供接口相位选择和网络优化比较。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `const TriangleMesh &` | 物理控制点及片外已有面。 |
| `p_context` | 输入 | `const StitchingContext &` | 本次候选片的已有边关联。 |
| `p_triangles` | 输入 | `std::span<const Triangle>` | 候选片的完整面集合。 |
| `p_limits` | 输入 | `const StitchingLimits &` | 统一软目标及当前缝合配置。 |

**返回值**　`double`，完整候选片的累计代价。

#### `stitch_strip_path`（私有静态函数）

```cpp
[[nodiscard]] static HalfEdgeMesh stitch_strip_path(std::span<const Index> p_first,
                                                std::span<const Index> p_second, const TriangleMesh &p_mesh,
                                                const bool p_reverse, const StitchingLimits &p_limits);
```

**功能**　采用包含前驱面状态的动态规划搜索条带连接，并检查闭环法向与边关联。

**访问级别**　`SurfaceSymmetry` 的私有（`private`）静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_first` | 输入 | `std::span<const Index>` | 第一个面或第一侧有序边界，具体类型与函数声明一致。 |
| `p_second` | 输入 | `std::span<const Index>` | 第二个面或第二侧有序边界；接缝上下文的空边界表示单侧输入。 |
| `p_mesh` | 输入 | `const TriangleMesh &` | 只读借用物理控制点及当前已有三角面。 |
| `p_reverse` | 输入 | `const bool` | 反射副本的面绕序调整标记。 |
| `p_limits` | 输入 | `const StitchingLimits &` | 最小角、相邻法向及支撑平面的软目标。 |

**返回值**　`HalfEdgeMesh`，条带的三角形连接。

#### `stitch_small_disk`（私有静态函数）

```cpp
[[nodiscard]] static HalfEdgeMesh stitch_small_disk(std::span<const Index> p_loop, const TriangleMesh &p_mesh,
                                                const StitchingLimits &p_limits,
                                                const std::set<Triangle> &p_forbidden_triangles,
                                                const StitchingContext &p_context);
```

**功能**　采用根三角形状态搜索小型圆盘连接，累计形状和相邻面法向代价。

**访问级别**　`SurfaceSymmetry` 的私有（`private`）静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_loop` | 输入 | `std::span<const Index>` | 按源面绕序排列的完整有序边界。 |
| `p_mesh` | 输入 | `const TriangleMesh &` | 只读借用物理控制点及当前已有三角面。 |
| `p_limits` | 输入 | `const StitchingLimits &` | 最小角、相邻法向及支撑平面的软目标。 |
| `p_forbidden_triangles` | 输入 | `const std::set<Triangle> &` | 前序局部冲突排除的规范三角形编号集合。 |
| `p_context` | 输入 | `const StitchingContext &` | 本次局部求解复用的边关联及相邻面范围。 |

**返回值**　`HalfEdgeMesh`，沿原边界反向填补圆盘的三角形。

#### `stitch_complete_loop`（私有静态函数）

```cpp
[[nodiscard]] static HalfEdgeMesh stitch_complete_loop(std::span<const Index> p_loop, const TriangleMesh &p_mesh,
                                                   const StitchingLimits &p_limits);
```

**功能**　对完整接缝边界进行区间动态规划，累加统一面代价及选定子区根面之间的法向代价。

**访问级别**　`SurfaceSymmetry` 的私有（`private`）静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_loop` | 输入 | `std::span<const Index>` | 按源面绕序排列的完整有序边界。 |
| `p_mesh` | 输入 | `const TriangleMesh &` | 只读借用物理控制点及当前已有三角面。 |
| `p_limits` | 输入 | `const StitchingLimits &` | 最小角、相邻法向及支撑平面的软目标。 |

**返回值**　`HalfEdgeMesh`，覆盖完整边界的三角形。

#### `validate_seams`（私有静态函数）

```cpp
static void validate_seams(const TriangleMesh &p_mesh, const std::size_t p_preserved_faces,
                    const StitchingLimits &p_limits);
```

**功能**　验收完成网格的闭合流形、连通性、源面前缀、新增面正面积及几何相交。

**访问级别**　`SurfaceSymmetry` 的私有（`private`）静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `const TriangleMesh &` | 只读借用物理控制点及当前已有三角面。 |
| `p_preserved_faces` | 输入 | `const std::size_t` | 受保护的源面与固定连接前缀长度。 |
| `p_limits` | 输入 | `const StitchingLimits &` | 最小角、相邻法向及支撑平面的软目标。 |

**异常**　`NumericalError` 表示候选连接的拓扑、面积或相交验收失败。

#### `cutting_planes`（私有静态函数）

```cpp
[[nodiscard]] static std::vector<CuttingPlane> cutting_planes(
    std::span<const AffineTransform> p_group, const Point3 &p_center, const Point3 &p_direction);
```

**功能**　根据有限群 `p_group`、公共中心 `p_center` 和主区域内部方向 `p_direction` 构造有向边界平面。返回 `std::vector<CuttingPlane>`，其顺序对应各非恒等群元素。

#### `active_boundaries`（私有静态函数）

```cpp
[[nodiscard]] static std::vector<char> active_boundaries(
    std::span<const CuttingPlane> p_planes, const Point3 &p_direction);
```

**功能**　在 `p_planes` 中识别主区域的实际边界，`p_direction` 为区域内部方向。返回 `std::vector<char>`，逐平面记录其边界标记。

#### `cut_primary_region`（私有静态函数）

```cpp
[[nodiscard]] static CutRegion cut_primary_region(const TriangleMesh &p_mesh,
    std::span<const double> p_clearance, double p_margin, double p_tolerance,
    std::span<const Index> p_fixed_indices);
```

**访问级别**　私有（`private`）。

**功能**　先按主区域半空间标记完整原面，再从保留区域的实际开放边界生长删除条带。距离较近的内部区域保持原面。条带扩展检查剩余顶点扇形、边界接触和固定点支撑，细颈处保留较窄条带。强制切割产生的多接口顶点作为交口保留，最终曲面的顶点扇形由完整接缝恢复。粗网格中的源边保留两侧接口来源，供镜面与旋转连接使用。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `const TriangleMesh &` | 闭合、有向原控制网格。 |
| `p_clearance` | 输入 | `std::span<const double>` | 每个原控制点到主区域边界平面的最小有向距离，正值表示主区域内部。 |
| `p_margin` | 输入 | `double` | 可选边界条带的目标宽度，单位沿用物理网格。 |
| `p_tolerance` | 输入 | `double` | 切缝点的距离判定值。 |
| `p_fixed_indices` | 输入 | `std::span<const Index>` | 原控制点编号，参与条带扩展的保留检查。 |

**返回值**　`CutRegion`，包含完整面标记、使用中的控制点标记和有向边界来源。

#### `parameterize_seam_disk`（私有静态函数）

```cpp
[[nodiscard]] static std::vector<Point2> parameterize_seam_disk(std::span<const Point3> p_vertices,
    std::span<const Index> p_boundary,
    const HalfEdgeMesh &p_reference_topology = {});
```

**访问级别**　私有（`private`）。

**功能**　将普通条带局部片、Y 形交口、十字交口及多接口片作为圆盘参数化。边界按物理弧长分配到凸圆周。参考三角形分别通过共享边中点和重心分解成三个四边形参数块。块之间共用节点编号，公共边界坐标由一次计算确定。内部节点采用正单位弹簧权重，分别求解两个 harmonic 坐标；CG 残差目标为 `1e-12`，求解结束检查四边形的四个角向。重心、边中点和四边形连接仅供函数内部计算及校验。最终三角形采用真实控制点编号，物理坐标沿用输入。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_vertices` | 输入 | `std::span<const Point3>` | 物理控制点坐标，调用期间借用。 |
| `p_boundary` | 输入 | `std::span<const Index>` | 单个圆盘的有序边界控制点，逐点唯一。 |
| `p_reference_topology` | 输入 | `const HalfEdgeMesh &` | 采用局部边界编号的圆盘参考剖分；空值采用有序扇形参考剖分。 |

**返回值**　`std::vector<Point2>`，形状为 `[p_boundary.size(),2]`，按输入边界次序排列的 UV 坐标。

**异常**　`NumericalError` 表示参考圆盘、harmonic 收敛或块方向检查失败。局部优化保留该片入场时的连接，候选构建阶段采用后续区域候选。

#### `extract_patch`

```cpp
[[nodiscard]] SymmetryPatch extract_patch(const SurfaceSnapshot &p_source,
    std::span<const AffineTransform> p_group, const Point3 &p_center, const Point3 &p_direction,
    double p_spacing, double p_margin, std::span<const Index> p_fixed_indices) const;
```

**功能**　调用私有函数 `cut_primary_region` 进行面区域切割，保护内部小区域和细颈。按原舍弃面的来源标记接口所属的相邻群元素，保留多通路交口；同一条粗网格边的两侧接口采用各自的群标签。根据实际使用的面和接口整理控制点编号。

| 参数 | C++ 类型 | 说明 |
| --- | --- | --- |
| `p_source` | `const SurfaceSnapshot &` | 原曲面物理控制网格。 |
| `p_group` | `std::span<const AffineTransform>` | 有限群变换，恒等变换位于首项。 |
| `p_center` | `const Point3 &` | 群的公共中心。 |
| `p_direction` | `const Point3 &` | 主区域的内部方向。 |
| `p_spacing` | `double` | 标称物理点间距。 |
| `p_margin` | `double` | 边界条带的目标宽度，局部拓扑保护决定实际宽度。 |
| `p_fixed_indices` | `std::span<const Index>` | 原网格的固定点编号，缝外固定点参与保留。 |

**返回值**　`SymmetryPatch`，包含原控制点、完整原三角形、源编号及开放边界信息。

#### `minimum_assignment`（私有静态函数）

```cpp
[[nodiscard]] static std::vector<Index> minimum_assignment(
    std::span<const double> p_costs, std::size_t p_count);
```

**访问级别**　私有（`private`）。

**功能**　采用增广路和行列势求解最小费用一一匹配，统一确定多条接缝通路的对应伙伴。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_costs` | 输入 | `std::span<const double>` | 按行存储的方阵 `[p_count,p_count]`，无穷大表示禁用的配对。 |
| `p_count` | 输入 | `std::size_t` | 两侧接口数量。 |

**返回值**　`std::vector<Index>`，第 `i` 项为源接口 `i` 的目标接口编号。计算复杂度为 `O(p_count³)`。缺少完整有限费用匹配时抛出 `NumericalError`。

#### `pair_interfaces`（私有函数）

```cpp
[[nodiscard]] std::vector<SeamInterface> pair_interfaces(const SymmetryPatch &p_patch,
    std::span<const AffineTransform> p_group, const TriangleMesh &p_mesh) const;
```

**功能**　按群乘法确定相邻副本，按逆变换确定目标接口。镜面接口匹配同一条源边界的镜像；旋转接口匹配相邻扇区的逆向边界。180° 旋转采用旋转接口规则。各副本的三角形绕序依据变换行列式调整。多条边界通过最小费用一一匹配确定伙伴。闭环采用物理位置采样排序，每对接口保留最多三个相位；镜面同源闭环直接使用控制点对应相位。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_patch` | 输入 | `const SymmetryPatch &` | 主区域完整面、边界链及相邻群元素。 |
| `p_group` | 输入 | `std::span<const AffineTransform>` | 有限群变换，恒等变换位于首项。 |
| `p_mesh` | 输入 | `const TriangleMesh &` | 副本原面、固定连接和已建立的共面交口。 |

**返回值**　`std::vector<SeamInterface>`，每项表示唯一的一对接口及其有序相位候选。

#### `stitch_disk_candidate`（私有静态函数）

```cpp
[[nodiscard]] static HalfEdgeMesh stitch_disk_candidate(
            std::span<const Index> p_loop, const TriangleMesh &p_mesh, const StitchingLimits &p_limits,
            const HalfEdgeMesh &p_reference_topology = {}, std::span<const Index> p_excluded_faces = {});
```

**功能**　在已验证的圆盘参数图上生成连接。最多 16 个边界点采用根三角形状态；较大圆盘采用区间费用表，合并时计入候选根面与已选子区根面的法向代价。较大圆盘采用保留单一子区方案的近似搜索，完整候选按同一目标评分。候选重复占边或三维相交后，通过规范三角形键排除冲突并局部重求。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_loop` | 输入 | `std::span<const Index>` | 按已有面绕序排列的完整圆盘边界。 |
| `p_mesh` | 输入 | `const TriangleMesh &` | 只读借用现有物理控制点及已建立的连接。 |
| `p_limits` | 输入 | `const StitchingLimits &` | 软角度目标、支撑平面及固定连接选项。 |
| `p_reference_topology` | 输入 | `const HalfEdgeMesh &` | 局部边界编号下的可选圆盘参考连接。 |
| `p_excluded_faces` | 输入 | `std::span<const Index>` | 当前局部替换区的面编号，几何评分跳过这些原面；原网格通过引用复用。 |

**返回值**　`HalfEdgeMesh`，按原边界绕序反向填补圆盘的真实控制点三角形。

#### `stitch_polygon`（私有静态函数）

```cpp
[[nodiscard]] static HalfEdgeMesh stitch_polygon(
            std::span<const Index> p_loop, const TriangleMesh &p_mesh, const StitchingLimits &p_limits,
            const HalfEdgeMesh &p_reference_topology = {}, std::span<const Index> p_excluded_faces = {});
```

**功能**　组织单个圆盘的参数化及连接搜索。各候选沿用相同的最小角、法向和长边软代价。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_loop` | 输入 | `std::span<const Index>` | 按已有面绕序排列的完整圆盘边界。 |
| `p_mesh` | 输入 | `const TriangleMesh &` | 只读借用现有物理控制点及已建立的连接。 |
| `p_limits` | 输入 | `const StitchingLimits &` | 软角度目标、支撑平面及固定连接选项。 |
| `p_reference_topology` | 输入 | `const HalfEdgeMesh &` | 局部边界编号下的可选圆盘参考连接。 |
| `p_excluded_faces` | 输入 | `std::span<const Index>` | 当前局部替换区的面编号，几何评分跳过这些原面；原网格通过引用复用。 |

**返回值**　`HalfEdgeMesh`，通过局部拓扑与三维相交检查的圆盘连接。

#### `stitch_rectangular_blocks`（私有静态函数）

```cpp
[[nodiscard]] static HalfEdgeMesh stitch_rectangular_blocks(std::span<const Index> p_first,
                                                                             std::span<const Index> p_second,
                                                                             const TriangleMesh &p_mesh,
                                                                             const bool p_reverse,
                                                                             const StitchingLimits &p_limits);
```

**功能**　沿两条接口边界建立对应锚点，按小矩形圆盘块依次求解。公共边界复用同一对真实控制点，局部失败处调整块宽。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_first` | 输入 | `std::span<const Index>` | 源侧有序边界。 |
| `p_second` | 输入 | `std::span<const Index>` | 目标侧按反向边界遍历排列的控制点。 |
| `p_mesh` | 输入 | `const TriangleMesh &` | 只读借用现有物理控制点及已建立的连接。 |
| `p_reverse` | 输入 | `const bool` | 反射副本的面绕序调整标记。 |
| `p_limits` | 输入 | `const StitchingLimits &` | 软角度目标、支撑平面及固定连接选项。 |

**返回值**　`HalfEdgeMesh`，覆盖两侧全部边界边的连接。

#### `stitch_strip`（私有静态函数）

```cpp
[[nodiscard]] static HalfEdgeMesh stitch_strip(std::span<const Index> p_first,
                                                                std::span<const Index> p_second,
                                                                const TriangleMesh &p_mesh,
                                                                const bool p_reverse,
                                                                const StitchingLimits &p_limits);
```

**功能**　组织普通条带、矩形分块及完整圆盘候选，共面端部采用区间 DP。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_first` | 输入 | `std::span<const Index>` | 源侧有序边界。 |
| `p_second` | 输入 | `std::span<const Index>` | 目标侧按反向边界遍历排列的控制点。 |
| `p_mesh` | 输入 | `const TriangleMesh &` | 只读借用现有物理控制点及已建立的连接。 |
| `p_reverse` | 输入 | `const bool` | 反射副本的面绕序调整标记。 |
| `p_limits` | 输入 | `const StitchingLimits &` | 软角度目标、支撑平面及固定连接选项。 |

**返回值**　`HalfEdgeMesh`，当前接口的几何可行连接。

#### `close_junctions`（私有静态函数）

```cpp
static void close_junctions(TriangleMesh &p_mesh, const SymmetryPatch &p_patch,
                                                          std::span<const AffineTransform> p_group,
                                                          const StitchingLimits &p_limits);
```

**功能**　在相邻条带建立后提取完整交口边界，统一处理镜面环配对和多接口圆盘填补，并检查闭合关联及球面拓扑的面数关系。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入/输出 | `TriangleMesh &` | 借用并原地更新坐标或半边连接，保留固定点约定。 |
| `p_patch` | 输入 | `const SymmetryPatch &` | 源控制点及接口来源。 |
| `p_group` | 输入 | `std::span<const AffineTransform>` | 恒等变换位于首项的有限群变换表。 |
| `p_limits` | 输入 | `const StitchingLimits &` | 软角度目标、支撑平面及固定连接选项。 |

**返回值**　`void`。更新写入借用的网格对象。

#### `optimize_network`（私有静态函数）

```cpp
static void optimize_network(TriangleMesh &p_mesh,
                                                           const std::size_t p_preserved_faces,
                                                           const StitchingLimits &p_limits);
```

**功能**　采用重叠圆盘片改善交口与相邻条带的共同连接。每片最多八个新增面，完成两轮质量优化，源面前缀及物理控制点保持输入值。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入/输出 | `TriangleMesh &` | 借用并原地更新坐标或半边连接，保留固定点约定。 |
| `p_preserved_faces` | 输入 | `const std::size_t` | 受保护的源面及固定连接前缀长度。 |
| `p_limits` | 输入 | `const StitchingLimits &` | 软角度目标、支撑平面及固定连接选项。 |

**返回值**　`void`。更新写入借用的网格对象。

#### `triangulate_constrained`（私有静态函数）

```cpp
[[nodiscard]] static HalfEdgeMesh triangulate_constrained(
            std::span<const Point2> p_points, std::span<const std::array<Index, 2>> p_segments);
```

**访问级别**　私有（`private`）。

**功能**　先构造平面 Delaunay 剖分，再逐条插入约束边。约束上的中间控制点参与分段；穿越约束的三角形形成局部空腔，空腔两侧分别重剖分。已有约束边继续作为固定连接。方向与相交检查复用 `utils::planar_determinant` 的双精度乘积补偿。返回区域为输入点凸包，具体交口的面选择由接缝组件完成。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_points` | 输入 | `std::span<const Point2>` | 互异、有限的二维控制点，输出沿用输入编号。 |
| `p_segments` | 输入 | `std::span<const std::array<Index,2>>` | 约束线段的两个端点编号。 |

**返回值**　`HalfEdgeMesh`，逆时针三角形。输出采用原控制点；几何相交的约束抛出 `NumericalError`。

#### `complete_planar_junctions`

```cpp
static void complete_planar_junctions(TriangleMesh &p_mesh,
                                                                    const StitchingLimits &p_limits);
```

**功能**　为受支撑平面上的多接口交口建立保留约束边的连接，再将选中的面附接到开放边界。

**访问级别**　`SurfaceSymmetry` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入/输出 | `TriangleMesh &` | 借用并原地更新坐标或半边连接，保留固定点约定。 |
| `p_limits` | 输入 | `const StitchingLimits &` | 源支撑平面及软三角形质量目标。 |

**返回值**　`void`。更新写入借用的网格对象。

#### `copy_and_stitch`

```cpp
[[nodiscard]] SymmetricMesh copy_and_stitch(const SymmetryPatch &p_patch,
    std::span<const AffineTransform> p_group, const StitchingLimits &p_limits) const;
```

**功能**　复制主区域原控制点和完整原面，依据变换行列式设置绕序。对应表在创建副本顶点时写入。共面交口优先使用保留源边的约束剖分建立连接，再由 `pair_interfaces` 统一配对镜面、旋转和组合接口。

接口控制点总数超过 256 的长条带按两侧控制点次序建立对应锚点，优先以六段锚点间隔组成矩形圆盘块，并在局部几何检查失败处调整块宽。每块通过 harmonic 图与区间 DP 求解，公共边界复用同一对真实控制点。条带采用动态规划生成初始网络。开放锯齿区域采用完整圆盘求解，较短的交口接口参与相邻条带建立后的完整交口组装。圆盘经私有函数 `parameterize_seam_disk` 分解为临时共享四边形块，再以真实边界控制点进行区间 DP。最多 16 个边界点的局部片使用根三角形状态，累计物理畸变和内部相邻法向代价。完整网络采用两轮重叠圆盘片优化，每片最多八个新增面，允许连接跨越初始条带与交口的分界。

最小角、相邻法向和长边项采用[统一网格质量标准](#mesh-quality-standard)。候选面代价按面累计，内部相邻法向项按共享边累计一次，已有边界邻面同样参与评分。候选面检查原边关联、绕序、尺度相关正面积和三维相交。局部候选的重复用边与内部相交触发最多八次重求，排除项使用控制点编号的规范三角形键。恢复搜索通过矩形块、完整圆盘等几何候选继续寻找连接，保留同一评分及软目标。最终验收包括闭合流形、连通性及新增面之间和新增面与保留面之间的相交检查。

补缝与网络优化完成后，对完整控制网格调用一次 `utils::optimize_edge_flips`。翻边范围包含主区域内部和接缝，传入补缝使用的同一 `MeshQualityOptions`，比较受影响两面与四周邻面的总代价，迭代至连接稳定或达到 10000 轮上限。控制点坐标和对应表保持输入值，三角形连接由整体翻边更新。

几何候选采用 `0.18、0.09、0、0.36、0.54` 倍间距的条带宽度；相同源控制点集合共用首次求解结果。跨切缝固定连接先参与复用候选，再参与重缝候选，固定坐标由两类候选共同保留。固定前缀和对应表在候选验收后统一重编号。

| 参数 | C++ 类型 | 说明 |
| --- | --- | --- |
| `p_patch` | `const SymmetryPatch &` | 持有原网格连接的主区域。 |
| `p_group` | `std::span<const AffineTransform>` | 各副本的变换，镜像副本调整面绕序。 |
| `p_limits` | `const StitchingLimits &` | 本次缝合的软角度目标、支撑平面和固定连接选项。 |

**返回值**　`SymmetricMesh`，含闭合的候选网格与复制时生成的对应表。

### 私有类型

<a id="type-cuttingplane"></a>

#### `SurfaceSymmetry::CuttingPlane`

[声明](../src/cpp/include/detail/surface_symmetry.h) · [实现](../src/cpp/src/detail/surface_symmetry.cpp)

```cpp
struct CuttingPlane
{
    Point3 m_normal{1., 0., 0.};
    double m_offset = 0.;
    [[nodiscard]] double signed_distance(const Point3 &p_point) const noexcept;
};
```

**访问级别**　`SurfaceSymmetry` 的私有（`private`）内部结构。

**功能**　表示物理空间中的有向切割平面，用于镜面、旋转和组合对称的主区域选取与切缝距离计算。平面方程为 `dot(m_normal, point) = m_offset`，正侧为保留侧。默认值表示通过原点、保留正 X 侧的 YZ 平面。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_normal` | `Point3` | 指向保留侧的单位法向。 |
| `m_offset` | `double` | 沿该法向的有符号物理偏移。反选保留侧时，同时取反法向和偏移。 |

| 公有成员函数 | 输入 | 返回值与功能 |
| --- | --- | --- |
| `signed_distance` | `const Point3 &p_point`，物理点坐标。 | `double`，点到切割平面的有符号距离，保留侧取正。 |

#### `SurfaceSymmetry::StitchingLimits`

[头文件](../src/cpp/include/detail/surface_symmetry.h)

```cpp
struct StitchingLimits
{
    MeshQualityOptions m_quality;
    std::vector<PlanarSeamFeature> m_planar_features;
    bool m_preserve_fixed_connectivity = true;
};
```

**访问级别**　`SurfaceSymmetry` 的私有（`private`）嵌套结构体。

**功能**　持有缝合过程的软质量目标、共面交口支撑平面和固定连接选项。`m_quality` 引用统一最小角、相邻法向和目标边长的软代价参数。`m_planar_features` 用于共面交口的约束剖分；参考约束冲突或支撑区域退化成线段时，空间接缝求解继续承担该区域的连接。`m_preserve_fixed_connectivity` 控制跨切缝固定面连接的复用。

#### `SurfaceSymmetry::StitchingContext`

[头文件](../src/cpp/include/detail/surface_symmetry.h)

```cpp
struct StitchingContext
{
    std::map<std::pair<Index, Index>, std::vector<Index>> m_incident_faces;
    std::vector<Index> m_face_indices;
    std::vector<std::array<double, 6>> m_face_bounds;
};
```

**访问级别**　`SurfaceSymmetry` 的私有（`private`）嵌套结构体。

**功能**　为单个条带或开放边界的动态规划保存局部边关联表及碰撞候选。查询包围盒覆盖两侧全部候选控制点。组件先筛选包围盒相交的已有面，再建立这些面的边关联表；面编号继续采用原网格编号。候选边位于查询包围盒内，其全部已有相邻面参与局部建表，因此保留边关联数、绕序及法向评分。小圆盘 DP 复用调用方准备的同一份上下文。条带候选的几何检查与分值按网格状态懒缓存，在首片状态和局部修复之间复用。缓存生命周期限定于单次、几何及评分参数固定的求解。完整边界的区间 DP 按区间宽度分层，同层各行写入独立费用和分割位置，层间同步后读取较短区间结果。OpenMP 构建按库级线程预算执行大边界并行，小边界和嵌套并行调用采用单线程；每个计算单元保留原分割点遍历顺序。

| 字段 | C++ 类型 | 说明 |
| --- | --- | --- |
| `m_incident_faces` | `std::map<std::pair<Index, Index>, std::vector<Index>>` | 局部已有面的无向边端点编号及原网格相邻面编号。 |
| `m_face_indices` | `std::vector<Index>` | 包围盒与当前缝合区域重叠的已有面编号。 |
| `m_face_bounds` | `std::vector<std::array<double,6>>` | 与候选面编号一一对应的包围盒，每项依次保存最小 X/Y/Z 和最大 X/Y/Z。 |

#### `SurfaceSymmetry::PlanarSeamFeature`

[头文件](../src/cpp/include/detail/surface_symmetry.h)

```cpp
struct PlanarSeamFeature
{
    Point3 m_normal{};
    double m_offset = 0.;
};
```

**访问级别**　`SurfaceSymmetry` 的私有（`private`）嵌套结构体。

**功能**　记录至少四个共面原三角形构成的支撑平面，供交口初始约束剖分使用。

| 字段 | C++ 类型 | 说明 |
| --- | --- | --- |
| `m_normal` | `Point3` | 平面的有向单位法向。 |
| `m_offset` | `double` | 平面方程 `dot(m_normal, point) = m_offset` 的常数项，单位沿用模型。 |

<a id="type-symmetrypatch"></a>

#### `SurfaceSymmetry::SymmetryPatch`

[头文件](../src/cpp/include/detail/surface_symmetry.h)

```cpp
struct SymmetryPatch
{
    TriangleMesh m_mesh;
    std::vector<Index> m_source_indices;
    HalfEdgeMesh m_fixed_topology;
    std::vector<std::array<Index, 3>> m_boundary_edges;
    std::vector<std::array<Index, 2>> m_corner_neighbors;
};
```

**访问级别**　`SurfaceSymmetry` 的私有（`private`）嵌套结构体。

**功能**　持有主区域的原网格拓扑与边界信息。

| 字段 | C++ 类型 | 说明 |
| --- | --- | --- |
| `m_mesh` | `TriangleMesh` | 主区域原控制点和完整原面。 |
| `m_source_indices` | `std::vector<Index>` | 主区域顶点对应的源控制点编号。 |
| `m_fixed_topology` | `HalfEdgeMesh` | 已完整对称的输入固定面跨切缝时优先复用的连接，采用确定的副本编号。 |
| `m_boundary_edges` | `std::vector<std::array<Index,3>>` | 有向边起点、终点、相邻群元素编号。 |
| `m_corner_neighbors` | `std::vector<std::array<Index,2>>` | 原顶点邻域到达切割边界的记录，包含主顶点编号与相邻群元素编号。 |

<a id="type-cutregion"></a>

#### `SurfaceSymmetry::CutRegion`

[头文件](../src/cpp/include/detail/surface_symmetry.h)

```cpp
struct CutRegion
{
    std::vector<char> m_retained_faces;
    std::vector<char> m_retained_vertices;
    std::vector<std::array<Index, 3>> m_boundary_edges;
};
```

**访问级别**　`SurfaceSymmetry` 的私有（`private`）嵌套结构体。

**功能**　保存面区域切割结果。

| 字段 | C++ 类型 | 说明 |
| --- | --- | --- |
| `m_retained_faces` | `std::vector<char>` | 按原三角形顺序记录完整面的保留标记。 |
| `m_retained_vertices` | `std::vector<char>` | 按原控制点顺序记录面和接口使用的顶点。 |
| `m_boundary_edges` | `std::vector<std::array<Index,3>>` | 舍弃面绕序中的边起点、边终点及对角顶点，均采用原编号。 |

<a id="type-seaminterface"></a>

#### `SurfaceSymmetry::SeamInterface`

[头文件](../src/cpp/include/detail/surface_symmetry.h)

```cpp
struct SeamInterface
{
    Index m_source_copy = -1;
    Index m_target_copy = -1;
    Index m_source_neighbor = -1;
    Index m_target_neighbor = -1;
    bool m_reverse_faces = false;
    std::vector<Index> m_first_chain;
    std::vector<std::vector<Index>> m_second_candidates;
};
```

**访问级别**　`SurfaceSymmetry` 的私有（`private`）嵌套结构体。

**功能**　记录有限对称群下成对接缝的有序边界、逆变换标签及相位候选。

| 字段 | C++ 类型 | 说明 |
| --- | --- | --- |
| `m_source_copy`、`m_target_copy` | `Index` | 相邻两片的群元素编号。 |
| `m_source_neighbor`、`m_target_neighbor` | `Index` | 源侧相对变换和目标侧逆变换编号。 |
| `m_reverse_faces` | `bool` | 源副本的反射绕序标记。 |
| `m_first_chain` | `std::vector<Index>` | 第一条有序边界，采用复制后的控制点编号。 |
| `m_second_candidates` | `std::vector<std::vector<Index>>` | 目标边界的有序相位候选，最多三项；闭环重复首点表示闭合。 |

<a id="type-seamconflict"></a>

#### `SurfaceSymmetry::SeamConflict`

[头文件](../src/cpp/include/detail/surface_symmetry.h)

```cpp
struct SeamConflict
{
    Index m_first_face = -1;
    Index m_second_face = -1;
};
```

**访问级别**　`SurfaceSymmetry` 的私有（`private`）嵌套结构体。

**功能**　保存局部候选中重复占边、绕序冲突或三维内部相交的两个面位置。有效候选的两个字段取 `-1`。冲突面按物理代价选择局部排除项，随后重新运行该片的 DP。


<a id="section-search"></a>

## 曲面状态与支撑域索引

<a id="type-detail-surfacestate"></a>

### `detail::SurfaceState`

[头文件](../src/cpp/include/types/surface_state.h)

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

<a id="type-detail-supportindex"></a>

### `SupportIndex` · 支撑域索引

[头文件](../src/cpp/include/detail/support_index.h)

索引由单位球节点和对应的支撑半径构建。它随参考域保存在 `SurfaceState` 中，移动构造和移动赋值转移加速结构的所有权。候选控制点查询只读访问索引。


**成员数据**

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_impl` | `std::unique_ptr<SupportIndexImpl>` | 独占持有私有实现对象。 |

<details>
<summary>完整类声明</summary>

```cpp
class SupportIndex
{
public:
    SupportIndex(std::span<const Point3> p_reference_nodes, std::span<const double> p_thresholds);

    ~SupportIndex();

    SupportIndex(SupportIndex &&p_other) noexcept;

    SupportIndex &operator=(SupportIndex &&p_other) noexcept;

    [[nodiscard]] std::vector<Index> candidates(const Point3 &p_reference_point) const;

private:
    struct SupportCell
    {
        std::size_t m_first_child = 0;
        std::size_t m_begin = 0;
        std::size_t m_end = 0;
    };

    struct SupportIndexImpl
    {
        std::vector<Point3> m_nodes;
        std::vector<double> m_radii;
        std::vector<double> m_squared_radii;
        std::vector<SupportCell> m_cells;
        std::vector<Index> m_leaf_indices;
    };

    std::unique_ptr<SupportIndexImpl> m_impl;
};
```

</details>

<a id="support-index-public"></a>

#### 公有接口

| 成员函数 | 访问级别 | 用途 |
| --- | --- | --- |
| [`SupportIndex`](#fn-cpgeo-detail-supportindex-supportindex) | 公有（`public`） | 根据参考球节点及支撑半径建立独立持有的搜索索引。 |
| [`~SupportIndex`](#fn-cpgeo-detail-supportindex-destruct-supportindex) | 公有（`public`） | 释放索引持有的加速结构。 |
| [`SupportIndex（移动构造）`](#fn-cpgeo-detail-supportindex-supportindex-move) | 公有（`public`） | 从源索引转移加速结构的所有权。 |
| [`operator=`](#fn-cpgeo-detail-supportindex-operator-assign) | 公有（`public`） | 将源索引的加速结构转移给当前索引。 |
| [`candidates`](#fn-cpgeo-detail-supportindex-candidates) | 公有（`public`） | 查询一个单位球点所在区域的候选控制节点。 |

<a id="fn-cpgeo-detail-supportindex-supportindex"></a>

##### `SupportIndex`

```cpp
SupportIndex(std::span<const Point3> p_reference_nodes, std::span<const double> p_thresholds);
```

**功能**　根据参考球节点及支撑半径建立独立持有的搜索索引。

**所属类**　`cpgeo::detail::SupportIndex`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_reference_nodes` | 输入 | `std::span<const Point3>` | 与控制点逐一对应的单位参考球节点。 |
| `p_thresholds` | 输入 | `std::span<const double>` | 按节点排列的支撑半径，采用单位球弦长。 |

**返回值**　构造函数，结果为当前实例。

<a id="fn-cpgeo-detail-supportindex-destruct-supportindex"></a>

##### `~SupportIndex`

```cpp
~SupportIndex();
```

**功能**　释放索引持有的加速结构。

**所属类**　`cpgeo::detail::SupportIndex`。

**访问级别**　公有（`public`）。

**参数**　空参数列表。

**返回值**　析构函数。

<a id="fn-cpgeo-detail-supportindex-supportindex-move"></a>

##### `SupportIndex（移动构造）`

```cpp
SupportIndex(SupportIndex &&p_other) noexcept;
```

**功能**　从源索引转移加速结构的所有权。

**所属类**　`cpgeo::detail::SupportIndex`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_other` | 输入 | `SupportIndex &&` | 提供加速结构的源索引，所有权转入当前实例。 |

**返回值**　移动构造函数，结果为当前实例。

<a id="fn-cpgeo-detail-supportindex-operator-assign"></a>

##### `operator=`

```cpp
SupportIndex &operator=(SupportIndex &&p_other) noexcept;
```

**功能**　将源索引的加速结构转移给当前索引。

**所属类**　`cpgeo::detail::SupportIndex`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_other` | 输入 | `SupportIndex &&` | 提供加速结构的源索引，所有权转入当前实例。 |

**返回值**　`SupportIndex &`。完成所有权转移后的当前索引引用。

<a id="fn-cpgeo-detail-supportindex-candidates"></a>

##### `candidates`

```cpp
[[nodiscard]] std::vector<Index> candidates(const Point3 &p_reference_point) const;
```

**功能**　查询一个单位球点所在区域的候选控制节点。

**所属类**　`cpgeo::detail::SupportIndex`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_reference_point` | 输入 | `const Point3 &` | 单位参考球上的一个查询方向。 |

**返回值**　`std::vector<Index>`。独立持有的候选索引列表，多次并发查询各自拥有结果。

<a id="ref-detail-support-index-impl"></a>

### 私有类型

#### `SupportIndex::SupportIndexImpl`

[头文件](../src/cpp/include/detail/support_index.h)

```cpp
struct SupportIndexImpl
{
    std::vector<Point3> m_nodes;
    std::vector<double> m_radii;
    std::vector<double> m_squared_radii;
    std::vector<SupportCell> m_cells;
    std::vector<Index> m_leaf_indices;
};
```

**访问级别**　`SupportIndex` 的私有（`private`）嵌套结构体。

**功能**　保存一版参考参数化的八叉树。构建时将支撑球登记到与其相交的子块，点查询沿一条路径进入叶块。叶块中的控制点按原编号排列，该顺序用于位置、权重和导数的累加。划分深度和索引复制总量设有上限。

| 字段 | 作用 |
| --- | --- |
| `m_nodes`、`m_radii` | 参考节点及弦长支撑半径，按控制点编号排列。 |
| `m_squared_radii` | 平方距离筛选使用的半径平方。支撑边界附近使用弦长与原半径作严格比较。 |
| `m_cells` | 根块及按八个一组连续存储的子块。 |
| `m_leaf_indices` | 各叶块的候选控制点编号，按块连续存储。 |

<a id="type-detail-supportcell"></a>

#### `SupportIndex::SupportCell`

[头文件](../src/cpp/include/detail/support_index.h)

```cpp
struct SupportCell
{
    std::size_t m_first_child = 0;
    std::size_t m_begin = 0;
    std::size_t m_end = 0;
};
```

**访问级别**　`SupportIndex` 的私有（`private`）嵌套结构体。

**功能**　记录一个八叉树块的子块或叶块索引区间。

| 字段 | 作用 |
| --- | --- |
| `m_first_child` | 分支的第一个子块编号，零表示叶块。 |
| `m_begin`、`m_end` | 叶块在 `m_leaf_indices` 中的半开区间。 |

<a id="section-utils"></a>

## 公共函数

<a id="mesh-quality-standard"></a>

### 统一网格质量标准

[声明](../src/cpp/include/utils/mesh_quality.h) · [实现](../src/cpp/src/utils/mesh_quality.cpp)

翻边、接缝动态规划、接口相位选择和网络局部优化共同最小化 `E = Σ面 C_T + Σ内部共享边 C_N`。已有固定邻面参与边界法向评分。每个面计入一次，每对内部邻面计入一次。

三角面最小角为 θ，软目标为 θ₀，正三角形角度为 π/3。面代价为：

`C_T = (π/(3θ))² + 8[max(0,1−θ/θ₀)]² + 0.5 Σ三条边[max(0,l/(1.5h)−1)]²`。

θ₀ 为 0 时角度目标超限项取 0；h 为 0 时长边项取 0。闭合网格中每条边的两个半份长边贡献合计为一份。最小角增大使基础代价下降，长边代价随相对目标间距连续增长。

相邻单位法向点积为 c，最大夹角软目标的余弦为 c₀。相邻代价为：

`d = max(1e−3, 1+c)，C_N = 1−c + 32[max(0,−c)]²/d + 8[max(0,c₀−c)/d]²`。当相邻法向夹角超过 90° 时，第二项随反折程度连续增加。第三项度量超过用户角度目标的部分。

第一项等于两个单位法向之差的模长平方的一半。有效面的角度目标均作为软偏好，几何有效性由流形、绕序、正面积与相交检查承担。

条带和小圆盘保留前驱面或根面状态；较大圆盘使用合并时的已选子区根面，属于同一目标上的近似搜索。完整候选、接缝网络替换和每次翻边都按上述加法口径比较。不同搜索空间的最优性与评分标准分别说明。

#### `triangle_minimum_angle`

```cpp
[[nodiscard]] double triangle_minimum_angle(std::span<const Point3> p_vertices,
                                            const Triangle &p_triangle);
```

**功能**　通过缩放边向量和 `atan2` 计算物理三角形的最小内角。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_vertices` | 输入 | `std::span<const Point3>` | 按顶点索引排列的物理坐标。 |
| `p_triangle` | 输入 | `const Triangle &` | 三个有效顶点索引。 |

**返回值**　`double`，弧度制最小角；退化面为 0。

#### `triangle_quality_cost`

```cpp
[[nodiscard]] double triangle_quality_cost(std::span<const Point3> p_vertices,
                                           const Triangle &p_triangle,
                                           const MeshQualityOptions &p_options = {});
```

**功能**　计算统一目标的单面代价 C_T。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_vertices` | 输入 | `std::span<const Point3>` | 物理顶点坐标。 |
| `p_triangle` | 输入 | `const Triangle &` | 候选面的三个有效索引。 |
| `p_options` | 输入 | `const MeshQualityOptions &` | 最小角和目标间距等软目标。 |

**返回值**　`double`，最小角、角度目标和长边累计代价；退化面为无穷大。正三角形基础代价为 1。

#### `normal_difference_cost`

```cpp
[[nodiscard]] double normal_difference_cost(std::span<const Point3> p_vertices,
                                            const Triangle &p_first, const Triangle &p_second,
                                            const MeshQualityOptions &p_options = {});
```

**功能**　计算统一目标中一对相邻面的法向代价 C_N。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_vertices` | 输入 | `std::span<const Point3>` | 两面共用的物理顶点坐标。 |
| `p_first` | 输入 | `const Triangle &` | 第一侧有向三角面。 |
| `p_second` | 输入 | `const Triangle &` | 第二侧有向三角面。 |
| `p_options` | 输入 | `const MeshQualityOptions &` | 法向夹角软目标。 |

**返回值**　`double`，法向差与夹角超限累计代价；非退化完全反折面保持有限值，退化面为无穷大。


### 批量求值与参数图微分

[批量执行声明](../src/cpp/include/utils/parallel_rows.h) · [参数图微分声明](../src/cpp/include/utils/chart_derivatives.h)

| 函数 | 输入 | 返回与作用 |
| --- | --- | --- |
| `utils::map_rows(count, compute)` | 行数和按索引求值的函数 | 返回输入行序的独立结果。较大批次按库级线程上限分块，同一行的运算次序固定。 |
| `utils::validate_query(point, order)` | 参考球坐标和最高导数阶 | 校验单位长度、有限性和阶数。参数错误抛出 `std::invalid_argument`。 |
| `utils::chart_first(point, frame)` | 参考球坐标和正交参数图标架 | 返回逆球极投影的雅可比矩阵 `FirstDerivative`。 |
| `utils::chart_second(point, frame, first)` | 同一坐标、标架和雅可比矩阵 | 返回逆球极投影的海森矩阵 `SecondDerivative`，供物理映射和权重应用链式法则。 |

<a id="ref-runtime"></a>

### 库级线程配置

[头文件](../src/cpp/include/runtime.h) · [实现](../src/cpp/src/runtime.cpp)

#### `set_max_threads`

```cpp
void set_max_threads(std::size_t p_max_threads) noexcept;
```

**功能**　设置所有曲面共享的线程上限。每次并行操作在入口读取一次配置，将本次预算分配给子任务。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_max_threads` | 输入 | `std::size_t` | 0 表示运行时默认值，1 表示串行，大于 1 表示单次操作的线程数上限，含调用线程。 |

**返回值**　`void`。

#### `get_max_threads`

```cpp
[[nodiscard]] std::size_t get_max_threads() noexcept;
```

**功能**　读取进程内共享的配置值。

**参数**　空参数列表。

**返回值**　`std::size_t`。初始值为 0。

#### `thread_budget`

```cpp
[[nodiscard]] std::size_t thread_budget() noexcept;
```

**功能**　计算本次并行操作的线程预算。配置为 0 时，OpenMP 构建采用当前运行时的最大线程数，其他构建采用硬件并发数，硬件并发数未知时取 1。

**参数**　空参数列表。

**返回值**　`std::size_t`。可分配给本次操作的线程数，至少为 1。

<a id="section-coordinates"></a>

### 固定 UV 坐标变换

[头文件](../src/cpp/include/utils/surface_functions.h)

<a id="fn-cpgeo-reference-to-uv"></a>

#### `reference_to_uv`

```cpp
[[nodiscard]] std::vector<Point2> reference_to_uv(std::span<const Point3> p_reference_points);
```

**功能**　用 (2x,2y)/(1−z) 将单位球点投影到固定 UV 参数图。

**作用域**　`cpgeo`，命名空间函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_reference_points` | 输入 | `std::span<const Point3>` | 参考球查询点 `[N,3]`，每个点为单位向量。 |

**返回值**　`std::vector<Point2>`。按查询顺序排列的 UV 坐标 `[N,2]`。

**异常**　`std::invalid_argument`。查询批次包含北极。

<a id="fn-cpgeo-uv-to-reference"></a>

#### `uv_to_reference`

```cpp
[[nodiscard]] EvaluationResult uv_to_reference(std::span<const Point2> p_uv_points,
                                               EvaluationOrder p_order = EvaluationOrder::position);
```

**功能**　从固定 UV 参数图提升到参考球，并计算指定阶次的导数。

**作用域**　`cpgeo`，命名空间函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_uv_points` | 输入 | `std::span<const Point2>` | 固定参数图上的查询点 `[N,2]`，分量依次为 u、v。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高导数阶数，返回零阶至该阶的全部结果。 |

**返回值**　`EvaluationResult`。参考球位置及截至指定阶数的导数。省略的导数对应空数组。

<a id="ref-utils-conjugate-gradient"></a>

### 共轭梯度求解

[头文件](../src/cpp/include/utils/conjugate_gradient.h)

<a id="fn-cpgeo-utils-conjugate-gradient"></a>

#### `conjugate_gradient`

```cpp
[[nodiscard]] CgResult conjugate_gradient(CsrMatrixView p_matrix, std::span<const double> p_right_hand_side,
                                          const CgOptions &p_options);
```

**功能**　从零初值用共轭梯度法求解 CSR 方程组 Ax=b。

**作用域**　`cpgeo::utils`，命名空间函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_matrix` | 输入 | `CsrMatrixView` | 对称正定系数方阵的 CSR 视图。 |
| `p_right_hand_side` | 输入 | `std::span<const double>` | 右端向量，每个矩阵行对应一个分量。 |
| `p_options` | 输入 | `const CgOptions &` | 绝对残差容限、曲率阈值和迭代上限。 |

**返回值**　`CgResult`。停止原因及最后一个有限迭代解，到达迭代上限或发生数值中断时仍返回该解。

<a id="ref-utils-sphere-frame"></a>

### 局部球极参数图

[头文件](../src/cpp/include/utils/sphere_frame.h)

<a id="fn-cpgeo-utils-project-to-chart"></a>

#### `project_to_chart`

```cpp
[[nodiscard]] Point2 project_to_chart(const Point3 &p_point, const SphereFrame &p_frame);
```

**功能**　将单位球方向投影到指定的局部球极参数图。

**作用域**　`cpgeo::utils`，命名空间函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_point` | 输入 | `const Point3 &` | 用于局部投影的单位向量，取值范围为投影极点以外的参考球点。 |
| `p_frame` | 输入 | `const SphereFrame &` | 指定切向基和投影极点的局部球极投影标架。 |

**返回值**　`Point2`。沿第一和第二切向基的两个图坐标。

<a id="fn-cpgeo-utils-lift-from-chart"></a>

#### `lift_from_chart`

```cpp
[[nodiscard]] Point3 lift_from_chart(const Point2 &p_chart_coordinates, const SphereFrame &p_frame);
```

**功能**　将局部球极参数图中的点提升到参考球。

**作用域**　`cpgeo::utils`，命名空间函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_chart_coordinates` | 输入 | `const Point2 &` | 给定标架下的一对局部 UV 坐标。 |
| `p_frame` | 输入 | `const SphereFrame &` | 指定切向基和投影极点的局部球极投影标架。 |

**返回值**　`Point3`。参考球坐标系中的单位向量。

<a id="ref-utils-triangulation"></a>

### 三角剖分与翻边

[头文件](../src/cpp/include/utils/triangulation.h)

#### `planar_determinant`

```cpp
[[nodiscard]] double planar_determinant(Point2 p_first_point, Point2 p_second_point,
                                      Point2 p_third_point);
```

**功能**　计算二维三角形的有向面积行列式，供 Delaunay 剖分和对称接缝约束剖分共同使用。坐标差和结果采用 `double`，行列式的两个乘积通过 `std::fma` 补偿乘法舍入误差。

**作用域**　`cpgeo::utils`，命名空间函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_first_point` | 输入 | `Point2` | 三角形第一个二维顶点。 |
| `p_second_point` | 输入 | `Point2` | 三角形第二个二维顶点。 |
| `p_third_point` | 输入 | `Point2` | 三角形第三个二维顶点。 |

**返回值**　`double`，三角形有向面积两倍的双精度近似值；正值表示逆时针，负值表示顺时针，零表示计算结果共线。

<a id="fn-cpgeo-utils-triangulate-delaunay"></a>

#### `triangulate_delaunay`

```cpp
[[nodiscard]] HalfEdgeMesh triangulate_delaunay(std::span<const Point2> p_points);
```

**功能**　对平面点集进行 Delaunay 三角剖分。坐标按最大绝对分量归一化，所有计算采用 `double`。方向判定复用 `planar_determinant`，圆内判定采用 `std::fma` 乘积补偿。圆内行列式的容差取各项绝对值上界之和的 `64 × std::numeric_limits<double>::epsilon()`；容差范围内按共圆处理，将对应三角形纳入本次插入空腔。该规则允许近共圆四边形采用等价对角线。

**作用域**　`cpgeo::utils`，命名空间函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_points` | 输入 | `std::span<const Point2>` | 平面上的顶点序列，输入顺序对应结果的顶点索引。 |

**返回值**　`HalfEdgeMesh`。逆时针有向三角面，索引引用原平面点集。

<a id="fn-cpgeo-utils-triangulate-unit-sphere"></a>

#### `triangulate_unit_sphere`

```cpp
[[nodiscard]] HalfEdgeMesh triangulate_unit_sphere(std::span<const Point3> p_reference_points);
```

**功能**　为给定的互异单位球点建立闭合三角剖分。

**作用域**　`cpgeo::utils`，命名空间函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_reference_points` | 输入 | `std::span<const Point3>` | 待剖分的单位球点集，顺序决定结果使用的顶点索引。 |

**返回值**　`HalfEdgeMesh`。朝向球外的三角面。每个输入点都以原索引出现在剖分中。

<a id="fn-cpgeo-utils-optimize-edge-flips"></a>

#### `optimize_edge_flips`

```cpp
void optimize_edge_flips(std::span<const Point3> p_vertices,
                                                   HalfEdgeMesh &p_topology, std::size_t p_max_iterations,
                                                   std::span<const Point3> p_reference_points = {},
                                                   std::size_t p_fixed_count = 0,
                                                   const MeshQualityOptions &p_quality = {});
```

**功能**　通过翻转内部边降低统一网格质量总代价。每次比较包括替换两面的面代价、两面共享边的法向项、四条周边与固定邻面之间的法向项。下降超过 `1e-10 × max(1, |原代价|)` 时尝试半边翻转。参考球坐标用于校验替换面的参考绕序，半边结构维护流形连接及固定边。

**作用域**　`cpgeo::utils`，命名空间函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_vertices` | 输入 | `std::span<const Point3>` | 计算三角形质量所用的顶点坐标。 |
| `p_topology` | 输入/输出 | `HalfEdgeMesh &` | 原地翻边的半边对象；连接与顶点入口同步更新。 |
| `p_max_iterations` | 输入 | `std::size_t` | 翻边迭代上限。 |
| `p_reference_points` | 输入 | `std::span<const Point3>` | 与物理顶点逐一对应的可选参考球坐标，用于校验新面绕序。 |
| `p_fixed_count` | 输入 | `std::size_t` | 保护固定前缀内部的边。 |
| `p_quality` | 输入 | `const MeshQualityOptions &` | 统一评分所用的软角度及目标间距；默认值为 `MeshQualityOptions{}`。 |

**返回值**　`void`。翻边直接更新借用的半边对象，保留原顶点索引。

## 分片工作线程

### `detail::SerialRegion`

[头文件](../src/cpp/include/detail/serial_region.h)

| 公有成员 | 功能 |
| --- | --- |
| `SerialRegion() noexcept` | 进入当前线程的串行区。分片线程池拥有外层并行额度。 |
| `~SerialRegion()` | 恢复当前线程进入前的并行状态。 |
| `static bool active() noexcept` | 返回当前线程的串行区状态；`thread_budget()` 在区内返回 1。 |

## 对称生成元公共函数

[头文件](../src/cpp/include/utils/symmetry_generators.h) · [实现](../src/cpp/src/utils/symmetry_generators.cpp)

以下函数位于 `cpgeo::utils`，返回行优先 `std::array<double,16>` 齐次变换，平移在第四列，最后一行为 [0,0,0,1]。内核归一化方向，检查有限系数。无效输入抛出 `std::invalid_argument`。

### `symmetry_mirror_axis`

```cpp
[[nodiscard]] std::array<double, 16> symmetry_mirror_axis(std::size_t p_axis, double p_offset);
```

**功能**　生成坐标镜面的齐次反射矩阵。指定轴为镜面法向，X 对应 YZ 平面，Y 对应 XZ 平面，Z 对应 XY 平面。偏置为对应坐标分量的值。

| 参数 | C++ 类型 | 说明 |
| --- | --- | --- |
| `p_axis` | `std::size_t` | 坐标方向编号，X 为 0，Y 为 1，Z 为 2。 |
| `p_offset` | `double` | 平面坐标，单位为模型长度。 |

**返回值**　`std::array<double,16>`，本次生成的齐次变换。

### `symmetry_mirror_plane`

```cpp
[[nodiscard]] std::array<double, 16> symmetry_mirror_plane(const Point3 &p_normal, double p_offset);
```

**功能**　生成任意平面的齐次反射矩阵。平面方程为 dot(unit(normal), position) = offset，输入法向在内核归一化。

| 参数 | C++ 类型 | 说明 |
| --- | --- | --- |
| `p_normal` | `const Point3 &` | 有限、非零的法向 [3]。 |
| `p_offset` | `double` | 沿单位法向从原点量取的有符号距离，单位为模型长度。 |

**返回值**　`std::array<double,16>`，本次生成的齐次变换。

### `symmetry_rotation_axis`

```cpp
[[nodiscard]] std::array<double, 16> symmetry_rotation_axis(std::size_t p_axis, const Point3 &p_point,
                                                              std::size_t p_periods);
```

**功能**　生成绕坐标轴方向旋转的一个周期。转角为 2π / p_periods，正向采用右手定则。轴上一点决定轴的位置。

| 参数 | C++ 类型 | 说明 |
| --- | --- | --- |
| `p_axis` | `std::size_t` | 坐标方向编号，X 为 0，Y 为 1，Z 为 2。 |
| `p_point` | `const Point3 &` | 旋转轴上一点的物理坐标，原点为 Point3{}。 |
| `p_periods` | `std::size_t` | 整周等分数，至少为 2。 |

**返回值**　`std::array<double,16>`，本次生成的齐次变换。

### `symmetry_rotation`

```cpp
[[nodiscard]] std::array<double, 16> symmetry_rotation(const Point3 &p_direction, const Point3 &p_point,
                                                         std::size_t p_periods);
```

**功能**　生成绕任意物理轴旋转的一个周期。轴由方向和轴上一点确定，转角为 2π / p_periods，方向采用右手定则。

| 参数 | C++ 类型 | 说明 |
| --- | --- | --- |
| `p_direction` | `const Point3 &` | 有限、非零的轴方向 [3]，内核自动归一化。 |
| `p_point` | `const Point3 &` | 旋转轴上一点的物理坐标，原点为 Point3{}。 |
| `p_periods` | `std::size_t` | 整周等分数，至少为 2。 |

**返回值**　`std::array<double,16>`，本次生成的齐次变换。
