# CPGEO C++ 内核参考

本手册按类型列出 C++ 内核的声明、成员和参数约定。所有结构体位于 `include/types/`，用于承载数据及简单查询。构建、映射、重建及对称操作由类负责。各内核头文件在 `src/cpp/src/` 下都有相同相对路径和基本文件名的翻译单元。公开 C 接口见 [C API 参考](api.md)。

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
    - [公有接口](#symmetry-map-public)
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
| [`SurfaceBuilder`](#section-builder) | [`DiskCut`](#type-detail-surfacebuilder-diskcut) |
| [`SurfaceMapper`](#section-mapper) | [`EvaluationOrder`](#type-evaluationorder) |
| [`SurfaceReconstructor`](#section-reconstructor) | [`Reconstruction`](#type-detail-reconstruction)、[`SmoothingPatch`](#type-detail-surfacereconstructor-smoothingpatch)、[`SplineTile`](#type-detail-surfacereconstructor-splinetile) |
| [`SurfaceSymmetry`](#section-symmetry) | [`MirrorHalf`](#type-detail-surfacesymmetry-mirrorhalf)、[`RotationSector`](#type-detail-surfacesymmetry-rotationsector) |
| [`SupportIndex`](#type-detail-supportindex) | [`SupportIndexImpl`](#ref-detail-support-index-impl)、[`SupportCell`](#type-detail-supportcell)、[`SurfaceState`](#type-detail-surfacestate) |

<a id="types"></a>

## 公共数据类型

| 类别 | 类型 |
| --- | --- |
| 坐标与网格 | [坐标、索引与导数别名](#ref-types-coordinates)、[`TriangleMesh`](#type-trianglemesh)、[`MeshView`](#type-meshview)、[`SphereFrame`](#type-utils-sphereframe) |
| 曲面构建与求值 | [`SurfaceOptions`](#type-surfaceoptions)、[`SurfaceSnapshot`](#type-surfacesnapshot)、[`EvaluationOrder`](#type-evaluationorder)、[`EvaluationResult`](#type-evaluationresult)、[`BasisValue`](#type-basisvalue) |
| 采样与重建 | [`SamplingOptions`](#type-samplingoptions)、[`ReconstructionOptions`](#type-reconstructionoptions) |
| 镜面与旋转对称 | [`MirrorPlane`](#type-mirrorplane)、[`SymmetryMirrorOptions`](#type-symmetrymirroroptions)、[`SymmetryRotationalOptions`](#type-symmetryrotationaloptions)、[`SymmetryMap`](#type-symmetrymap)、[`SymmetricMesh`](#type-symmetricmesh) |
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
    std::vector<Triangle> m_triangles;
};
```

**功能**　拥有顶点和连接关系的三角网格，可表示物理网格或参考球网格。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_vertices` | `std::vector<Point3>` | 顶点坐标 `[V,3]`。 |
| `m_triangles` | `std::vector<Triangle>` | 三角面顶点索引 `[F,3]`，每项属于 `[0,V)`。 |

<a id="type-meshview"></a>

### `MeshView`

[头文件](../src/cpp/include/types/mesh_view.h)

```cpp
struct MeshView
{
    std::span<const Point3> m_vertices;
    std::span<const Triangle> m_triangles;
};
```

**功能**　借用网格的只读视图，有效期由底层顶点与三角面数组决定。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_vertices` | `std::span<const Point3>` | 顶点坐标 `[V,3]`。 |
| `m_triangles` | `std::span<const Triangle>` | 三角面顶点索引 `[F,3]`，每项属于 `[0,V)`。 |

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

<a id="type-mirrorplane"></a>

### `MirrorPlane`

[头文件](../src/cpp/include/types/mirror_plane.h)

```cpp
enum class MirrorPlane : std::int32_t
{
    xy = 0,
    xz = 1,
    yz = 2
};
```

**功能**　枚举 `xy`、`xz`、`yz` 分别选择法向沿 Z、Y、X 轴的坐标平面。

<a id="type-symmetrymirroroptions"></a>

### `SymmetryMirrorOptions`

[头文件](../src/cpp/include/types/symmetry_mirror_options.h)

```cpp
struct SymmetryMirrorOptions
{
    MirrorPlane m_plane = MirrorPlane::yz;
    double m_plane_offset = 0.0;
    bool m_keep_positive = true;
};
```

**功能**　选择镜面位置和用于重建的物理半空间。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_plane` | `MirrorPlane` | 镜面基准坐标平面。 |
| `m_plane_offset` | `double` | 沿基准平面正法向的偏移，采用模型单位。 |
| `m_keep_positive` | `bool` | `true` 保留正侧，`false` 保留负侧。 |

<a id="type-symmetryrotationaloptions"></a>

### `SymmetryRotationalOptions`

[头文件](../src/cpp/include/types/symmetry_rotational_options.h)

```cpp
struct SymmetryRotationalOptions
{
    std::size_t m_periods = 2;
};
```

**功能**　指定绕物理 Z 轴重复的周期数。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_periods` | `std::size_t` | 一周的扇区数，相邻扇区角度为 2π/`m_periods`。 |

<a id="type-symmetrymap"></a>

### `SymmetryMap`

[头文件](../src/cpp/include/types/symmetry_map.h) · [实现](../src/cpp/src/types/symmetry_map.cpp)

```cpp
struct SymmetryMap
{
    std::size_t m_column_count = 0;
    std::vector<Index> m_control_point_indices;
    [[nodiscard]] std::size_t row_count() const noexcept;
};
```

**功能**　按组保存同一控制网格中的对称控制点索引。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_column_count` | `std::size_t` | 每组控制点数。镜面对称为 2，旋转对称等于周期数，空映射为 0。 |
| `m_control_point_indices` | `std::vector<Index>` | 按行保存控制点编号，元素位置为组号乘列数加成员号。 |

<a id="symmetry-map-public"></a>

#### 公有接口

<a id="fn-cpgeo-symmetrymap-row-count"></a>

##### `row_count`

```cpp
[[nodiscard]] std::size_t row_count() const noexcept;
```

**功能**　按每组列数计算完整对称分组数。

**所属类**　`cpgeo::SymmetryMap`。

**访问级别**　公有（`public`）。

**参数**　空参数列表。

**返回值**　`std::size_t`。完整组数。空映射为 0。

<a id="type-symmetricmesh"></a>

### `SymmetricMesh`

[头文件](../src/cpp/include/types/symmetric_mesh.h)

```cpp
struct SymmetricMesh
{
    TriangleMesh m_mesh;
    SymmetryMap m_correspondence;
};
```

**功能**　同时持有候选对称网格和引用该网格的控制点对应表。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_mesh` | `TriangleMesh` | 本结果拥有的物理三角网格。 |
| `m_correspondence` | `SymmetryMap` | 与本结果网格配套的控制点对应表。 |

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

    HalfEdgeMesh(std::size_t p_vertex_count, std::vector<Triangle> p_triangles);

    [[nodiscard]] std::span<const Triangle> triangles() const noexcept;

    [[nodiscard]] std::size_t vertex_count() const noexcept;

    [[nodiscard]] Index outgoing(Index p_vertex) const;

    [[nodiscard]] Index origin(Index p_edge) const;

    [[nodiscard]] static Index next(Index p_edge) noexcept;

    [[nodiscard]] Index twin(Index p_edge) const;

    [[nodiscard]] std::vector<std::vector<Index>> boundary_loops() const;

    [[nodiscard]] bool flip_edge(Index p_edge);

private:
    std::vector<Triangle> m_triangles;
    std::vector<Index> m_twins;
    std::vector<Index> m_outgoing;
};
```

### 半边编号与边界约定

保存有向三角网格的半边拓扑。顶点与面的编号沿用输入顺序。面 `f` 的第 `i` 条半边编号为 `3*f+i`，起点是该面的第 `i` 个顶点。各半边共享一张对偶索引表，各顶点保存一条出半边。边界顶点的入口为沿面绕序出发的边界半边。孤立顶点入口和边界半边的对偶索引取 `m_invalid`（−1）。

<a id="half-edge-mesh-public"></a>

### 公有接口

| 成员函数 | 访问级别 | 功能 | 输入及返回值 |
| --- | --- | --- | --- |
| `HalfEdgeMesh` | 公有（`public`） | 建立半边配对，验证边的绕序和顶点的一环连通性。 | `vertex_count` 为含孤立顶点的顶点总数，`triangles` 为按值传入的有向三角面。越界顶点、退化或重复面、绕序冲突及非流形拓扑引发 `std::invalid_argument`，索引容量溢出引发 `std::length_error`。 |
| `triangles` | 公有（`public`） | 读取当前三角面。 | 空参数。返回借用的只读视图，有效期至对象销毁或重新赋值。 |
| `vertex_count` | 公有（`public`） | 读取顶点总数。 | 空参数。返回含孤立顶点的顶点数。 |
| `outgoing` | 公有（`public`） | 定位顶点的一环遍历入口。 | 输入顶点索引 `vertex`，返回出半边索引或 `m_invalid`。 |
| `origin` | 公有（`public`） | 读取半边起点。 | 输入半边索引 `edge`，返回顶点索引。 |
| `next` | 公有（`public`），静态（`static`） | 沿面绕序前进一条半边。 | 输入半边索引 `edge`，返回同一面内的下一条半边索引。 |
| `twin` | 公有（`public`） | 沿共享边跨面。 | 输入半边索引 `edge`，返回反向半边索引或 `m_invalid`。 |
| `boundary_loops` | 公有（`public`） | 沿面绕序追踪全部边界环。 | 空参数。返回各环的顶点序列，每个环的起点记录一次。闭合网格返回空序列。 |
| `flip_edge` | 公有（`public`） | 替换内部对角线，更新两侧三角面、对偶关系和顶点入口。 | 输入半边索引 `edge`。成功返回 `true`；边界边或已存在的目标对角线返回 `false`。几何质量和参考域定向由上层算法判定。 |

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

    ~Surface();
    Surface(const Surface &p_other) = delete;
    Surface &operator=(const Surface &p_other) = delete;

    [[nodiscard]] SurfaceSnapshot snapshot() const;

    void set_control_points(std::span<const Point3> p_control_points);

    void replace_control_mesh(MeshView p_control_mesh);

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

    [[nodiscard]] SymmetricMesh symmetry_mirror_preview(const SymmetryMirrorOptions &p_options = {}) const;

    void symmetry_mirror_apply(const SymmetryMirrorOptions &p_options = {});

    [[nodiscard]] SymmetricMesh symmetry_rotational_preview(const SymmetryRotationalOptions &p_options = {}) const;

    void symmetry_rotational_apply(const SymmetryRotationalOptions &p_options = {});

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
| [`symmetry_mirror_preview`](#fn-cpgeo-surface-symmetry-mirror-preview) | 公有（`public`） | 按指定镜面和保留侧生成独立的预览。 |
| [`symmetry_mirror_apply`](#fn-cpgeo-surface-symmetry-mirror-apply) | 公有（`public`） | 将镜面对称网格、对应的参考域与控制点分组一并提交。 |
| [`symmetry_rotational_preview`](#fn-cpgeo-surface-symmetry-rotational-preview) | 公有（`public`） | 生成绕物理 Z 轴重复的扇区预览。 |
| [`symmetry_rotational_apply`](#fn-cpgeo-surface-symmetry-rotational-apply) | 公有（`public`） | 以绕物理 Z 轴重复的扇区重建曲面，一并提交新参考域及周期对应表。 |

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

<a id="fn-cpgeo-surface-symmetry-mirror-preview"></a>

##### `symmetry_mirror_preview`

```cpp
[[nodiscard]] SymmetricMesh symmetry_mirror_preview(const SymmetryMirrorOptions &p_options = {}) const;
```

**功能**　按指定镜面和保留侧生成独立的预览。

**所属类**　`cpgeo::Surface`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_options` | 输入 | `const SymmetryMirrorOptions &` | 基准镜面、物理偏移和保留侧。 |

**返回值**　`SymmetricMesh`。镜面对称物理网格及成对的控制点索引。

<a id="fn-cpgeo-surface-symmetry-mirror-apply"></a>

##### `symmetry_mirror_apply`

```cpp
void symmetry_mirror_apply(const SymmetryMirrorOptions &p_options = {});
```

**功能**　将镜面对称网格、对应的参考域与控制点分组一并提交。

**所属类**　`cpgeo::Surface`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_options` | 输入 | `const SymmetryMirrorOptions &` | 基准镜面、物理偏移和保留侧。 |

**返回值**　`void`。提交结果保存在当前曲面。

<a id="fn-cpgeo-surface-symmetry-rotational-preview"></a>

##### `symmetry_rotational_preview`

```cpp
[[nodiscard]] SymmetricMesh symmetry_rotational_preview(const SymmetryRotationalOptions &p_options = {}) const;
```

**功能**　生成绕物理 Z 轴重复的扇区预览。

**所属类**　`cpgeo::Surface`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_options` | 输入 | `const SymmetryRotationalOptions &` | 绕物理 Z 轴重复的周期数。 |

**返回值**　`SymmetricMesh`。独立的旋转对称物理网格及按周期分列的控制点分组。

<a id="fn-cpgeo-surface-symmetry-rotational-apply"></a>

##### `symmetry_rotational_apply`

```cpp
void symmetry_rotational_apply(const SymmetryRotationalOptions &p_options = {});
```

**功能**　以绕物理 Z 轴重复的扇区重建曲面，一并提交新参考域及周期对应表。

**所属类**　`cpgeo::Surface`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_options` | 输入 | `const SymmetryRotationalOptions &` | 绕物理 Z 轴重复的周期数。 |

**返回值**　`void`。提交结果保存在当前曲面。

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
    Impl(MeshView p_control_mesh, const SurfaceOptions &p_options);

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
Impl(MeshView p_control_mesh, const SurfaceOptions &p_options);
```

**功能**　构建初始曲面状态，建立四个组件间的依赖关系。

**所属类**　`cpgeo::Surface::Impl`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_control_mesh` | 输入 | `MeshView` | 物理空间中闭合、亏格为零的控制网格。三角面索引引用网格顶点。 |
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

    static void validate_control_mesh(const HalfEdgeMesh &p_topology);

    [[nodiscard]] static TriangleMesh initialize_knots(const HalfEdgeMesh &p_topology);

    [[nodiscard]] static std::optional<DiskCut> split_into_disks(const HalfEdgeMesh &p_topology);

    [[nodiscard]] static std::vector<Point3> embed_overlapping_charts(const DiskCut &p_cut,
                                                                      const HalfEdgeMesh &p_topology);

    [[nodiscard]] static std::vector<Point3> embed_polar_disk(const HalfEdgeMesh &p_topology);

    [[nodiscard]] static std::vector<Point2> solve_harmonic_chart(const HalfEdgeMesh &p_topology, std::span<const std::uint8_t> p_free_vertices,
                                                                  std::vector<Point2> p_initial_uv);

    [[nodiscard]] static std::optional<TriangleMesh> orient_reference_mesh(std::vector<Point3> p_knots,
                                                                           std::span<const Triangle> p_triangles);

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
[[nodiscard]] static TriangleMesh initialize_knots(const HalfEdgeMesh &p_topology);
```

**功能**　用重叠调和参数图构建参考节点。参数图退化时采用极区盘形参数化。

**所属类**　`cpgeo::detail::SurfaceBuilder`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_topology` | 输入 | `const HalfEdgeMesh &` | 按原顶点和面索引组织的有向半边拓扑。 |

**返回值**　`TriangleMesh`。按控制点顺序排列的参考球节点及其定向三角面。

#### 盘形分区与调和参数化

[DiskCut](#type-detail-surfacebuilder-diskcut)

<a id="fn-cpgeo-detail-surfacebuilder-split-into-disks"></a>

##### `split_into_disks`

```cpp
[[nodiscard]] static std::optional<DiskCut> split_into_disks(const HalfEdgeMesh &p_topology);
```

**功能**　在控制拓扑上寻找两个盘形参数区的公共边界。

**所属类**　`cpgeo::detail::SurfaceBuilder`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_topology` | 输入 | `const HalfEdgeMesh &` | 按原顶点和面索引组织的有向半边拓扑。 |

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
[[nodiscard]] static std::optional<TriangleMesh> orient_reference_mesh(std::vector<Point3> p_knots,
                                                                       std::span<const Triangle> p_triangles);
```

**功能**　检查单次球面覆盖，协调参考域定向与物理绕序。整体参数图反向时反射参考节点。

**所属类**　`cpgeo::detail::SurfaceBuilder`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_knots` | 输入 | `std::vector<Point3>` | 按控制点索引排列的参考球节点。 |
| `p_triangles` | 输入 | `std::span<const Triangle>` | 由三个零基顶点索引组成的三角面序列。 |

**返回值**　`std::optional<TriangleMesh>`。定向后的节点和三角面。覆盖检查失败返回空值。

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

### `detail::DiskCut`

[头文件](../src/cpp/include/types/disk_cut.h)

```cpp
struct DiskCut
{
    std::vector<std::uint8_t> m_inside;
    std::vector<Index> m_boundary;
};
```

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

    [[nodiscard]] TriangleMesh adapt_seed_density(const SurfaceState &p_source, TriangleMesh p_reference_mesh,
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

##### `adapt_seed_density`

```cpp
[[nodiscard]] TriangleMesh adapt_seed_density(const SurfaceState &p_source, TriangleMesh p_reference_mesh,
                                              double p_seed_size, std::size_t p_fixed_count) const;
```

**功能**　根据物理边长分裂长边、收缩短边，同时保留固定种子前缀。

**所属类**　`cpgeo::detail::SurfaceReconstructor`。

**访问级别**　私有（`private`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceState &` | 提供本次操作所需几何和映射的原曲面。 |
| `p_reference_mesh` | 输入 | `TriangleMesh` | 由参考球种子及其连接关系组成的网格。 |
| `p_seed_size` | 输入 | `double` | 物理表面上的目标边长，采用模型单位。 |
| `p_fixed_count` | 输入 | `std::size_t` | 种子序列中需要保留参考坐标和索引的前缀长度。 |

**返回值**　`TriangleMesh`。调整密度后的参考球网格。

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

### `detail::SmoothingPatch`

[头文件](../src/cpp/include/types/smoothing_patch.h)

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

**功能**　记录分片的可移动种子、只读邻点、边、关联三角面和体积额度。

<a id="type-detail-surfacereconstructor-splinetile"></a>

### `detail::SplineTile`

[头文件](../src/cpp/include/types/spline_tile.h)

```cpp
struct SplineTile
{
    Index m_face{};
    std::array<double, 4> m_bounds{};
    std::vector<Point2> m_nodes;
};
```

**功能**　记录根面上的 UV 子区及分配给它的参考球节点。

<a id="section-symmetry"></a>

<a id="type-detail-surfacesymmetry"></a>

## `SurfaceSymmetry` · 镜面与旋转对称

[头文件](../src/cpp/include/detail/surface_symmetry.h)

对称组件从曲面快照读取物理控制网格。切割以完整三角形为单位，保留侧使用原控制点。镜面操作反射半网格，沿两条边界环补三角带。旋转操作绕物理 Z 轴复制扇区，逐段缝合相邻边界链并封闭极区。两条路径均返回 [`SymmetricMesh`](#type-symmetricmesh)，供 `Surface` 预览或提交。


<details>
<summary>完整类声明</summary>

```cpp
class SurfaceSymmetry
{
public:
    [[nodiscard]] SymmetricMesh mirror(const SurfaceSnapshot &p_source,
                                       const SymmetryMirrorOptions &p_options) const;

    [[nodiscard]] SymmetricMesh rotational(const SurfaceSnapshot &p_source,
                                           const SymmetryRotationalOptions &p_options) const;

private:

    [[nodiscard]] static MirrorHalf extract_mirror_half(MeshView p_mesh, const SymmetryMirrorOptions &p_options);

    [[nodiscard]] static SymmetricMesh reflect_and_stitch(const MirrorHalf &p_half,
                                                          const SymmetryMirrorOptions &p_options);

    [[nodiscard]] static RotationSector extract_rotation_sector(MeshView p_mesh,
                                                                const SymmetryRotationalOptions &p_options);

    [[nodiscard]] static SymmetricMesh rotate_and_stitch(const RotationSector &p_sector,
                                                         const SymmetryRotationalOptions &p_options);
};
```

</details>

<a id="symmetry-public"></a>

### 公有接口

| 成员函数 | 访问级别 | 用途 |
| --- | --- | --- |
| [`mirror`](#fn-cpgeo-detail-surfacesymmetry-mirror) | 公有（`public`） | 对保留半网格进行镜面反射。 |
| [`rotational`](#fn-cpgeo-detail-surfacesymmetry-rotational) | 公有（`public`） | 绕物理 Z 轴重复一个基本扇区。 |

#### 镜面裁切与拼合

<a id="fn-cpgeo-detail-surfacesymmetry-mirror"></a>

##### `mirror`

```cpp
[[nodiscard]] SymmetricMesh mirror(const SurfaceSnapshot &p_source,
                                   const SymmetryMirrorOptions &p_options) const;
```

**功能**　对保留半网格进行镜面反射。

**所属类**　`cpgeo::detail::SurfaceSymmetry`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceSnapshot &` | 提供原物理控制网格的曲面快照。 |
| `p_options` | 输入 | `const SymmetryMirrorOptions &` | 基准镜面、物理偏移和保留侧。 |

**返回值**　`SymmetricMesh`。对称物理网格及成对的控制点索引。

[MirrorHalf](#type-detail-surfacesymmetry-mirrorhalf)

#### 旋转扇区与周期接缝

<a id="fn-cpgeo-detail-surfacesymmetry-rotational"></a>

##### `rotational`

```cpp
[[nodiscard]] SymmetricMesh rotational(const SurfaceSnapshot &p_source,
                                       const SymmetryRotationalOptions &p_options) const;
```

**功能**　绕物理 Z 轴重复一个基本扇区。

**所属类**　`cpgeo::detail::SurfaceSymmetry`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceSnapshot &` | 提供原物理控制网格的曲面快照。 |
| `p_options` | 输入 | `const SymmetryRotationalOptions &` | 绕物理 Z 轴重复的周期数。 |

**返回值**　`SymmetricMesh`。周期物理网格及各周期之间的控制点分组。

[RotationSector](#type-detail-surfacesymmetry-rotationsector)

<a id="symmetry-private"></a>

### 私有函数

| 成员函数 | 访问级别 | 用途 |
| --- | --- | --- |
| [`extract_mirror_half`](#fn-cpgeo-detail-surfacesymmetry-extract-mirror-half) | 私有（`private`），静态（`static`） | 按镜面裁切物理网格。 |
| [`reflect_and_stitch`](#fn-cpgeo-detail-surfacesymmetry-reflect-and-stitch) | 私有（`private`），静态（`static`） | 将保留侧与镜像侧沿接缝拼合，保持物理面绕序一致。 |
| [`extract_rotation_sector`](#fn-cpgeo-detail-surfacesymmetry-extract-rotation-sector) | 私有（`private`），静态（`static`） | 提取一个基本旋转扇区。 |
| [`rotate_and_stitch`](#fn-cpgeo-detail-surfacesymmetry-rotate-and-stitch) | 私有（`private`），静态（`static`） | 沿 Z 轴复制扇区并拼合相邻接缝，包括最后一个扇区与首扇区的接缝。 |

#### 镜面裁切与拼合

<a id="fn-cpgeo-detail-surfacesymmetry-extract-mirror-half"></a>

##### `extract_mirror_half`

```cpp
[[nodiscard]] static MirrorHalf extract_mirror_half(MeshView p_mesh, const SymmetryMirrorOptions &p_options);
```

**功能**　以平均边长的 0.1 倍为初始切割间距，选取三个顶点均位于保留侧且超过间距的原始面。逐步缩小间距，直至保留网格具有一条简单边界环。

**所属类**　`cpgeo::detail::SurfaceSymmetry`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `MeshView` | 物理空间三角网格的只读视图。 |
| `p_options` | 输入 | `const SymmetryMirrorOptions &` | 基准镜面、物理偏移和保留侧。 |

**返回值**　`MirrorHalf`。保留侧网格以及按局部顶点编号排列的有序边界环。

<a id="fn-cpgeo-detail-surfacesymmetry-reflect-and-stitch"></a>

##### `reflect_and_stitch`

```cpp
[[nodiscard]] static SymmetricMesh reflect_and_stitch(const MirrorHalf &p_half,
                                                      const SymmetryMirrorOptions &p_options);
```

**功能**　按原顶点顺序复制半网格并反射坐标，反转副本的三角形绕序。每条边界边与镜像边之间补两个三角形，随后优化翻边。

**所属类**　`cpgeo::detail::SurfaceSymmetry`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_half` | 输入 | `const MirrorHalf &` | 保留侧的物理网格及其有序边界。 |
| `p_options` | 输入 | `const SymmetryMirrorOptions &` | 基准镜面、物理偏移和保留侧。 |

**返回值**　`SymmetricMesh`。闭合物理网格及镜面对称对应表。

#### 旋转扇区与周期接缝

<a id="fn-cpgeo-detail-surfacesymmetry-extract-rotation-sector"></a>

##### `extract_rotation_sector`

```cpp
[[nodiscard]] static RotationSector extract_rotation_sector(MeshView p_mesh,
                                                            const SymmetryRotationalOptions &p_options);
```

**功能**　按平均物理边长设置角度余量，比较多个起始角下由完整源三角形组成的连通扇区。优先考虑内部孔数量、两条边界链的节点数差及保留面积，利用旋转轴与源网格的交点确定两条链的端点。

**所属类**　`cpgeo::detail::SurfaceSymmetry`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `MeshView` | 物理空间三角网格的只读视图。 |
| `p_options` | 输入 | `const SymmetryRotationalOptions &` | 绕物理 Z 轴重复的周期数。 |

**返回值**　`RotationSector`。扇区网格及其左右两条接缝的有序顶点索引。

<a id="fn-cpgeo-detail-surfacesymmetry-rotate-and-stitch"></a>

##### `rotate_and_stitch`

```cpp
[[nodiscard]] static SymmetricMesh rotate_and_stitch(const RotationSector &p_sector,
                                                     const SymmetryRotationalOptions &p_options);
```

**功能**　按周期连续排列扇区副本，在每条右边界链与下一副本的左边界链之间添加三角带。缝合按相邻三角形的二面角与最小内角选择推进顺序，最后封闭极区并优化翻边。

**所属类**　`cpgeo::detail::SurfaceSymmetry`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_sector` | 输入 | `const RotationSector &` | 含左右有序接缝的基本扇区。 |
| `p_options` | 输入 | `const SymmetryRotationalOptions &` | 绕物理 Z 轴重复的周期数。 |

**返回值**　`SymmetricMesh`。闭合的周期物理网格及控制点对应表。

### `detail::MeshCut`

[头文件](../src/cpp/include/types/mesh_cut.h)

```cpp
struct MeshCut
{
    TriangleMesh m_mesh;
    std::vector<Index> m_source_indices;
    std::vector<Index> m_local_indices;
};
```

**功能**　保存由选定源三角形组成的紧凑网格及双向控制点索引。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_mesh` | `TriangleMesh` | 使用局部顶点编号的切割结果。 |
| `m_source_indices` | `std::vector<Index>` | 按局部编号查询源控制点编号。 |
| `m_local_indices` | `std::vector<Index>` | 按源编号查询局部编号，切割范围外取 `-1`。 |

<a id="type-detail-surfacesymmetry-mirrorhalf"></a>

### `detail::MirrorHalf`

[头文件](../src/cpp/include/types/mirror_half.h)

```cpp
struct MirrorHalf
{
    TriangleMesh m_mesh;
    std::vector<Index> m_boundary_loop;
};
```

**功能**　对称组件的内部裁切结果，记录镜面保留侧。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_mesh` | `TriangleMesh` | 本结果拥有的物理三角网格。 |
| `m_boundary_loop` | `std::vector<Index>` | 保留半网格的有序边界环，采用局部顶点索引。 |

<a id="type-detail-surfacesymmetry-rotationsector"></a>

### `detail::RotationSector`

[头文件](../src/cpp/include/types/rotation_sector.h)

```cpp
struct RotationSector
{
    TriangleMesh m_mesh;
    std::vector<Index> m_left_seam;
    std::vector<Index> m_right_seam;
    double m_mean_edge_length = 0;
};
```

**功能**　对称组件的私有单周期扇区，包含两条有序接缝。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_mesh` | `TriangleMesh` | 本结果拥有的物理三角网格。 |
| `m_left_seam` | `std::vector<Index>` | 扇区左接缝顶点的有序局部索引。 |
| `m_right_seam` | `std::vector<Index>` | 扇区右接缝顶点的有序局部索引。 |
| `m_mean_edge_length` | `double` | 完整源网格的平均物理边长，用于极区封口。 |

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

### `detail::SupportIndexImpl`

[头文件](../src/cpp/include/types/support_index_impl.h)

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

**功能**　保存一版参考参数化的八叉树。构建时将支撑球登记到与其相交的子块，点查询沿一条路径进入叶块。叶块中的控制点按原编号排列，该顺序用于位置、权重和导数的累加。划分深度和索引复制总量设有上限。

| 字段 | 作用 |
| --- | --- |
| `nodes`、`radii` | 参考节点及弦长支撑半径，按控制点编号排列。 |
| `m_squared_radii` | 平方距离筛选使用的半径平方。支撑边界附近使用弦长与原半径作严格比较。 |
| `m_cells` | 根块及按八个一组连续存储的子块。 |
| `m_leaf_indices` | 各叶块的候选控制点编号，按块连续存储。 |

<a id="type-detail-supportcell"></a>

### `detail::SupportCell`

[头文件](../src/cpp/include/types/support_cell.h)

```cpp
struct SupportCell
{
    std::size_t m_first_child = 0;
    std::size_t m_begin = 0;
    std::size_t m_end = 0;
};
```

**功能**　记录一个八叉树块的子块或叶块索引区间。

| 字段 | 作用 |
| --- | --- |
| `m_first_child` | 分支的第一个子块编号，零表示叶块。 |
| `begin`、`end` | 叶块在 `leaf_indices` 中的半开区间。 |

<a id="section-utils"></a>

## 公共函数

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

<a id="fn-cpgeo-utils-choose-patch-frame"></a>

#### `choose_patch_frame`

```cpp
[[nodiscard]] SphereFrame choose_patch_frame(std::span<const Point3> p_movable_vertices);
```

**功能**　为分片选择局部球极投影标架。

**作用域**　`cpgeo::utils`，命名空间函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_movable_vertices` | 输入 | `std::span<const Point3>` | 参与局部优化的参考球顶点。 |

**返回值**　`SphereFrame`。正交标架，极点选在远离活动顶点的位置。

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

<a id="fn-cpgeo-utils-triangulate-delaunay"></a>

#### `triangulate_delaunay`

```cpp
[[nodiscard]] std::vector<Triangle> triangulate_delaunay(std::span<const Point2> p_points);
```

**功能**　对平面点集进行 Delaunay 三角剖分。

**作用域**　`cpgeo::utils`，命名空间函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_points` | 输入 | `std::span<const Point2>` | 平面上的顶点序列，输入顺序对应结果的顶点索引。 |

**返回值**　`std::vector<Triangle>`。逆时针有向三角面，索引引用原平面点集。

<a id="fn-cpgeo-utils-triangulate-unit-sphere"></a>

#### `triangulate_unit_sphere`

```cpp
[[nodiscard]] std::vector<Triangle> triangulate_unit_sphere(std::span<const Point3> p_reference_points);
```

**功能**　为给定的互异单位球点建立闭合三角剖分。

**作用域**　`cpgeo::utils`，命名空间函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_reference_points` | 输入 | `std::span<const Point3>` | 待剖分的单位球点集，顺序决定结果使用的顶点索引。 |

**返回值**　`std::vector<Triangle>`。朝向球外的三角面。每个输入点都以原索引出现在剖分中。

<a id="fn-cpgeo-utils-optimize-edge-flips"></a>

#### `optimize_edge_flips`

```cpp
[[nodiscard]] HalfEdgeMesh optimize_edge_flips(std::span<const Point3> p_vertices, HalfEdgeMesh p_topology,
                                               std::size_t p_max_iterations, std::span<const Point3> p_reference_points = {});
```

**功能**　通过翻转内部边改善三角形质量。传入参考球坐标时校验替换面的参考绕序。

**作用域**　`cpgeo::utils`，命名空间函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_vertices` | 输入 | `std::span<const Point3>` | 计算三角形质量所用的顶点坐标。 |
| `p_topology` | 输入 | `HalfEdgeMesh` | 按值传入的半边拓扑，供局部翻边更新。 |
| `p_max_iterations` | 输入 | `std::size_t` | 翻边迭代上限。 |
| `p_reference_points` | 输入 | `std::span<const Point3>` | 与物理顶点逐一对应的可选参考球坐标，用于校验新面绕序。 |

**返回值**　`HalfEdgeMesh`。完成翻边的拓扑，保留原顶点索引。

## 分片工作线程与样条参数域

### `detail::SerialRegion`

[头文件](../src/cpp/include/detail/serial_region.h)

| 公有成员 | 功能 |
| --- | --- |
| `SerialRegion() noexcept` | 进入当前线程的串行区。分片线程池拥有外层并行额度。 |
| `~SerialRegion()` | 恢复当前线程进入前的并行状态。 |
| `static bool active() noexcept` | 返回当前线程的串行区状态；`thread_budget()` 在区内返回 1。 |

### 样条参数域函数

[头文件](../src/cpp/include/detail/spline_atlas.h)

| 函数 | 输入 | 返回值与作用 |
| --- | --- | --- |
| `select_axial_chart` | 曲面快照 | 可选轴向参数图，球面节点的二阶矩与两端支撑半径决定参数图类型。 |
| `to_cube`、`from_cube` | 坐标与可选轴向参数图 | 参考球与立方体表面间的坐标变换。 |
| `face_axes`、`cube_site` | 根面编号、根面参数 | 正向的面内坐标轴与立方体表面位置。 |
| `spline_sites` | 单轴互异节点 | 三次夹持 B 样条的 Greville 配点。 |
| `interpolate_grid` | 两轴的互异节点与物理采样点阵 | 沿两个参数方向分别求解带状配点方程，形成双三次控制点阵。 |
| `evaluate_patch` | 面片与局部 UV 坐标 | 物理位置与两个切向量，供位置误差与接缝角度检查。 |

### `detail::CubicBasis`

```cpp
struct CubicBasis
{
    Index m_first;
    std::array<double, 4> m_value;
    std::array<double, 4> m_derivative;
};
```

**功能**　记录查询参数所在区间的首个活动基函数索引及四个三次基函数的值和一阶导数。

### `detail::PatchEvaluation`

```cpp
struct PatchEvaluation
{
    Point3 m_position;
    Point3 m_tangent_u;
    Point3 m_tangent_v;
};
```

**功能**　记录单个面片参数点的位置与沿 U、V 方向的切向量。
