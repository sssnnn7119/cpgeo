# CPGEO 曲面 API 参考

本手册对应 C ABI 第 1 版。C 和 C++ 调用方通过 `#include <cpgeo.h>` 引入公开声明。当前版本处于接口定义阶段。[公共头文件](../include/cpgeo.h)

曲面类、内部组件和数值算法的声明与参数约定见 [C++ 内核参考](cpp_kernel.md)。

<a id="types"></a>

## 公共 C 类型

下表按用途列出类型。各条目给出 `cpgeo.h` 的声明及字段约定。[函数索引](#functions)

| 类别 | 类型 |
| --- | --- |
| 曲面基础类型 | [`cpgeo_mesh`](#type-mesh)、[`cpgeo_surface`](#type-surface)、[`cpgeo_status`](#type-status)、[`cpgeo_surface_options`](#type-surface_options)、[`cpgeo_snapshot`](#type-snapshot) |
| 对称处理 | [`cpgeo_axis`](#type-axis)、[`cpgeo_symmetry_group`](#type-symmetry_group)、[`cpgeo_symmetry_map`](#type-symmetry_map)、[`cpgeo_symmetric_mesh`](#type-symmetric_mesh) |
| 曲面求值与基函数权重 | [`cpgeo_evaluation_result`](#type-evaluation_result)、[`cpgeo_basis_order`](#type-basis_order)、[`cpgeo_basis_value`](#type-basis_value) |
| 网格采样与曲面重建 | [`cpgeo_sampling_options`](#type-sampling_options)、[`cpgeo_reconstruction_options`](#type-reconstruction_options) |
| B 样条拟合 | [`cpgeo_fit_options`](#type-fit_options)、[`cpgeo_spline_patch`](#type-spline_patch)、[`cpgeo_axial_chart`](#type-axial_chart)、[`cpgeo_spline_fit`](#type-spline_fit) |

### 术语与数组约定

| 术语 | 定义 |
| --- | --- |
| 控制点、控制网格 | 控制点是定义 CPGEO 曲面的物理空间点。控制点及其三角面连接关系组成控制网格。 |
| 参考球节点 | 参考球参数化中与控制点逐一对应的单位球面点，按控制点索引排列。 |
| 查询点 | 一次求值或权重查询的输入位置，可用参考球坐标 `(x,y,z)` 或固定球极投影图的 UV 坐标 `(u,v)` 表示。 |
| 采样种子 | 采样算法的初始参考球面点，可由调用方指定，也可取曲面的参考球节点。 |
| 采样网格 | 采样产生的三角网格。顶点所处空间由采样接口指定。 |
| B 样条面片 | 拟合产生的双三次曲面片。面片控制点属于拟合结果，有独立的索引和排列。 |

参数表中的方向表示数据流向。**输入**由调用方提供，**输出**由函数写入，**输入/输出**表示通过已有句柄更新曲面状态。缓冲区描述符按值传递时，“输出”指其成员指向的数组。形状采用行优先顺序，索引从零开始。模型的物理坐标和长度采用模型单位。

计数和查询点的条目偏移量采用 `size_t`，顶点索引采用 `int32_t`，坐标和权重采用 `double`。选项指针传 `NULL` 表示采用整组默认值。定制选项时可先使用对应的初始化宏，再设置字段。

### 曲面基础类型

<a id="type-mesh"></a>

#### `cpgeo_mesh`　三角网格

```c
typedef struct cpgeo_mesh {
    size_t m_vertex_count;
    const double* m_vertices;     /* [m_vertex_count,3] */
    size_t m_triangle_count;
    const int32_t* m_triangles;   /* [m_triangle_count,3] vertex indices */
} cpgeo_mesh;
```

顶点坐标与三角面顶点索引。作为控制网格输入时，数组由调用方持有，顶点采用物理坐标。作为采样结果返回时，库持有数组，顶点所在空间由采样函数决定。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `m_vertex_count` | `size_t` | 顶点数 V。 |
| `m_vertices` | `const double*` | `[V,3]`。第 i 个顶点的三个坐标从 `m_vertices[3*i]` 开始。 |
| `m_triangle_count` | `size_t` | 三角面数 F。 |
| `m_triangles` | `const int32_t*` | `[F,3]`。第 j 个三角面的三个顶点索引从 `m_triangles[3*j]` 开始，每项取值范围为 `[0,V)`。 |

采样接口返回的顶层网格由 `cpgeo_mesh_destroy` 释放。快照或对称预览中的内嵌网格随所属对象释放。

<a id="type-surface"></a>

#### `cpgeo_surface`　曲面句柄

```c
typedef struct cpgeo_surface cpgeo_surface;
```

`cpgeo_surface*` 指向由库管理的曲面实例。调用方通过 `cpgeo_surface_create` 取得句柄，通过 `cpgeo_surface_destroy` 释放句柄。结构体成员由库内部管理。

<a id="type-status"></a>

#### `cpgeo_status`　状态码

```c
typedef enum cpgeo_status {
    CPGEO_OK = 0,
    CPGEO_INVALID_ARGUMENT = 1,
    CPGEO_NUMERICAL_FAILURE = 2,
    CPGEO_OUT_OF_MEMORY = 3,
    CPGEO_BACKEND_UNAVAILABLE = 4,
    CPGEO_IO_ERROR = 5,
    CPGEO_INTERNAL_ERROR = 6
} cpgeo_status;
```

操作结果枚举。值 0（`CPGEO_OK`）表示成功，值 1–6 表示具体错误。曲面创建、求值、采样等函数通过返回值报告状态，通过输出参数交付结果。ABI 第 1 版要求库与调用方均使用 32 位枚举存储。[状态码表](#status)

<a id="type-surface_options"></a>

#### `cpgeo_surface_options`　曲面构建选项

```c
typedef struct cpgeo_surface_options {
    size_t m_influence_count; /* 1 <= m_influence_count < number of control points */
} cpgeo_surface_options;
#define CPGEO_SURFACE_OPTIONS_INIT {20}
```

规定参考球节点的影响邻域。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `m_influence_count` | `size_t` | 参考球节点影响邻域的大小，默认 20。范围为 `1 <= m_influence_count < V`，V 为控制点数。 |

<a id="type-snapshot"></a>

#### `cpgeo_snapshot`　曲面快照

```c
typedef struct cpgeo_snapshot {
    cpgeo_mesh m_control_mesh;
    const double* m_reference_nodes; /* [m_control_mesh.m_vertex_count,3] */
    const double* m_thresholds;      /* [m_control_mesh.m_vertex_count] */
    cpgeo_symmetry_map m_symmetry;
    cpgeo_surface_options m_options;
} cpgeo_snapshot;
```

记录同一时刻的曲面数据。`cpgeo_snapshot_create` 创建独立快照，内部数组由库持有，随 `cpgeo_snapshot_destroy` 一并释放。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `m_control_mesh` | `cpgeo_mesh` | 当前控制网格，顶点为物理空间的控制点。 |
| `m_reference_nodes` | `const double*` | `[V,3]`，第 i 行为第 i 个控制点对应的参考球节点坐标，V 为控制点数。 |
| `m_thresholds` | `const double*` | `[V]`，第 i 项为第 i 个参考球节点的影响阈值。 |
| `m_symmetry` | `cpgeo_symmetry_map` | 当前控制网格的[对称对应表](#type-symmetry_map)。 |
| `m_options` | `cpgeo_surface_options` | 曲面当前的构建选项。 |

### 对称处理

<a id="type-axis"></a>

#### `cpgeo_axis`　坐标轴

```c
typedef enum cpgeo_axis
{
    CPGEO_AXIS_X = 0,
    CPGEO_AXIS_Y = 1,
    CPGEO_AXIS_Z = 2
} cpgeo_axis;
```

**功能**　指定镜面法向或旋转轴的坐标方向。对应枚举值为 X、Y、Z 正方向。

<a id="type-symmetry_group"></a>

#### `cpgeo_symmetry_group`　有限对称群

```c
typedef struct cpgeo_symmetry_group
{
    const double *m_generators; ///< Row-major homogeneous isometries [m_generator_count,4,4].
    size_t m_generator_count;
    double m_spacing; ///< Control spacing in model units.
    const int32_t *m_fixed_control_indices; ///< Input indices [m_fixed_count]. Seam sites and their labels are discarded.
    size_t m_fixed_count;
    bool m_replicate_primary; ///< false validates fixed orbits; true copies primary fixed labels.
    double m_primary_direction[3]; ///< Interior direction selecting the retained mirror chamber.
    double m_min_triangle_angle_degrees; ///< Soft new-triangle minimum-angle target in [0,60), in degrees.
    double m_max_normal_angle_degrees; ///< Soft adjacent-normal angle target in [0,180], in degrees.
} cpgeo_symmetry_group;
```

**功能**　用一组物理空间等距变换指定镜面、旋转或其组合。可用 `CPGEO_SYMMETRY_GROUP_INIT` 初始化，再填写生成元数组及其长度。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `m_generators` | `const double*` | 行优先数组 `[m_generator_count,4,4]`。矩阵左乘齐次列向量，最后一行为 `[0,0,0,1]`。平移列给出偏置镜面或偏置旋转轴的位置。 |
| `m_generator_count` | `size_t` | 输入矩阵数，至少为 1。所有生成元的复合须形成有限群，当前支持上限为 1024 个群元素。 |
| `m_spacing` | `double` | 正的标称控制点间距，单位为模型长度，用于选择接缝带和匹配重合顶点。 |
| `m_fixed_control_indices` | `const int32_t*` | 源网格固定顶点编号，按调用方指定的顺序排列。空集合可传 `NULL`。 |
| `m_fixed_count` | `size_t` | 输入固定顶点数。 |
| `m_replicate_primary` | `bool` | `false`（默认）校验固定点的完整对称轨道；`true` 从主区域复制固定标记。 |
| `m_primary_direction` | `double[3]` | 相对群公共中心的内部方向，选择镜面的保留侧及基本区域。方向与其余群像须可区分。 |
| `m_min_triangle_angle_degrees` | `double` | 新增缝合三角形的最小内角目标，默认 0.1°，取值 [0,60)。通过有限软罚项参与连接选择。 |
| `m_max_normal_angle_degrees` | `double` | 新增接缝两侧相邻面的法向夹角目标上限，默认 150°，取值 [0,180]。通过连续软罚项参与连接选择，接近完全反折的候选具有较高代价。 |

<a id="type-symmetry_map"></a>

#### `cpgeo_symmetry_map`　控制点对应关系

```c
typedef struct cpgeo_symmetry_map
{
    size_t m_relation_count;
    const int32_t *m_relations; ///< [m_relation_count,3]: primary, image, transform. Rows group by primary, then transform index.
    size_t m_transform_count;
    const double *m_transforms; ///< [m_transform_count,4,4], row-major, identity first.
    size_t m_fixed_count; ///< Leading fixed vertices in the associated mesh.
} cpgeo_symmetry_map;
```

**功能**　描述从主控制点到各对称像的群作用。所有索引均引用结果网格。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `m_relation_count` | `size_t` | 对应表行数，等于主控制点数乘以群阶。 |
| `m_relations` | `const int32_t*` | 整数数组 `[m_relation_count,3]`，三列依次为主点编号、目标点编号、矩阵编号。按主点分组，组内按矩阵编号递增排列。 |
| `m_transform_count` | `size_t` | 去重后的群元素数。单个镜面为 2，单个 n 重旋转为 n。 |
| `m_transforms` | `const double*` | 行优先数组 `[m_transform_count,4,4]`。第 0 项为恒等矩阵。 |
| `m_fixed_count` | `size_t` | 输出顶点的固定前缀长度，固定顶点编号为 `[0,m_fixed_count)`。 |

例如 `(7,19,2)` 表示 `[x19,y19,z19,1]ᵀ = T[2] · [x7,y7,z7,1]ᵀ`。每个目标编号恰好出现一次，对应表行数等于输出顶点数。每个群元素在矩阵表中只占一项。

<a id="type-symmetric_mesh"></a>

#### `cpgeo_symmetric_mesh`　对称预览结果

```c
typedef struct cpgeo_symmetric_mesh
{
    cpgeo_mesh m_mesh;
    cpgeo_symmetry_map m_correspondence;
} cpgeo_symmetric_mesh;
```

**功能**　持有候选物理网格和引用该网格的对应表。两个成员及其数组由顶层预览对象共同持有。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `m_mesh` | `cpgeo_mesh` | 固定顶点在前的三角网格，镜像副本采用与源曲面一致的物理绕序。 |
| `m_correspondence` | `cpgeo_symmetry_map` | 该网格的对应三元组、共享齐次变换和固定前缀长度。 |

### 曲面求值与基函数权重

<a id="type-evaluation_result"></a>

#### `cpgeo_evaluation_result`　求值结果缓冲区

```c
typedef struct cpgeo_evaluation_result {
    double* m_positions; /* [p_point_count,3] */
    double* m_first;     /* [p_point_count,3,2] */
    double* m_second;    /* [p_point_count,3,2,2] */
} cpgeo_evaluation_result;
```

按值传入的结果描述符。N 为查询点数，调用方按所需最高阶分配互相独立的缓冲区。三个字段依次表示零阶、一阶、二阶。

| 字段 | C 类型 | 形状与作用 |
| --- | --- | --- |
| `m_positions` | `double*` | `[N,3]`。曲面求值写入物理位置，`cpgeo_uv_to_reference` 写入参考球坐标。 |
| `m_first` | `double*` | `[N,3,2]`，每个坐标分量对 u、v 的一阶导数。 |
| `m_second` | `double*` | `[N,3,2,2]`，每个坐标分量的二阶导数按 uu、uv、vu、vv 排列。 |

| 最高阶数 | `m_positions` | `m_first` | `m_second` |
| --- | --- | --- | --- |
| 0 | 位置缓冲区 | `NULL` | `NULL` |
| 1 | 位置缓冲区 | 一阶缓冲区 | `NULL` |
| 2 | 位置缓冲区 | 一阶缓冲区 | 二阶缓冲区 |

空批次允许三个字段均为 `NULL`。非空批次缺少位置缓冲区，或提供二阶缓冲区而缺少一阶缓冲区，返回 `CPGEO_INVALID_ARGUMENT`。

<a id="type-basis_order"></a>

#### `cpgeo_basis_order`　权重查询最高阶数

```c
typedef enum cpgeo_basis_order {
    CPGEO_BASIS_VALUE = 0,
    CPGEO_BASIS_FIRST = 1,
    CPGEO_BASIS_SECOND = 2
} cpgeo_basis_order;
```

零阶返回权重，一阶返回权重和一阶导，二阶返回权重、一阶导和二阶导。

<a id="type-basis_value"></a>

#### `cpgeo_basis_value`　基函数查询结果

```c
typedef struct cpgeo_basis_value {
    size_t m_query_count;
    size_t m_nonzero_count;
    const size_t* m_query_point_offsets; /* [m_query_count+1] */
    const int32_t* m_control_indices;    /* [m_nonzero_count] */
    const double* m_value;               /* [K] */
    const double* m_first;               /* [K,2] */
    const double* m_second;              /* [K,2,2] */
} cpgeo_basis_value;
```

参考球和 UV 坐标下的基函数查询均返回此类型。每个结果拥有一套 CSR 索引。权重与导数均按同一稀疏条目顺序存放，高于请求阶数的指针为 `NULL`。空批次的偏移序列为 `{0}`。位于全部支撑域外的查询点对应空行，其位置及导数按空和取零。结果通过 `cpgeo_basis_value_destroy` 释放。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `m_query_count` | `size_t` | 查询点数 N，即权重矩阵行数。 |
| `m_nonzero_count` | `size_t` | 稀疏条目总数 K。 |
| `m_query_point_offsets` | `const size_t*` | `[N+1]`，首项为 0，末项为 K。下标 i 是查询点编号。该点的稀疏条目从 `m_query_point_offsets[i]` 开始，到 `m_query_point_offsets[i+1]` 之前结束。 |
| `m_control_indices` | `const int32_t*` | `[K]`，各条目对应的控制点索引。 |
| `m_value` | `const double*` | `[K]`。条目 j 的归一化权重为 `m_value[j]`。 |
| `m_first` | `const double*` | `[K,2]`。从 `m_first[2*j]` 起依次为 u、v 偏导数。 |
| `m_second` | `const double*` | `[K,2,2]`。从 `m_second[4*j]` 起依次为 uu、uv、vu、vv 偏导数。 |

例如，`m_query_point_offsets = {0, 2, 5}` 表示查询点 0 使用条目 0、1，查询点 1 使用条目 2、3、4。每个条目 j 对应的控制点编号为 `m_control_indices[j]`。

### 网格采样与曲面重建

<a id="type-sampling_options"></a>

#### `cpgeo_sampling_options`　网格采样选项

```c
typedef struct cpgeo_sampling_options {
    double m_seed_size;       /* target physical edge length in m_model units */
    size_t m_smoothing_sweeps;
} cpgeo_sampling_options;
#define CPGEO_SAMPLING_OPTIONS_INIT {1.0, 10}
```

控制采样网格的物理目标边长和平滑轮数。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `m_seed_size` | `double` | 物理空间的目标边长，默认 1.0，采用模型单位。 |
| `m_smoothing_sweeps` | `size_t` | 平滑轮数，默认 10。取 0 表示仅进行采样种子的插入与删除。 |

<a id="type-reconstruction_options"></a>

#### `cpgeo_reconstruction_options`　曲面重建选项

```c
typedef struct cpgeo_reconstruction_options {
    cpgeo_sampling_options m_sampling;
    int32_t m_fit_controls;   /* 0 skips matching, 1 enables it */
    double m_matching_alpha;  /* >= 0 when matching */
} cpgeo_reconstruction_options;
#define CPGEO_RECONSTRUCTION_OPTIONS_INIT {CPGEO_SAMPLING_OPTIONS_INIT, 1, 0.1}
```

组合网格采样与控制点拟合参数。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `m_sampling` | `cpgeo_sampling_options` | 重建所用的采样选项，默认采用 `CPGEO_SAMPLING_OPTIONS_INIT`。 |
| `m_fit_controls` | `int32_t` | 1 启用控制点拟合（默认），0 跳过拟合。 |
| `m_matching_alpha` | `double` | 位移正则项权重，默认 0.1。启用拟合时取值大于或等于 0，取 0 对应普通最小二乘拟合。 |

### B 样条拟合

<a id="type-fit_options"></a>

#### `cpgeo_fit_options`　B 样条拟合选项

```c
typedef struct cpgeo_fit_options {
    double m_tolerance;       /* maximum sampled distance in m_model units */
    size_t m_max_spans;       /* per patch axis, in [1,128] */
    size_t m_target_nodes;
} cpgeo_fit_options;
#define CPGEO_FIT_OPTIONS_INIT {0.01, 64, 64}
```

控制面片分布、分段上限及采样位置误差。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `m_tolerance` | `double` | 验证采样点上的最大位置误差容限，默认 0.01，采用模型单位。 |
| `m_max_spans` | `size_t` | 每个面片沿每个参数轴的分段上限，范围为 1–128，默认 64。 |
| `m_target_nodes` | `size_t` | 每个初始面片的目标参考球节点数，默认 64。 |

<a id="type-spline_patch"></a>

#### `cpgeo_spline_patch`　B 样条面片

```c
typedef struct cpgeo_spline_patch {
    size_t m_u_break_count;
    const double* m_u_breaks;
    size_t m_v_break_count;
    const double* m_v_breaks;
    const double* m_poles;  /* [m_u_break_count+2,m_v_break_count+2,3] */
    int32_t m_root_face;    /* +X,-X,+Y,-Y,+Z,-Z in m_chart coordinates */
    double m_bounds[4];     /* u_min,u_max,v_min,v_max within root m_face */
    size_t m_source_node_count;
} cpgeo_spline_patch;
```

单个双三次 B 样条面片，由所属拟合结果持有。每轴分段值在 [0,1] 上严格递增，含 0 和 1。端点重数为 4，内部节点重数为 1。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `m_u_break_count` | `size_t` | u 轴分段值个数。 |
| `m_u_breaks` | `const double*` | `[m_u_break_count]`，u 轴分段值。 |
| `m_v_break_count` | `size_t` | v 轴分段值个数。 |
| `m_v_breaks` | `const double*` | `[m_v_break_count]`，v 轴分段值。 |
| `m_poles` | `const double*` | `[m_u_break_count+2,m_v_break_count+2,3]`，面片控制点的物理坐标。 |
| `m_root_face` | `int32_t` | 根面编号 0–5，顺次对应参数图中的 +X、−X、+Y、−Y、+Z、−Z。 |
| `m_bounds` | `double[4]` | 面片在根面上的参数范围 `[u_min,u_max,v_min,v_max]`。 |
| `m_source_node_count` | `size_t` | 分配到该面片的参考球节点数。 |

<a id="type-axial_chart"></a>

#### `cpgeo_axial_chart`　轴向参数图

```c
typedef struct cpgeo_axial_chart {
    double m_north[3];
    double m_tangent[3];
    double m_bitangent[3];
    double m_inverse_pole;
    double m_north_radius;
    double m_south_radius;
} cpgeo_axial_chart;
```

描述拟合使用的轴向参数图，包含参考球上的局部坐标架及两极映射参数。该描述符随所属拟合结果释放。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `m_north` | `double[3]` | 参考球上局部北极的单位方向。 |
| `m_tangent` | `double[3]` | 北极处的第一切向基向量。 |
| `m_bitangent` | `double[3]` | 北极处的第二切向基向量，与 `m_north`、`m_tangent` 构成局部坐标架。 |
| `m_inverse_pole` | `double` | 轴向投影中用于定位另一极的变换系数。 |
| `m_north_radius` | `double` | 北端参数区在投影坐标中的半径参数。 |
| `m_south_radius` | `double` | 南端参数区在投影坐标中的半径参数。 |

<a id="type-spline_fit"></a>

#### `cpgeo_spline_fit`　B 样条拟合结果

```c
typedef struct cpgeo_spline_fit {
    size_t m_patch_count;
    const cpgeo_spline_patch* m_patches;
    const cpgeo_axial_chart* m_chart; /* NULL for standard cube-sphere */
    double m_max_error;
    double m_rms_error;
    double m_max_seam_angle_deg;
} cpgeo_spline_fit;
```

由 `cpgeo_surface_fit_spline_patches` 创建，供 STEP 导出或读取面片数据使用。所有面片及参数图随 `cpgeo_spline_fit_destroy` 一并释放。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `m_patch_count` | `size_t` | 拟合所得的面片数。 |
| `m_patches` | `const cpgeo_spline_patch*` | `[m_patch_count]`，各面片的参数范围、分段值和面片控制点。 |
| `m_chart` | `const cpgeo_axial_chart*` | 轴向参数图描述符，`NULL` 表示采用标准立方体球面参数图。 |
| `m_max_error` | `double` | 验证采样点上的最大位置误差，采用模型单位。 |
| `m_rms_error` | `double` | 验证采样点上的均方根位置误差，采用模型单位。 |
| `m_max_seam_angle_deg` | `double` | 面片接缝的最大法向夹角，单位为度。 |

<a id="functions"></a>

## 接口索引

- [版本、线程配置与曲面管理](#surface)
- [坐标变换与曲面求值](#evaluation)
- [基函数权重](#basis)
- [网格采样与曲面重建](#sampling)
- [对称处理](#symmetry)
- [B 样条拟合](#spline)
- [状态码与并发约定](#status)
- [STEP 导出示例](#example)

<a id="surface"></a>

## 版本、线程配置与曲面管理

### `cpgeo_abi_version`

```c
CPGEO_API uint32_t cpgeo_abi_version(void);
```

**功能**　查询当前库的 ABI 版本号，供调用方与头文件常量 `CPGEO_ABI_VERSION` 核对。

**参数**　`void`（空参数列表）。

**返回值**　`uint32_t`，当前声明对应 ABI 第 1 版。

### `cpgeo_set_max_threads`

```c
CPGEO_API cpgeo_status cpgeo_set_max_threads(size_t p_max_threads);
```

**功能**　设置当前进程内所有 CPGEO 曲面共享的线程数上限。每次并行操作在入口读取配置，子任务共享本次预算。设置对已有曲面和新建曲面的后续操作生效。并发的独立操作各自使用该上限。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_max_threads` | 输入 | `size_t` | 0 表示运行时默认值（初始设置），1 表示串行，大于 1 表示单次操作的线程数上限，含调用线程。 |

**返回值**　`cpgeo_status`。返回 `CPGEO_OK`。

### `cpgeo_get_max_threads`

```c
CPGEO_API cpgeo_status cpgeo_get_max_threads(size_t *p_out_max_threads);
```

**功能**　读取当前进程的 CPGEO 线程配置值。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_out_max_threads` | 输出 | `size_t *` | 调用方提供的结果地址。值 0 表示采用运行时默认值。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，输出地址为 `NULL` 时返回 `CPGEO_INVALID_ARGUMENT`。

### `cpgeo_surface_create`

```c
CPGEO_API cpgeo_status cpgeo_surface_create(const cpgeo_mesh* p_control_mesh,
    const cpgeo_surface_options* p_options, cpgeo_surface** p_out_surface);
```

**功能**　从闭合、可球面参数化的控制网格建立曲面及其参考球参数化。内核通过赤道公共边界和南北重叠调和图构建参考节点，随后计算近邻支撑半径与搜索索引。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_control_mesh` | 输入 | `const cpgeo_mesh*` | 物理空间的控制网格。`m_vertices` 为控制点坐标 `[V,3]`，`m_triangles` 为控制点索引 `[F,3]`。数组在调用期间有效。 |
| `p_options` | 输入 | `const cpgeo_surface_options*` | 参考球节点的影响邻域大小。传 `NULL` 表示采用 `CPGEO_SURFACE_OPTIONS_INIT` 的默认值。 |
| `p_out_surface` | 输出 | `cpgeo_surface**` | 接收新建的曲面句柄。使用 `cpgeo_surface_destroy` 释放。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

### `cpgeo_surface_destroy`

```c
CPGEO_API void cpgeo_surface_destroy(cpgeo_surface* p_surface);
```

**功能**　释放曲面及其内部资源。此前单独创建的快照、采样网格和拟合结果仍可独立读取。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_surface` | 输入 | `cpgeo_surface*` | 由 `cpgeo_surface_create` 创建的曲面句柄。接受 `NULL`。 |

**返回值**　`void`。调用结束后，该对象及其所属数组的生命周期结束。

### `cpgeo_snapshot_create`

```c
CPGEO_API cpgeo_status cpgeo_snapshot_create(const cpgeo_surface* p_surface,
    const cpgeo_snapshot** p_out_snapshot);
```

**功能**　创建曲面快照，记录同一时刻的控制网格、参考球节点、影响阈值、对称对应表和构建选项。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_surface` | 输入 | `const cpgeo_surface*` | 供本次查询读取的曲面句柄。 |
| `p_out_snapshot` | 输出 | `const cpgeo_snapshot**` | 接收库分配的只读快照。快照在曲面更新或释放后仍然有效，使用 `cpgeo_snapshot_destroy` 释放。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

### `cpgeo_snapshot_destroy`

```c
CPGEO_API void cpgeo_snapshot_destroy(const cpgeo_snapshot* p_snapshot);
```

**功能**　释放曲面快照及其内部数组。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_snapshot` | 输入 | `const cpgeo_snapshot*` | 由 `cpgeo_snapshot_create` 创建的快照。接受 `NULL`。 |

**返回值**　`void`。调用结束后，该对象及其所属数组的生命周期结束。

### `cpgeo_surface_set_control_points`

```c
CPGEO_API cpgeo_status cpgeo_surface_set_control_points(cpgeo_surface* p_surface,
    const double* p_control_points, size_t p_point_count);
```

**功能**　更新控制点的物理坐标，沿用现有面连接和参考球参数化。相同查询点的基函数权重可复用。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_surface` | 输入/输出 | `cpgeo_surface*` | 待更新的曲面句柄。成功后通过同一句柄访问更新后的模型。 |
| `p_control_points` | 输入 | `const double*` | 新的控制点坐标 `[p_point_count,3]`，排列顺序与当前控制网格一致。 |
| `p_point_count` | 输入 | `size_t` | 控制点数，取值等于当前控制网格的顶点数。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

### `cpgeo_surface_replace_control_mesh`

```c
CPGEO_API cpgeo_status cpgeo_surface_replace_control_mesh(cpgeo_surface* p_surface,
    const cpgeo_mesh* p_control_mesh);
```

**功能**　替换整个控制网格并重建参考球参数化，适用于控制点增删或面连接变更。成功后清空原有对称分组。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_surface` | 输入/输出 | `cpgeo_surface*` | 待更新的曲面句柄。成功后通过同一句柄访问更新后的模型。 |
| `p_control_mesh` | 输入 | `const cpgeo_mesh*` | 新的完整控制网格，包含物理空间的控制点坐标及三角面的控制点索引。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

<a id="evaluation"></a>

## 坐标变换与曲面求值

### `cpgeo_reference_to_uv`

```c
CPGEO_API cpgeo_status cpgeo_reference_to_uv(const double* p_reference_points, size_t p_point_count,
    double* p_out_uv_points);
```

**功能**　将参考球查询点投影到固定 UV 参数图。投影公式为 `u = 2x/(1-z)`、`v = 2y/(1-z)`。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_reference_points` | 输入 | `const double*` | 参考球查询点坐标，形状为 `[p_point_count,3]`，每行是单位向量。 |
| `p_point_count` | 输入 | `size_t` | 查询点数，同时决定各输出数组的首维长度。 |
| `p_out_uv_points` | 输出 | `double*` | 调用方分配的 UV 坐标数组 `[p_point_count,2]`，按查询点顺序写入。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`。输入包含北极 `(0,0,1)` 时返回 `CPGEO_INVALID_ARGUMENT`。

### `cpgeo_uv_to_reference`

```c
CPGEO_API cpgeo_status cpgeo_uv_to_reference(const double* p_uv_points, size_t p_point_count,
    cpgeo_evaluation_result p_reference_output);
```

**功能**　将 UV 查询点映射到单位参考球，可同时计算参考球坐标对 u、v 的导数。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_uv_points` | 输入 | `const double*` | UV 查询点坐标，形状为 `[p_point_count,2]`，每行按 u、v 排列。 |
| `p_point_count` | 输入 | `size_t` | 查询点数，同时决定各输出数组的首维长度。 |
| `p_reference_output` | 输出 | `cpgeo_evaluation_result` | 按值传入缓冲区描述符。`m_positions` 接收参考球坐标 `[p_point_count,3]`，`m_first`、`m_second` 按最高阶连续提供，分别接收一阶、二阶 UV 导数。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

### `cpgeo_surface_evaluate_reference`

```c
CPGEO_API cpgeo_status cpgeo_surface_evaluate_reference(const cpgeo_surface *p_surface,
    const double *p_reference_points, size_t p_point_count, cpgeo_evaluation_result p_result);
```

**功能**　在单位球上查询物理位置及截至指定阶数的固定 UV 导数。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_surface` | 输入 | `const cpgeo_surface*` | 当前曲面句柄。 |
| `p_reference_points` | 输入 | `const double*` | 单位球查询点 `[p_point_count,3]`。 |
| `p_point_count` | 输入 | `size_t` | 查询点数，即结果数组的行数。 |
| `p_result` | 输出 | `cpgeo_evaluation_result` | 调用方按最高阶连续提供结果缓冲区。[字段约定](#type-evaluation_result) |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，缓冲区组合错误返回 `CPGEO_INVALID_ARGUMENT`。北极支持零阶位置查询，包含北极的导数查询返回 `CPGEO_INVALID_ARGUMENT`。

### `cpgeo_surface_evaluate_uv`

```c
CPGEO_API cpgeo_status cpgeo_surface_evaluate_uv(const cpgeo_surface *p_surface,
    const double *p_uv_points, size_t p_point_count, cpgeo_evaluation_result p_result);
```

**功能**　在固定 UV 参数图上查询物理位置及截至指定阶数的固定 UV 导数。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_surface` | 输入 | `const cpgeo_surface*` | 当前曲面句柄。 |
| `p_uv_points` | 输入 | `const double*` | 固定 UV 参数图查询点 `[p_point_count,2]`。 |
| `p_point_count` | 输入 | `size_t` | 查询点数，即结果数组的行数。 |
| `p_result` | 输出 | `cpgeo_evaluation_result` | 调用方按最高阶连续提供结果缓冲区。[字段约定](#type-evaluation_result) |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，缓冲区组合错误返回 `CPGEO_INVALID_ARGUMENT`。

<a id="basis"></a>

## 基函数权重

### `cpgeo_surface_basis_reference`

```c
CPGEO_API cpgeo_status cpgeo_surface_basis_reference(const cpgeo_surface *p_surface,
    const double *p_reference_points, size_t p_point_count, cpgeo_basis_order p_order,
    const cpgeo_basis_value **p_out_basis);
```

**功能**　按参考球单位向量计算归一化权重及截至指定阶数的固定 UV 导数。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_surface` | 输入 | `const cpgeo_surface*` | 当前曲面句柄。 |
| `p_reference_points` | 输入 | `const double*` | 参考球单位向量数组 `[p_point_count,3]`，空批次可传 `NULL`。 |
| `p_point_count` | 输入 | `size_t` | 查询点数，即结果的 CSR 行数。 |
| `p_order` | 输入 | `cpgeo_basis_order` | 请求的最高阶数。[枚举值](#type-basis_order) |
| `p_out_basis` | 输出 | `const cpgeo_basis_value**` | 接收库分配的只读结果。所有阶次由 `cpgeo_basis_value_destroy` 一次释放。[字段约定](#type-basis_value) |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，无效阶数返回 `CPGEO_INVALID_ARGUMENT`。北极支持零阶权重查询，在北极请求导数返回 `CPGEO_INVALID_ARGUMENT`。

### `cpgeo_surface_basis_uv`

```c
CPGEO_API cpgeo_status cpgeo_surface_basis_uv(const cpgeo_surface *p_surface,
    const double *p_uv_points, size_t p_point_count, cpgeo_basis_order p_order,
    const cpgeo_basis_value **p_out_basis);
```

**功能**　按固定参数图 UV 坐标计算归一化权重及截至指定阶数的固定 UV 导数。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_surface` | 输入 | `const cpgeo_surface*` | 当前曲面句柄。 |
| `p_uv_points` | 输入 | `const double*` | 固定参数图 UV 坐标数组 `[p_point_count,2]`，空批次可传 `NULL`。 |
| `p_point_count` | 输入 | `size_t` | 查询点数，即结果的 CSR 行数。 |
| `p_order` | 输入 | `cpgeo_basis_order` | 请求的最高阶数。[枚举值](#type-basis_order) |
| `p_out_basis` | 输出 | `const cpgeo_basis_value**` | 接收库分配的只读结果。所有阶次由 `cpgeo_basis_value_destroy` 一次释放。[字段约定](#type-basis_value) |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，无效阶数返回 `CPGEO_INVALID_ARGUMENT`。

### `cpgeo_basis_value_destroy`

```c
CPGEO_API void cpgeo_basis_value_destroy(const cpgeo_basis_value* p_basis);
```

**功能**　释放基函数查询结果及其索引和数值数组。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_basis` | 输入 | `const cpgeo_basis_value*` | 任一阶参考球或 UV 基函数查询返回的结果。接受 `NULL`。 |

**返回值**　`void`。

<a id="sampling"></a>

## 网格采样与曲面重建

### `cpgeo_triangulate_reference`

```c
CPGEO_API cpgeo_status cpgeo_triangulate_reference(const double *p_nodes, size_t p_node_count,
                                                   const cpgeo_mesh **p_out_mesh);
```

**功能**　在单位参考球上建立朝外的闭合三角网格，顶点沿用输入顺序。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_nodes` | 输入 | `const double *` | 球面节点坐标 `[p_node_count,3]`，节点互异，凸包包围球心。 |
| `p_node_count` | 输入 | `size_t` | 球面节点数，最小值为 4。 |
| `p_out_mesh` | 输出 | `const cpgeo_mesh **` | 闭合参考网格，使用 `cpgeo_mesh_destroy` 释放。 |

**返回值**　成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

### `cpgeo_optimize_mesh_edges`

```c
CPGEO_API cpgeo_status cpgeo_optimize_mesh_edges(const cpgeo_mesh *p_mesh, size_t p_max_iterations,
                                                 const cpgeo_mesh **p_out_mesh);
```

**功能**　通过内部边翻转减小相邻物理三角形的最大内角。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `const cpgeo_mesh *` | 物理空间的有向三角网格。 |
| `p_max_iterations` | 输入 | `size_t` | 翻边扫描轮数上限。 |
| `p_out_mesh` | 输出 | `const cpgeo_mesh **` | 顶点顺序与输入相同的结果网格，使用 `cpgeo_mesh_destroy` 释放。 |

**返回值**　成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

### `cpgeo_surface_sample_reference_mesh`

```c
CPGEO_API cpgeo_status cpgeo_surface_sample_reference_mesh(const cpgeo_surface* p_surface,
    const cpgeo_sampling_options* p_options, const double* p_initial_nodes, size_t p_node_count,
    size_t p_fixed_count, const cpgeo_mesh** p_out_mesh);
```

**功能**　在单位参考球上生成三角网格，供后续曲面求值使用。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_surface` | 输入 | `const cpgeo_surface*` | 供本次查询读取的曲面句柄。 |
| `p_options` | 输入 | `const cpgeo_sampling_options*` | 采样选项，指定物理目标边长和平滑轮数。传 `NULL` 表示采用 `CPGEO_SAMPLING_OPTIONS_INIT` 的默认值。 |
| `p_initial_nodes` | 输入 | `const double*` | 采样种子的参考球坐标 `[p_node_count,3]`。传 `NULL` 且 `p_node_count = 0` 表示采用曲面当前的参考球节点。 |
| `p_node_count` | 输入 | `size_t` | 显式传入的采样种子数。 |
| `p_fixed_count` | 输入 | `size_t` | 固定种子数。在实际使用的种子序列中，前 `p_fixed_count` 个种子保留参考球坐标及索引。 |
| `p_out_mesh` | 输出 | `const cpgeo_mesh**` | 接收库分配的只读采样网格。顶点采用参考球坐标，三角面存储该网格的顶点索引。使用 `cpgeo_mesh_destroy` 释放。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

### `cpgeo_surface_sample_mesh`

```c
CPGEO_API cpgeo_status cpgeo_surface_sample_mesh(const cpgeo_surface* p_surface,
    const cpgeo_sampling_options* p_options, const double* p_initial_nodes, size_t p_node_count,
    size_t p_fixed_count, const cpgeo_mesh** p_out_mesh);
```

**功能**　生成物理空间的采样网格。相同曲面与采样选项、相同种子序列及固定种子数对应相同的参考球网格连接关系。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_surface` | 输入 | `const cpgeo_surface*` | 供本次查询读取的曲面句柄。 |
| `p_options` | 输入 | `const cpgeo_sampling_options*` | 采样选项，指定物理目标边长和平滑轮数。传 `NULL` 表示采用 `CPGEO_SAMPLING_OPTIONS_INIT` 的默认值。 |
| `p_initial_nodes` | 输入 | `const double*` | 采样种子的参考球坐标 `[p_node_count,3]`。传 `NULL` 且 `p_node_count = 0` 表示采用曲面当前的参考球节点。 |
| `p_node_count` | 输入 | `size_t` | 显式传入的采样种子数。 |
| `p_fixed_count` | 输入 | `size_t` | 固定种子数。在实际使用的种子序列中，前 `p_fixed_count` 个种子保留参考球坐标及索引。 |
| `p_out_mesh` | 输出 | `const cpgeo_mesh**` | 接收库分配的只读采样网格。顶点采用物理空间坐标，三角面存储该网格的顶点索引。使用 `cpgeo_mesh_destroy` 释放。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

### `cpgeo_mesh_destroy`

```c
CPGEO_API void cpgeo_mesh_destroy(const cpgeo_mesh* p_mesh);
```

**功能**　释放采样网格的顶点、三角面及顶层对象。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `const cpgeo_mesh*` | 由 `cpgeo_surface_sample_reference_mesh` 或 `cpgeo_surface_sample_mesh` 返回的顶层采样网格。接受 `NULL`。 |

**返回值**　`void`。调用结束后，该对象及其所属数组的生命周期结束。

### `cpgeo_surface_reconstruct`

```c
CPGEO_API cpgeo_status cpgeo_surface_reconstruct(cpgeo_surface* p_surface,
    const cpgeo_reconstruction_options* p_options, const int32_t* p_fixed_control_indices,
    size_t p_fixed_count, int32_t* p_out_new_indices);
```

**功能**　重新分布控制点、构建新的控制网格，并按选项将新控制点拟合到原曲面。指定的固定控制点保留物理坐标，原有对称分组在提交后清空。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_surface` | 输入/输出 | `cpgeo_surface*` | 待更新的曲面句柄。成功后通过同一句柄访问更新后的模型。 |
| `p_options` | 输入 | `const cpgeo_reconstruction_options*` | 重建选项，包括采样选项、控制点匹配开关及正则化权重。传 `NULL` 表示采用 `CPGEO_RECONSTRUCTION_OPTIONS_INIT` 的默认值。 |
| `p_fixed_control_indices` | 输入 | `const int32_t*` | 重建前控制网格中的固定控制点索引数组 `[p_fixed_count]`。 |
| `p_fixed_count` | 输入 | `size_t` | 固定控制点数。取 0 时，两个索引数组均可传 `NULL`。 |
| `p_out_new_indices` | 输出 | `int32_t*` | 调用方分配的索引数组 `[p_fixed_count]`。第 i 项为第 i 个固定控制点在新控制网格中的索引，供下一轮重建使用。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

<a id="symmetry"></a>

## 对称处理

给定生成元后，内核枚举有限群，按完整面和实际边界连通关系选取主区域。内部小区域与细颈参与保留检查，局部条带宽度由拓扑保护确定。复制控制点时直接记录主点、目标点和变换编号。镜面接口与同源镜像边界配对，旋转接口与相邻扇区的逆向边界配对；多条通路采用最小费用一一匹配。交口采用临时 harmonic 圆盘及共享四边形参数块，最终连接沿用真实保留控制点。候选条带宽度依次为 `0.18、0.09、0、0.36、0.54 × m_spacing`，相同源控制点集合共享求解记录。切缝判定距离为 `1e-8 × m_spacing`，覆盖镜面、扇区边界及旋转轴。位于切缝的输入点及固定标记统一移除，严格模式校验其余固定点轨道。预览和提交采用相同的候选构造与对应表。

### `cpgeo_symmetry_mirror_axis`

```c
CPGEO_API cpgeo_status cpgeo_symmetry_mirror_axis(cpgeo_axis p_axis, double p_offset,
                                                     double *p_out_generator);
```

**功能**　生成坐标镜面的齐次反射矩阵。指定轴为镜面法向，X 对应 YZ 平面，Y 对应 XZ 平面，Z 对应 XY 平面。偏置为对应坐标分量的值。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_axis` | 输入 | `cpgeo_axis` | 镜面法向所属坐标轴。 |
| `p_offset` | 输入 | `double` | 平面坐标，单位为模型长度。 |
| `p_out_generator` | 输出 | `double*` | 调用方分配的行优先数组 [4,4]。 |

**返回值**　成功返回 `CPGEO_OK`，参数及矩阵系数范围错误返回 `CPGEO_INVALID_ARGUMENT`。

### `cpgeo_symmetry_mirror_plane`

```c
CPGEO_API cpgeo_status cpgeo_symmetry_mirror_plane(const double *p_normal, double p_offset,
                                                      double *p_out_generator);
```

**功能**　生成任意平面的齐次反射矩阵。平面方程为 dot(unit(normal), position) = offset，输入法向在内核归一化。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_normal` | 输入 | `const double*` | 有限、非零的法向 [3]。 |
| `p_offset` | 输入 | `double` | 沿单位法向从原点量取的有符号距离，单位为模型长度。 |
| `p_out_generator` | 输出 | `double*` | 调用方分配的行优先数组 [4,4]。 |

**返回值**　成功返回 `CPGEO_OK`，参数及矩阵系数范围错误返回 `CPGEO_INVALID_ARGUMENT`。

### `cpgeo_symmetry_rotation_axis`

```c
CPGEO_API cpgeo_status cpgeo_symmetry_rotation_axis(cpgeo_axis p_axis, const double *p_point,
                                                        size_t p_periods, double *p_out_generator);
```

**功能**　生成绕坐标轴方向旋转的一个周期。转角为 2π / p_periods，正向采用右手定则。轴上一点决定轴的位置。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_axis` | 输入 | `cpgeo_axis` | 旋转轴的正方向。 |
| `p_point` | 输入 | `const double*` | 旋转轴上一点的物理坐标 [3]，NULL 选取原点。 |
| `p_periods` | 输入 | `size_t` | 整周等分数，至少为 2。 |
| `p_out_generator` | 输出 | `double*` | 调用方分配的行优先数组 [4,4]。 |

**返回值**　成功返回 `CPGEO_OK`，参数及矩阵系数范围错误返回 `CPGEO_INVALID_ARGUMENT`。

### `cpgeo_symmetry_rotation`

```c
CPGEO_API cpgeo_status cpgeo_symmetry_rotation(const double *p_direction, const double *p_point,
                                                  size_t p_periods, double *p_out_generator);
```

**功能**　生成绕任意物理轴旋转的一个周期。轴由方向和轴上一点确定，转角为 2π / p_periods，方向采用右手定则。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_direction` | 输入 | `const double*` | 有限、非零的轴方向 [3]，内核自动归一化。 |
| `p_point` | 输入 | `const double*` | 旋转轴上一点的物理坐标 [3]，NULL 选取原点。 |
| `p_periods` | 输入 | `size_t` | 整周等分数，至少为 2。 |
| `p_out_generator` | 输出 | `double*` | 调用方分配的行优先数组 [4,4]。 |

**返回值**　成功返回 `CPGEO_OK`，参数及矩阵系数范围错误返回 `CPGEO_INVALID_ARGUMENT`。

辅助函数返回单个生成元。多个生成元按 [N,4,4] 连续排列后交给对称接口，内核计算其复合变换。

```c
double generators[3][16];
cpgeo_status status = cpgeo_symmetry_mirror_axis(CPGEO_AXIS_Y, 0., generators[0]);
if (status != CPGEO_OK) return status;
status = cpgeo_symmetry_mirror_axis(CPGEO_AXIS_Z, 40., generators[1]);
if (status != CPGEO_OK) return status;
status = cpgeo_symmetry_rotation_axis(CPGEO_AXIS_Z, NULL, 6, generators[2]);
if (status != CPGEO_OK) return status;

cpgeo_symmetry_group group = CPGEO_SYMMETRY_GROUP_INIT;
group.m_generators = &generators[0][0];
group.m_generator_count = 3;
group.m_spacing = 1.;
return cpgeo_surface_symmetry_apply(surface, &group);
```

Python 辅助函数调用相同的 C 接口，返回独立 NumPy 矩阵。

```python
from cpgeo import symmetry_mirror, symmetry_rotation

generators = [
    symmetry_mirror("xz"),
    symmetry_mirror("xy", offset=40.),
    symmetry_rotation("z", periods=6),
]
result = surface.symmetry(
    generators, seed_size=1., apply=True,
    min_triangle_angle_degrees=.1, max_normal_angle_degrees=150.,
)

oblique_plane = symmetry_mirror([1., 1., 0.], offset=2.)
shifted_axis = symmetry_rotation([1., 2., 3.], periods=4, point=[2., -1., 0.])
```

`symmetry_mirror` 的 `plane` 参数接受坐标平面名称或三分量法向，`offset` 始终采用沿单位法向的模型长度。`symmetry_rotation` 的 `axis` 参数接受轴名称或三分量方向，`point` 默认为原点。主区域由 `m_primary_direction` 指定。

闭合流形、面绕序、正面积和新增接缝三维相交检查构成网格有效性条件。最小内角与相邻法向夹角使用度数，作为有限软罚项参与物理空间的质量评分。补缝、网络优化及翻边共同使用[统一网格质量标准](cpp_kernel.md#mesh-quality-standard)：面项采用最小角倒数平方、角度目标及相对间距的长边软代价，邻面项采用单位法向差及近反折增强代价。目标间距沿用 `m_spacing`，同一内部邻面关系累计一次。长条带分成共用真实边界端点的小矩形圆盘块。条带和交口共同组成初始网络，再由重叠 harmonic 圆盘片及区间 DP 改善跨区域连接。小圆盘采用根三角形状态累计相邻法向代价。重复占边和三维内部相交触发局部排除与重求，每片最多八次修复；恢复候选保持相同评分及软目标。共用控制点的三角形同样参与额外相交检查。闭环按物理位置排序保留最多三个相位，镜面同源闭环直接采用复制对应相位。固定控制点坐标逐值保留，跨切口固定面优先参与复用候选，随后参与重缝候选。切割与复制阶段在各副本中保留主区域内部完整原面。补缝结束后，对完整控制网格调用现有翻边算法，统一优化主区域内部与接缝的连接；控制点坐标及对应表保持原值。候选验收后统一提交；有效候选为空时返回 `CPGEO_NUMERICAL_FAILURE`，原曲面状态保持调用前版本。

### `cpgeo_surface_symmetry_preview`

```c
CPGEO_API cpgeo_status cpgeo_surface_symmetry_preview(const cpgeo_surface *p_surface,
    const cpgeo_symmetry_group *p_group, const cpgeo_symmetric_mesh **p_out_mesh);
```

**功能**　生成独立的候选网格和对应表，曲面保持调用前的状态。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_surface` | 输入 | `const cpgeo_surface*` | 源曲面句柄。 |
| `p_group` | 输入 | `const cpgeo_symmetry_group*` | 有限群生成元、主区域方向、控制点间距及固定点策略。 |
| `p_out_mesh` | 输出 | `const cpgeo_symmetric_mesh**` | 接收库分配的预览结果。通过 `cpgeo_symmetric_mesh_destroy` 释放。失败值为 `NULL`。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`。

### `cpgeo_surface_symmetry_apply`

```c
CPGEO_API cpgeo_status cpgeo_surface_symmetry_apply(cpgeo_surface *p_surface, const cpgeo_symmetry_group *p_group);
```

**功能**　一次提交控制网格、参考参数化和控制点对应关系。更新后的网格及对应表由 `cpgeo_snapshot_create` 读取。失败保留原曲面。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_surface` | 输入/输出 | `cpgeo_surface*` | 接收新几何状态的曲面句柄。 |
| `p_group` | 输入 | `const cpgeo_symmetry_group*` | 同预览接口的群参数。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`。

### `cpgeo_symmetric_mesh_destroy`

```c
CPGEO_API void cpgeo_symmetric_mesh_destroy(const cpgeo_symmetric_mesh* p_mesh);
```

**功能**　释放对称预览结果，包括预览网格和对称对应表。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `const cpgeo_symmetric_mesh*` | 由 `cpgeo_surface_symmetry_preview` 返回的顶层预览结果。接受 `NULL`。 |

**返回值**　`void`。调用结束后，该对象及其所属数组的生命周期结束。

<a id="spline"></a>

## B 样条拟合

### `cpgeo_surface_fit_spline_patches`

```c
CPGEO_API cpgeo_status cpgeo_surface_fit_spline_patches(const cpgeo_surface* p_surface,
    const cpgeo_fit_options* p_options, const cpgeo_spline_fit** p_out_fit);
```

**功能**　将连续曲面拟合为分片双三次 B 样条，给出每个面片的控制网格、节点分段及整次拟合的采样误差。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_surface` | 输入 | `const cpgeo_surface*` | 供本次查询读取的曲面句柄。 |
| `p_options` | 输入 | `const cpgeo_fit_options*` | 拟合选项，包括位置误差容限、每轴分段上限和每片目标参考球节点数。传 `NULL` 表示采用 `CPGEO_FIT_OPTIONS_INIT` 的默认值。 |
| `p_out_fit` | 输出 | `const cpgeo_spline_fit**` | 接收库分配的只读拟合结果。使用 `cpgeo_spline_fit_destroy` 释放。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

### `cpgeo_spline_fit_destroy`

```c
CPGEO_API void cpgeo_spline_fit_destroy(const cpgeo_spline_fit* p_fit);
```

**功能**　释放B 样条拟合结果及全部面片数据。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `p_fit` | 输入 | `const cpgeo_spline_fit*` | 由 `cpgeo_surface_fit_spline_patches` 返回的拟合结果。接受 `NULL`。 |

**返回值**　`void`。调用结束后，该对象及其所属数组的生命周期结束。

<a id="status"></a>

## 状态码与并发约定

操作函数直接返回 `cpgeo_status`。发生错误时，曲面保留调用前的状态，输出对象指针置为 `NULL`。调用方输出数组仅在成功返回后读取。

| 状态码 | 含义 |
| --- | --- |
| `CPGEO_OK` | 调用成功 |
| `CPGEO_INVALID_ARGUMENT` | 参数校验错误 |
| `CPGEO_NUMERICAL_FAILURE` | 数值计算失败 |
| `CPGEO_OUT_OF_MEMORY` | 内存分配失败 |
| `CPGEO_BACKEND_UNAVAILABLE` | 保留的后端不可用状态码 |
| `CPGEO_IO_ERROR` | 文件读写错误 |
| `CPGEO_INTERNAL_ERROR` | 库内部错误 |

各曲面句柄可独立使用。同一曲面支持并发只读调用，写操作独占。每个并发调用使用各自的输出数组。对象释放须在相关调用全部结束后进行。

输入数组的借用期为本次调用，元素数为 0 时可传 `NULL`。各结果对象由库分配，调用方使用配套释放函数释放一次，内部数组随对象释放。释放函数接受 `NULL`。

<a id="example"></a>

## STEP 导出示例（Python）

从仓库安装 `python -m pip install '.[step]'` 后，Python 接口通过 OCP 将拟合面片按毫米写成闭合实体。

```python
from cpgeo import CPGEO

with CPGEO.load("surface.npz") as surface:
    with surface.fit_spline_patches(tolerance=0.01) as fit:
        fit.write_step("surface.stp")
```
