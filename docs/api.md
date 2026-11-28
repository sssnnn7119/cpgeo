# CPGEO 曲面 API 参考

本手册对应 C ABI 第 1 版。C 和 C++ 调用方通过 `#include <cpgeo.h>` 引入公开声明。当前版本处于接口定义阶段。[公共头文件](../include/cpgeo.h)

<a id="types"></a>

## 公共 C 类型

下表按用途列出类型。各条目给出 `cpgeo.h` 的声明及字段约定。[函数索引](#functions)

| 类别 | 类型 |
| --- | --- |
| 曲面基础类型 | [`cpgeo_mesh`](#type-mesh)、[`cpgeo_surface`](#type-surface)、[`cpgeo_status`](#type-status)、[`cpgeo_surface_options`](#type-surface_options)、[`cpgeo_snapshot`](#type-snapshot) |
| 对称处理 | [`cpgeo_symmetry_mirror_options`](#type-symmetry_mirror_options)、[`cpgeo_symmetry_rotational_options`](#type-symmetry_rotational_options)、[`cpgeo_symmetry_map`](#type-symmetry_map)、[`cpgeo_symmetric_mesh`](#type-symmetric_mesh) |
| 曲面求值与基函数权重 | [`cpgeo_evaluation_output`](#type-evaluation_output)、[`cpgeo_basis_value`](#type-basis_value) |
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

参数表中的方向表示数据流向。**输入**由调用方提供，**输出**由函数写入，**输入/输出**表示通过已有句柄更新曲面状态。缓冲区描述符按值传递时，“输出”指其成员指向的数组。形状采用行优先顺序，索引从零开始。模型的物理坐标和长度采用模型单位，STEP 导出采用毫米。

计数和查询点的条目偏移量采用 `size_t`，顶点索引采用 `int32_t`，坐标和权重采用 `double`。选项指针传 `NULL` 表示采用整组默认值。定制选项时可先使用对应的初始化宏，再设置字段。

### 曲面基础类型

<a id="type-mesh"></a>

#### `cpgeo_mesh`　三角网格

```c
typedef struct cpgeo_mesh {
    size_t vertex_count;
    const double* vertices;     /* [vertex_count,3] */
    size_t triangle_count;
    const int32_t* triangles;   /* [triangle_count,3] vertex indices */
} cpgeo_mesh;
```

顶点坐标与三角面顶点索引。作为控制网格输入时，数组由调用方持有，顶点采用物理坐标。作为采样结果返回时，库持有数组，顶点所在空间由采样函数决定。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `vertex_count` | `size_t` | 顶点数 V。 |
| `vertices` | `const double*` | `[V,3]`。第 i 个顶点的三个坐标从 `vertices[3*i]` 开始。 |
| `triangle_count` | `size_t` | 三角面数 F。 |
| `triangles` | `const int32_t*` | `[F,3]`。第 j 个三角面的三个顶点索引从 `triangles[3*j]` 开始，每项取值范围为 `[0,V)`。 |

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
    size_t influence_count; /* 1 <= count < number of control points */
    size_t max_threads;     /* 0 runtime default, 1 serial, else per-call cap */
} cpgeo_surface_options;
#define CPGEO_SURFACE_OPTIONS_INIT {20, 0}
```

控制参考球节点的影响邻域和单次操作的线程数。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `influence_count` | `size_t` | 参考球节点影响邻域的大小，默认 20。范围为 `1 <= influence_count < V`，V 为控制点数。 |
| `max_threads` | `size_t` | 单次操作的线程数上限。0 表示采用运行时配置，1 表示串行，大于 1 的值指定上限。 |

<a id="type-snapshot"></a>

#### `cpgeo_snapshot`　曲面快照

```c
typedef struct cpgeo_snapshot {
    cpgeo_mesh control_mesh;
    const double* reference_nodes; /* [control_mesh.vertex_count,3] */
    const double* thresholds;      /* [control_mesh.vertex_count] */
    cpgeo_symmetry_map symmetry;
    cpgeo_surface_options options;
} cpgeo_snapshot;
```

记录同一时刻的曲面数据。`cpgeo_snapshot_create` 创建独立快照，内部数组由库持有，随 `cpgeo_snapshot_destroy` 一并释放。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `control_mesh` | `cpgeo_mesh` | 当前控制网格，顶点为物理空间的控制点。 |
| `reference_nodes` | `const double*` | `[V,3]`，第 i 行为第 i 个控制点对应的参考球节点坐标，V 为控制点数。 |
| `thresholds` | `const double*` | `[V]`，第 i 项为第 i 个参考球节点的影响阈值。 |
| `symmetry` | `cpgeo_symmetry_map` | 当前控制网格的[对称对应表](#type-symmetry_map)。 |
| `options` | `cpgeo_surface_options` | 曲面当前的构建选项。 |

### 对称处理

<a id="type-symmetry_mirror_options"></a>

#### `cpgeo_symmetry_mirror_options`　镜面对称选项

```c
enum { CPGEO_PLANE_XY = 0, CPGEO_PLANE_XZ = 1, CPGEO_PLANE_YZ = 2 };
typedef struct cpgeo_symmetry_mirror_options {
    int32_t plane;
    double plane_offset;
    int32_t keep_positive; /* 1 retains the positive side, 0 the negative */
} cpgeo_symmetry_mirror_options;
#define CPGEO_SYMMETRY_MIRROR_OPTIONS_INIT {CPGEO_PLANE_YZ, 0.0, 1}
```

定义物理空间中的镜面位置和保留侧。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `plane` | `int32_t` | 镜面方向，可取 `CPGEO_PLANE_XY`、`CPGEO_PLANE_XZ` 或 `CPGEO_PLANE_YZ`（默认）。 |
| `plane_offset` | `double` | 镜面沿正法向的偏移量，默认 0，采用模型单位。例如 YZ 镜面的位置为 `x = plane_offset`。 |
| `keep_positive` | `int32_t` | 镜面的保留侧。1 保留正侧（默认），0 保留负侧。 |

<a id="type-symmetry_rotational_options"></a>

#### `cpgeo_symmetry_rotational_options`　旋转对称选项

```c
typedef struct cpgeo_symmetry_rotational_options {
    size_t periods; /* rotation about the physical Z axis */
} cpgeo_symmetry_rotational_options;
#define CPGEO_SYMMETRY_ROTATIONAL_OPTIONS_INIT {2}
```

指定绕物理 Z 轴的旋转周期数。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `periods` | `size_t` | 一周的旋转周期数，默认 2。相邻周期之间的转角为 `360° / periods`。 |

<a id="type-symmetry_map"></a>

#### `cpgeo_symmetry_map`　对称对应表

```c
typedef struct cpgeo_symmetry_map {
    size_t row_count;
    size_t column_count;        /* 2 for mirror, periods for rotation, 0 if absent */
    const int32_t* control_point_indices; /* [group,member], indexes vertices of the associated control mesh */
} cpgeo_symmetry_map;
```

每行记录一组对称控制点。在曲面快照中，控制点编号引用 `cpgeo_snapshot.control_mesh` 的顶点。对称预览中的编号引用 `cpgeo_symmetric_mesh.mesh` 的顶点。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `row_count` | `size_t` | 对称分组数。 |
| `column_count` | `size_t` | 每组控制点数。镜面对称为 2，旋转对称为 `periods`，空分组为 0。 |
| `control_point_indices` | `const int32_t*` | 形状为 `[row_count,column_count]`。第 g 组第 m 个成员的控制点编号为 `control_point_indices[g * column_count + m]`，组号和成员号均从 0 开始。 |

例如，镜面对称表中的一行 `{7, 19}` 表示该控制网格中 7 号和 19 号控制点互为镜像。

<a id="type-symmetric_mesh"></a>

#### `cpgeo_symmetric_mesh`　对称预览结果

```c
typedef struct cpgeo_symmetric_mesh {
    cpgeo_mesh mesh;
    cpgeo_symmetry_map correspondence;
} cpgeo_symmetric_mesh;
```

由 `cpgeo_surface_symmetry_mirror_preview` 或 `cpgeo_surface_symmetry_rotational_preview` 创建，通过 `cpgeo_symmetric_mesh_destroy` 释放。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `mesh` | `cpgeo_mesh` | 候选对称控制网格，顶点采用物理坐标。 |
| `correspondence` | `cpgeo_symmetry_map` | 预览网格的对称对应表。 |

### 曲面求值与基函数权重

<a id="type-evaluation_output"></a>

#### `cpgeo_evaluation_output`　求值缓冲区

```c
typedef struct cpgeo_evaluation_output {
    double* positions; /* [point_count,3] */
    double* first;     /* [point_count,3,2] */
    double* second;    /* [point_count,3,2,2] */
} cpgeo_evaluation_output;
```

按值传入的输出描述符。三个成员均指向调用方提供的独立缓冲区。N 为查询点数。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `positions` | `double*` | `[N,3]`，N 大于 0 时必填。`cpgeo_uv_to_reference` 写入参考球坐标。 |
| `first` | `double*` | `[N,3,2]`，三个坐标分量对 u、v 的一阶导数。例如 `first[i,2,0]` 表示第 i 个输出点的 Z 分量对 u 的导数。可传 `NULL`。 |
| `second` | `double*` | `[N,3,2,2]`，三个坐标分量对 u、v 的二阶导数。可传 `NULL`。 |

<a id="type-basis_value"></a>

#### `cpgeo_basis_value`　基函数查询结果

```c
typedef struct cpgeo_basis_value {
    size_t query_count;
    size_t nonzero_count;
    const size_t* query_point_offsets; /* [query_count+1] */
    const int32_t* control_indices;    /* [nonzero_count] */
    const double* value;               /* K = nonzero_count: [K], [K,2] or [K,2,2] */
} cpgeo_basis_value;
```

参考球和 UV 坐标下的基函数查询均返回此类型。调用的函数决定 `value` 的阶数与形状。结果通过 `cpgeo_basis_value_destroy` 释放。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `query_count` | `size_t` | 查询点数 N，即权重矩阵行数。 |
| `nonzero_count` | `size_t` | 稀疏条目总数 K。 |
| `query_point_offsets` | `const size_t*` | `[N+1]`，首项为 0，末项为 K。下标 i 是查询点编号。该点的稀疏条目从 `query_point_offsets[i]` 开始，到 `query_point_offsets[i+1]` 之前结束。 |
| `control_indices` | `const int32_t*` | `[K]`，各条目对应的控制点索引。 |
| `value` | `const double*` | 按 CSR 条目顺序连续存放的数值。下表中的 j 为稀疏条目索引。 |

| 查询阶数 | 数组形状 | 条目 j 对应的数值 |
| --- | --- | --- |
| 零阶 | `[K]` | `value[j]` 为基函数权重。对一个查询点的全部条目求和 `value[j] * control_points[control_indices[j]]`，得到其物理位置。 |
| 一阶 | `[K,2]` | 从 `value[2*j]` 起依次为 u、v 偏导数。 |
| 二阶 | `[K,2,2]` | 从 `value[4*j]` 起依次为 uu、uv、vu、vv 偏导数。 |

例如，`query_point_offsets = {0, 2, 5}` 表示查询点 0 使用条目 0、1，查询点 1 使用条目 2、3、4。每个条目 j 对应的控制点编号为 `control_indices[j]`。

### 网格采样与曲面重建

<a id="type-sampling_options"></a>

#### `cpgeo_sampling_options`　网格采样选项

```c
typedef struct cpgeo_sampling_options {
    double seed_size;       /* target physical edge length in model units */
    size_t smoothing_sweeps;
} cpgeo_sampling_options;
#define CPGEO_SAMPLING_OPTIONS_INIT {1.0, 10}
```

控制采样网格的物理目标边长和平滑轮数。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `seed_size` | `double` | 物理空间的目标边长，默认 1.0，采用模型单位。 |
| `smoothing_sweeps` | `size_t` | 平滑轮数，默认 10。取 0 表示仅进行采样种子的插入与删除。 |

<a id="type-reconstruction_options"></a>

#### `cpgeo_reconstruction_options`　曲面重建选项

```c
typedef struct cpgeo_reconstruction_options {
    cpgeo_sampling_options sampling;
    int32_t fit_controls;   /* 0 skips matching, 1 enables it */
    double matching_alpha;  /* >= 0 when matching */
} cpgeo_reconstruction_options;
#define CPGEO_RECONSTRUCTION_OPTIONS_INIT {CPGEO_SAMPLING_OPTIONS_INIT, 1, 0.1}
```

组合网格采样与控制点拟合参数。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `sampling` | `cpgeo_sampling_options` | 重建所用的采样选项，默认采用 `CPGEO_SAMPLING_OPTIONS_INIT`。 |
| `fit_controls` | `int32_t` | 1 启用控制点拟合（默认），0 跳过拟合。 |
| `matching_alpha` | `double` | 位移正则项权重，默认 0.1。启用拟合时取值大于或等于 0，取 0 对应普通最小二乘拟合。 |

### B 样条拟合

<a id="type-fit_options"></a>

#### `cpgeo_fit_options`　B 样条拟合选项

```c
typedef struct cpgeo_fit_options {
    double tolerance;       /* maximum sampled distance in model units */
    size_t max_spans;       /* per patch axis, in [1,128] */
    size_t target_nodes;
} cpgeo_fit_options;
#define CPGEO_FIT_OPTIONS_INIT {0.01, 64, 64}
```

控制面片分布、分段上限及采样位置误差。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `tolerance` | `double` | 验证采样点上的最大位置误差容限，默认 0.01，采用模型单位。 |
| `max_spans` | `size_t` | 每个面片沿每个参数轴的分段上限，范围为 1–128，默认 64。 |
| `target_nodes` | `size_t` | 每个初始面片的目标参考球节点数，默认 64。 |

<a id="type-spline_patch"></a>

#### `cpgeo_spline_patch`　B 样条面片

```c
typedef struct cpgeo_spline_patch {
    size_t u_break_count;
    const double* u_breaks;
    size_t v_break_count;
    const double* v_breaks;
    const double* poles;  /* [u_break_count+2,v_break_count+2,3] */
    int32_t root_face;    /* +X,-X,+Y,-Y,+Z,-Z in chart coordinates */
    double bounds[4];     /* u_min,u_max,v_min,v_max within root face */
    size_t source_node_count;
} cpgeo_spline_patch;
```

单个双三次 B 样条面片，由所属拟合结果持有。每轴分段值在 [0,1] 上严格递增，含 0 和 1。端点重数为 4，内部节点重数为 1。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `u_break_count` | `size_t` | u 轴分段值个数。 |
| `u_breaks` | `const double*` | `[u_break_count]`，u 轴分段值。 |
| `v_break_count` | `size_t` | v 轴分段值个数。 |
| `v_breaks` | `const double*` | `[v_break_count]`，v 轴分段值。 |
| `poles` | `const double*` | `[u_break_count+2,v_break_count+2,3]`，面片控制点的物理坐标。 |
| `root_face` | `int32_t` | 根面编号 0–5，顺次对应参数图中的 +X、−X、+Y、−Y、+Z、−Z。 |
| `bounds` | `double[4]` | 面片在根面上的参数范围 `[u_min,u_max,v_min,v_max]`。 |
| `source_node_count` | `size_t` | 分配到该面片的参考球节点数。 |

<a id="type-axial_chart"></a>

#### `cpgeo_axial_chart`　轴向参数图

```c
typedef struct cpgeo_axial_chart {
    double north[3];
    double tangent[3];
    double bitangent[3];
    double inverse_pole;
    double north_radius;
    double south_radius;
} cpgeo_axial_chart;
```

描述拟合使用的轴向参数图，包含参考球上的局部坐标架及两极映射参数。该描述符随所属拟合结果释放。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `north` | `double[3]` | 参考球上局部北极的单位方向。 |
| `tangent` | `double[3]` | 北极处的第一切向基向量。 |
| `bitangent` | `double[3]` | 北极处的第二切向基向量，与 `north`、`tangent` 构成局部坐标架。 |
| `inverse_pole` | `double` | 轴向投影中用于定位另一极的变换系数。 |
| `north_radius` | `double` | 北端参数区在投影坐标中的半径参数。 |
| `south_radius` | `double` | 南端参数区在投影坐标中的半径参数。 |

<a id="type-spline_fit"></a>

#### `cpgeo_spline_fit`　B 样条拟合结果

```c
typedef struct cpgeo_spline_fit {
    size_t patch_count;
    const cpgeo_spline_patch* patches;
    const cpgeo_axial_chart* chart; /* NULL for standard cube-sphere */
    double max_error;
    double rms_error;
    double max_seam_angle_deg;
} cpgeo_spline_fit;
```

由 `cpgeo_surface_fit_spline_patches` 创建，供 STEP 导出或读取面片数据使用。所有面片及参数图随 `cpgeo_spline_fit_destroy` 一并释放。

| 字段 | C 类型 | 含义与约定 |
| --- | --- | --- |
| `patch_count` | `size_t` | 拟合所得的面片数。 |
| `patches` | `const cpgeo_spline_patch*` | `[patch_count]`，各面片的参数范围、分段值和面片控制点。 |
| `chart` | `const cpgeo_axial_chart*` | 轴向参数图描述符，`NULL` 表示采用标准立方体球面参数图。 |
| `max_error` | `double` | 验证采样点上的最大位置误差，采用模型单位。 |
| `rms_error` | `double` | 验证采样点上的均方根位置误差，采用模型单位。 |
| `max_seam_angle_deg` | `double` | 面片接缝的最大法向夹角，单位为度。 |

<a id="functions"></a>

## 接口索引

- [版本与曲面管理](#surface)
- [坐标变换与曲面求值](#evaluation)
- [基函数权重](#basis)
- [网格采样与曲面重建](#sampling)
- [对称处理](#symmetry)
- [B 样条拟合与 STEP 导出](#spline)
- [状态码与并发约定](#status)
- [STEP 导出示例](#example)

<a id="surface"></a>

## 版本与曲面管理

### `cpgeo_abi_version`

```c
CPGEO_API uint32_t cpgeo_abi_version(void);
```

**功能**　查询当前库的 ABI 版本号，供调用方与头文件常量 `CPGEO_ABI_VERSION` 核对。

**参数**　`void`（空参数列表）。

**返回值**　`uint32_t`，当前声明对应 ABI 第 1 版。

### `cpgeo_surface_create`

```c
CPGEO_API cpgeo_status cpgeo_surface_create(const cpgeo_mesh* control_mesh,
    const cpgeo_surface_options* options, cpgeo_surface** out_surface);
```

**功能**　从闭合、可球面参数化的控制网格建立曲面及其参考球参数化。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `control_mesh` | 输入 | `const cpgeo_mesh*` | 物理空间的控制网格。`vertices` 为控制点坐标 `[V,3]`，`triangles` 为控制点索引 `[F,3]`。数组在调用期间有效。 |
| `options` | 输入 | `const cpgeo_surface_options*` | 构建选项，包括影响邻域大小和单次操作的线程上限。传 `NULL` 表示采用 `CPGEO_SURFACE_OPTIONS_INIT` 的默认值。 |
| `out_surface` | 输出 | `cpgeo_surface**` | 接收新建的曲面句柄。使用 `cpgeo_surface_destroy` 释放。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

### `cpgeo_surface_destroy`

```c
CPGEO_API void cpgeo_surface_destroy(cpgeo_surface* surface);
```

**功能**　释放曲面及其内部资源。此前单独创建的快照、采样网格和拟合结果仍可独立读取。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入 | `cpgeo_surface*` | 由 `cpgeo_surface_create` 创建的曲面句柄。接受 `NULL`。 |

**返回值**　`void`。调用结束后，该对象及其所属数组的生命周期结束。

### `cpgeo_snapshot_create`

```c
CPGEO_API cpgeo_status cpgeo_snapshot_create(const cpgeo_surface* surface,
    const cpgeo_snapshot** out_snapshot);
```

**功能**　创建曲面快照，记录同一时刻的控制网格、参考球节点、影响阈值、对称对应表和构建选项。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入 | `const cpgeo_surface*` | 供本次查询读取的曲面句柄。 |
| `out_snapshot` | 输出 | `const cpgeo_snapshot**` | 接收库分配的只读快照。快照在曲面更新或释放后仍然有效，使用 `cpgeo_snapshot_destroy` 释放。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

### `cpgeo_snapshot_destroy`

```c
CPGEO_API void cpgeo_snapshot_destroy(const cpgeo_snapshot* snapshot);
```

**功能**　释放曲面快照及其内部数组。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `snapshot` | 输入 | `const cpgeo_snapshot*` | 由 `cpgeo_snapshot_create` 创建的快照。接受 `NULL`。 |

**返回值**　`void`。调用结束后，该对象及其所属数组的生命周期结束。

### `cpgeo_surface_set_control_points`

```c
CPGEO_API cpgeo_status cpgeo_surface_set_control_points(cpgeo_surface* surface,
    const double* control_points, size_t point_count);
```

**功能**　更新控制点的物理坐标，沿用现有面连接和参考球参数化。相同查询点的基函数权重可复用。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入/输出 | `cpgeo_surface*` | 待更新的曲面句柄。成功后通过同一句柄访问更新后的模型。 |
| `control_points` | 输入 | `const double*` | 新的控制点坐标 `[point_count,3]`，排列顺序与当前控制网格一致。 |
| `point_count` | 输入 | `size_t` | 控制点数，取值等于当前控制网格的顶点数。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

### `cpgeo_surface_replace_control_mesh`

```c
CPGEO_API cpgeo_status cpgeo_surface_replace_control_mesh(cpgeo_surface* surface,
    const cpgeo_mesh* control_mesh);
```

**功能**　替换整个控制网格并重建参考球参数化，适用于控制点增删或面连接变更。成功后清空原有对称分组。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入/输出 | `cpgeo_surface*` | 待更新的曲面句柄。成功后通过同一句柄访问更新后的模型。 |
| `control_mesh` | 输入 | `const cpgeo_mesh*` | 新的完整控制网格，包含物理空间的控制点坐标及三角面的控制点索引。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

<a id="evaluation"></a>

## 坐标变换与曲面求值

### `cpgeo_reference_to_uv`

```c
CPGEO_API cpgeo_status cpgeo_reference_to_uv(const double* reference_points, size_t point_count,
    double* out_uv_points);
```

**功能**　将参考球查询点投影到固定 UV 参数图。投影公式为 `u = 2x/(1-z)`、`v = 2y/(1-z)`。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `reference_points` | 输入 | `const double*` | 参考球查询点坐标，形状为 `[point_count,3]`，每行是单位向量。 |
| `point_count` | 输入 | `size_t` | 查询点数，同时决定各输出数组的首维长度。 |
| `out_uv_points` | 输出 | `double*` | 调用方分配的 UV 坐标数组 `[point_count,2]`，按查询点顺序写入。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`。输入包含北极 `(0,0,1)` 时返回 `CPGEO_INVALID_ARGUMENT`。

### `cpgeo_uv_to_reference`

```c
CPGEO_API cpgeo_status cpgeo_uv_to_reference(const double* uv_points, size_t point_count,
    cpgeo_evaluation_output reference_output);
```

**功能**　将 UV 查询点映射到单位参考球，可同时计算参考球坐标对 u、v 的导数。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `uv_points` | 输入 | `const double*` | UV 查询点坐标，形状为 `[point_count,2]`，每行按 u、v 排列。 |
| `point_count` | 输入 | `size_t` | 查询点数，同时决定各输出数组的首维长度。 |
| `reference_output` | 输出 | `cpgeo_evaluation_output` | 按值传入缓冲区描述符。`positions` 接收参考球坐标 `[point_count,3]`，`first`、`second` 分别接收可选的一阶、二阶 UV 导数。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

### `cpgeo_surface_evaluate_reference_position`

```c
CPGEO_API cpgeo_status cpgeo_surface_evaluate_reference_position(const cpgeo_surface* surface,
    const double* reference_points, size_t point_count, double* out_positions);
```

**功能**　按参考球坐标计算曲面上的物理位置，支持北极 `(0,0,1)` 的位置求值。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入 | `const cpgeo_surface*` | 供本次查询读取的曲面句柄。 |
| `reference_points` | 输入 | `const double*` | 参考球查询点坐标，形状为 `[point_count,3]`，每行是单位向量。 |
| `point_count` | 输入 | `size_t` | 查询点数，即输出数组的首维长度。 |
| `out_positions` | 输出 | `double*` | 调用方分配的物理坐标数组 `[point_count,3]`，每行按 X、Y、Z 排列。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`。错误类别见[状态码](#status)。

### `cpgeo_surface_evaluate_reference_first_derivative`

```c
CPGEO_API cpgeo_status cpgeo_surface_evaluate_reference_first_derivative(const cpgeo_surface* surface,
    const double* reference_points, size_t point_count, double* out_first);
```

**功能**　按参考球坐标查询曲面物理位置对固定 UV 参数的一阶导数，得到沿 u、v 方向的两个切向量。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入 | `const cpgeo_surface*` | 供本次查询读取的曲面句柄。 |
| `reference_points` | 输入 | `const double*` | 参考球查询点坐标，形状为 `[point_count,3]`，每行是单位向量。 |
| `point_count` | 输入 | `size_t` | 查询点数，即输出数组的首维长度。 |
| `out_first` | 输出 | `double*` | 调用方分配的一阶导数数组 `[point_count,3,2]`，后两维依次为物理坐标分量和参数方向 `(u,v)`。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`。输入包含北极 `(0,0,1)` 时返回 `CPGEO_INVALID_ARGUMENT`。

### `cpgeo_surface_evaluate_reference_second_derivative`

```c
CPGEO_API cpgeo_status cpgeo_surface_evaluate_reference_second_derivative(const cpgeo_surface* surface,
    const double* reference_points, size_t point_count, double* out_second);
```

**功能**　按参考球坐标查询曲面物理位置对固定 UV 参数的二阶导数。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入 | `const cpgeo_surface*` | 供本次查询读取的曲面句柄。 |
| `reference_points` | 输入 | `const double*` | 参考球查询点坐标，形状为 `[point_count,3]`，每行是单位向量。 |
| `point_count` | 输入 | `size_t` | 查询点数，即输出数组的首维长度。 |
| `out_second` | 输出 | `double*` | 调用方分配的二阶导数数组 `[point_count,3,2,2]`。每个物理坐标分量的四项依次为 `uu`、`uv`、`vu`、`vv`。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`。输入包含北极 `(0,0,1)` 时返回 `CPGEO_INVALID_ARGUMENT`。

### `cpgeo_surface_evaluate_uv_position`

```c
CPGEO_API cpgeo_status cpgeo_surface_evaluate_uv_position(const cpgeo_surface* surface,
    const double* uv_points, size_t point_count, double* out_positions);
```

**功能**　按 UV 坐标计算曲面上的物理位置。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入 | `const cpgeo_surface*` | 供本次查询读取的曲面句柄。 |
| `uv_points` | 输入 | `const double*` | UV 查询点坐标，形状为 `[point_count,2]`，每行按 u、v 排列。 |
| `point_count` | 输入 | `size_t` | 查询点数，即输出数组的首维长度。 |
| `out_positions` | 输出 | `double*` | 调用方分配的物理坐标数组 `[point_count,3]`，每行按 X、Y、Z 排列。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`。错误类别见[状态码](#status)。

### `cpgeo_surface_evaluate_uv_first_derivative`

```c
CPGEO_API cpgeo_status cpgeo_surface_evaluate_uv_first_derivative(const cpgeo_surface* surface,
    const double* uv_points, size_t point_count, double* out_first);
```

**功能**　计算指定 UV 坐标处曲面物理位置对 u、v 的一阶导数，得到沿 u、v 方向的两个切向量。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入 | `const cpgeo_surface*` | 供本次查询读取的曲面句柄。 |
| `uv_points` | 输入 | `const double*` | UV 查询点坐标，形状为 `[point_count,2]`，每行按 u、v 排列。 |
| `point_count` | 输入 | `size_t` | 查询点数，即输出数组的首维长度。 |
| `out_first` | 输出 | `double*` | 调用方分配的一阶导数数组 `[point_count,3,2]`，后两维依次为物理坐标分量和参数方向 `(u,v)`。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`。错误类别见[状态码](#status)。

### `cpgeo_surface_evaluate_uv_second_derivative`

```c
CPGEO_API cpgeo_status cpgeo_surface_evaluate_uv_second_derivative(const cpgeo_surface* surface,
    const double* uv_points, size_t point_count, double* out_second);
```

**功能**　计算指定 UV 坐标处曲面物理位置对 u、v 的二阶导数。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入 | `const cpgeo_surface*` | 供本次查询读取的曲面句柄。 |
| `uv_points` | 输入 | `const double*` | UV 查询点坐标，形状为 `[point_count,2]`，每行按 u、v 排列。 |
| `point_count` | 输入 | `size_t` | 查询点数，即输出数组的首维长度。 |
| `out_second` | 输出 | `double*` | 调用方分配的二阶导数数组 `[point_count,3,2,2]`。每个物理坐标分量的四项依次为 `uu`、`uv`、`vu`、`vv`。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`。错误类别见[状态码](#status)。

<a id="basis"></a>

## 基函数权重

### `cpgeo_surface_basis_reference_value`

```c
CPGEO_API cpgeo_status cpgeo_surface_basis_reference_value(const cpgeo_surface* surface,
    const double* reference_points, size_t point_count, const cpgeo_basis_value** out_basis);
```

**功能**　按参考球坐标查询各控制点对应的基函数值（零阶权重）。北极支持零阶权重查询。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入 | `const cpgeo_surface*` | 供本次查询读取的曲面句柄。 |
| `reference_points` | 输入 | `const double*` | 参考球查询点坐标 `[point_count,3]`，每行是单位向量。 |
| `point_count` | 输入 | `size_t` | 查询点数，等于 CSR 行数。 |
| `out_basis` | 输出 | `const cpgeo_basis_value**` | 接收只读 CSR 结果。`value` 的形状为 `[K]`，K 为该结果的 `nonzero_count`。使用 `cpgeo_basis_value_destroy` 释放。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`。错误类别见[状态码](#status)。

### `cpgeo_surface_basis_reference_first_derivative`

```c
CPGEO_API cpgeo_status cpgeo_surface_basis_reference_first_derivative(const cpgeo_surface* surface,
    const double* reference_points, size_t point_count, const cpgeo_basis_value** out_basis);
```

**功能**　按参考球坐标查询各控制点对应的基函数对 u、v 的一阶偏导数。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入 | `const cpgeo_surface*` | 供本次查询读取的曲面句柄。 |
| `reference_points` | 输入 | `const double*` | 参考球查询点坐标 `[point_count,3]`，每行是单位向量。 |
| `point_count` | 输入 | `size_t` | 查询点数，等于 CSR 行数。 |
| `out_basis` | 输出 | `const cpgeo_basis_value**` | 接收只读 CSR 结果。`value` 的形状为 `[K,2]`，K 为该结果的 `nonzero_count`。使用 `cpgeo_basis_value_destroy` 释放。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`。输入包含北极 `(0,0,1)` 时返回 `CPGEO_INVALID_ARGUMENT`。

### `cpgeo_surface_basis_reference_second_derivative`

```c
CPGEO_API cpgeo_status cpgeo_surface_basis_reference_second_derivative(const cpgeo_surface* surface,
    const double* reference_points, size_t point_count, const cpgeo_basis_value** out_basis);
```

**功能**　按参考球坐标查询各控制点对应的基函数对 u、v 的二阶偏导数，按 uu、uv、vu、vv 排列。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入 | `const cpgeo_surface*` | 供本次查询读取的曲面句柄。 |
| `reference_points` | 输入 | `const double*` | 参考球查询点坐标 `[point_count,3]`，每行是单位向量。 |
| `point_count` | 输入 | `size_t` | 查询点数，等于 CSR 行数。 |
| `out_basis` | 输出 | `const cpgeo_basis_value**` | 接收只读 CSR 结果。`value` 的形状为 `[K,2,2]`，K 为该结果的 `nonzero_count`。使用 `cpgeo_basis_value_destroy` 释放。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`。输入包含北极 `(0,0,1)` 时返回 `CPGEO_INVALID_ARGUMENT`。

### `cpgeo_surface_basis_uv_value`

```c
CPGEO_API cpgeo_status cpgeo_surface_basis_uv_value(const cpgeo_surface* surface,
    const double* uv_points, size_t point_count, const cpgeo_basis_value** out_basis);
```

**功能**　按 UV 坐标查询各控制点对应的基函数值（零阶权重）。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入 | `const cpgeo_surface*` | 供本次查询读取的曲面句柄。 |
| `uv_points` | 输入 | `const double*` | UV 查询点坐标 `[point_count,2]`，每行按 u、v 排列。 |
| `point_count` | 输入 | `size_t` | 查询点数，等于 CSR 行数。 |
| `out_basis` | 输出 | `const cpgeo_basis_value**` | 接收只读 CSR 结果。`value` 的形状为 `[K]`，K 为该结果的 `nonzero_count`。使用 `cpgeo_basis_value_destroy` 释放。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`。错误类别见[状态码](#status)。

### `cpgeo_surface_basis_uv_first_derivative`

```c
CPGEO_API cpgeo_status cpgeo_surface_basis_uv_first_derivative(const cpgeo_surface* surface,
    const double* uv_points, size_t point_count, const cpgeo_basis_value** out_basis);
```

**功能**　按 UV 坐标查询各控制点对应的基函数对 u、v 的一阶偏导数。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入 | `const cpgeo_surface*` | 供本次查询读取的曲面句柄。 |
| `uv_points` | 输入 | `const double*` | UV 查询点坐标 `[point_count,2]`，每行按 u、v 排列。 |
| `point_count` | 输入 | `size_t` | 查询点数，等于 CSR 行数。 |
| `out_basis` | 输出 | `const cpgeo_basis_value**` | 接收只读 CSR 结果。`value` 的形状为 `[K,2]`，K 为该结果的 `nonzero_count`。使用 `cpgeo_basis_value_destroy` 释放。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`。错误类别见[状态码](#status)。

### `cpgeo_surface_basis_uv_second_derivative`

```c
CPGEO_API cpgeo_status cpgeo_surface_basis_uv_second_derivative(const cpgeo_surface* surface,
    const double* uv_points, size_t point_count, const cpgeo_basis_value** out_basis);
```

**功能**　按 UV 坐标查询各控制点对应的基函数对 u、v 的二阶偏导数，按 uu、uv、vu、vv 排列。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入 | `const cpgeo_surface*` | 供本次查询读取的曲面句柄。 |
| `uv_points` | 输入 | `const double*` | UV 查询点坐标 `[point_count,2]`，每行按 u、v 排列。 |
| `point_count` | 输入 | `size_t` | 查询点数，等于 CSR 行数。 |
| `out_basis` | 输出 | `const cpgeo_basis_value**` | 接收只读 CSR 结果。`value` 的形状为 `[K,2,2]`，K 为该结果的 `nonzero_count`。使用 `cpgeo_basis_value_destroy` 释放。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`。错误类别见[状态码](#status)。

### `cpgeo_basis_value_destroy`

```c
CPGEO_API void cpgeo_basis_value_destroy(const cpgeo_basis_value* basis);
```

**功能**　释放基函数查询结果及其索引和数值数组。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `basis` | 输入 | `const cpgeo_basis_value*` | 任一阶参考球或 UV 基函数查询返回的结果。接受 `NULL`。 |

**返回值**　`void`。

<a id="sampling"></a>

## 网格采样与曲面重建

### `cpgeo_surface_sample_reference_mesh`

```c
CPGEO_API cpgeo_status cpgeo_surface_sample_reference_mesh(const cpgeo_surface* surface,
    const cpgeo_sampling_options* options, const double* initial_nodes, size_t node_count,
    size_t fixed_count, const cpgeo_mesh** out_mesh);
```

**功能**　在单位参考球上生成三角网格，供后续曲面求值使用。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入 | `const cpgeo_surface*` | 供本次查询读取的曲面句柄。 |
| `options` | 输入 | `const cpgeo_sampling_options*` | 采样选项，指定物理目标边长和平滑轮数。传 `NULL` 表示采用 `CPGEO_SAMPLING_OPTIONS_INIT` 的默认值。 |
| `initial_nodes` | 输入 | `const double*` | 采样种子的参考球坐标 `[node_count,3]`。传 `NULL` 且 `node_count = 0` 表示采用曲面当前的参考球节点。 |
| `node_count` | 输入 | `size_t` | 显式传入的采样种子数。 |
| `fixed_count` | 输入 | `size_t` | 固定种子数。在实际使用的种子序列中，前 `fixed_count` 个种子保留参考球坐标及索引。 |
| `out_mesh` | 输出 | `const cpgeo_mesh**` | 接收库分配的只读采样网格。顶点采用参考球坐标，三角面存储该网格的顶点索引。使用 `cpgeo_mesh_destroy` 释放。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

### `cpgeo_surface_sample_mesh`

```c
CPGEO_API cpgeo_status cpgeo_surface_sample_mesh(const cpgeo_surface* surface,
    const cpgeo_sampling_options* options, const double* initial_nodes, size_t node_count,
    size_t fixed_count, const cpgeo_mesh** out_mesh);
```

**功能**　生成物理空间的采样网格。相同曲面与采样选项、相同种子序列及固定种子数对应相同的参考球网格连接关系。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入 | `const cpgeo_surface*` | 供本次查询读取的曲面句柄。 |
| `options` | 输入 | `const cpgeo_sampling_options*` | 采样选项，指定物理目标边长和平滑轮数。传 `NULL` 表示采用 `CPGEO_SAMPLING_OPTIONS_INIT` 的默认值。 |
| `initial_nodes` | 输入 | `const double*` | 采样种子的参考球坐标 `[node_count,3]`。传 `NULL` 且 `node_count = 0` 表示采用曲面当前的参考球节点。 |
| `node_count` | 输入 | `size_t` | 显式传入的采样种子数。 |
| `fixed_count` | 输入 | `size_t` | 固定种子数。在实际使用的种子序列中，前 `fixed_count` 个种子保留参考球坐标及索引。 |
| `out_mesh` | 输出 | `const cpgeo_mesh**` | 接收库分配的只读采样网格。顶点采用物理空间坐标，三角面存储该网格的顶点索引。使用 `cpgeo_mesh_destroy` 释放。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

### `cpgeo_mesh_destroy`

```c
CPGEO_API void cpgeo_mesh_destroy(const cpgeo_mesh* mesh);
```

**功能**　释放采样网格的顶点、三角面及顶层对象。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `mesh` | 输入 | `const cpgeo_mesh*` | 由 `cpgeo_surface_sample_reference_mesh` 或 `cpgeo_surface_sample_mesh` 返回的顶层采样网格。接受 `NULL`。 |

**返回值**　`void`。调用结束后，该对象及其所属数组的生命周期结束。

### `cpgeo_surface_reconstruct`

```c
CPGEO_API cpgeo_status cpgeo_surface_reconstruct(cpgeo_surface* surface,
    const cpgeo_reconstruction_options* options, const int32_t* fixed_control_indices,
    size_t fixed_count, int32_t* out_new_indices);
```

**功能**　重新分布控制点、构建新的控制网格，并按选项将新控制点拟合到原曲面。指定的固定控制点保留物理坐标，原有对称分组在提交后清空。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入/输出 | `cpgeo_surface*` | 待更新的曲面句柄。成功后通过同一句柄访问更新后的模型。 |
| `options` | 输入 | `const cpgeo_reconstruction_options*` | 重建选项，包括采样选项、控制点匹配开关及正则化权重。传 `NULL` 表示采用 `CPGEO_RECONSTRUCTION_OPTIONS_INIT` 的默认值。 |
| `fixed_control_indices` | 输入 | `const int32_t*` | 重建前控制网格中的固定控制点索引数组 `[fixed_count]`。 |
| `fixed_count` | 输入 | `size_t` | 固定控制点数。取 0 时，两个索引数组均可传 `NULL`。 |
| `out_new_indices` | 输出 | `int32_t*` | 调用方分配的索引数组 `[fixed_count]`。第 i 项为第 i 个固定控制点在新控制网格中的索引，供下一轮重建使用。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

<a id="symmetry"></a>

## 对称处理

### `cpgeo_surface_symmetry_mirror_preview`

```c
CPGEO_API cpgeo_status cpgeo_surface_symmetry_mirror_preview(const cpgeo_surface* surface,
    const cpgeo_symmetry_mirror_options* options, const cpgeo_symmetric_mesh** out_mesh);
```

**功能**　沿指定镜面生成独立的对称预览网格和对称对应表。预览为只读操作。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入 | `const cpgeo_surface*` | 供本次预览读取的曲面句柄。 |
| `options` | 输入 | `const cpgeo_symmetry_mirror_options*` | 镜面对称选项。传 `NULL` 表示采用 `CPGEO_SYMMETRY_MIRROR_OPTIONS_INIT` 的默认值。 |
| `out_mesh` | 输出 | `const cpgeo_symmetric_mesh**` | 接收库分配的只读预览结果。对应表中的索引引用预览网格，使用 `cpgeo_symmetric_mesh_destroy` 释放。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

### `cpgeo_surface_symmetry_mirror_apply`

```c
CPGEO_API cpgeo_status cpgeo_surface_symmetry_mirror_apply(cpgeo_surface* surface,
    const cpgeo_symmetry_mirror_options* options);
```

**功能**　沿指定镜面重建并提交控制网格。提交后的对称对应表可通过 `cpgeo_snapshot_create` 读取。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入/输出 | `cpgeo_surface*` | 待更新的曲面句柄。 |
| `options` | 输入 | `const cpgeo_symmetry_mirror_options*` | 镜面对称选项。传 `NULL` 表示采用 `CPGEO_SYMMETRY_MIRROR_OPTIONS_INIT` 的默认值。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

### `cpgeo_surface_symmetry_rotational_preview`

```c
CPGEO_API cpgeo_status cpgeo_surface_symmetry_rotational_preview(const cpgeo_surface* surface,
    const cpgeo_symmetry_rotational_options* options, const cpgeo_symmetric_mesh** out_mesh);
```

**功能**　绕物理 Z 轴按指定周期数生成独立的对称预览网格和对称对应表。预览为只读操作。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入 | `const cpgeo_surface*` | 供本次预览读取的曲面句柄。 |
| `options` | 输入 | `const cpgeo_symmetry_rotational_options*` | 旋转对称选项。传 `NULL` 表示采用 `CPGEO_SYMMETRY_ROTATIONAL_OPTIONS_INIT` 的默认值。 |
| `out_mesh` | 输出 | `const cpgeo_symmetric_mesh**` | 接收库分配的只读预览结果。对应表中的索引引用预览网格，使用 `cpgeo_symmetric_mesh_destroy` 释放。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

### `cpgeo_surface_symmetry_rotational_apply`

```c
CPGEO_API cpgeo_status cpgeo_surface_symmetry_rotational_apply(cpgeo_surface* surface,
    const cpgeo_symmetry_rotational_options* options);
```

**功能**　绕物理 Z 轴按指定周期数重建并提交控制网格。提交后的对称对应表可通过 `cpgeo_snapshot_create` 读取。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入/输出 | `cpgeo_surface*` | 待更新的曲面句柄。 |
| `options` | 输入 | `const cpgeo_symmetry_rotational_options*` | 旋转对称选项。传 `NULL` 表示采用 `CPGEO_SYMMETRY_ROTATIONAL_OPTIONS_INIT` 的默认值。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

### `cpgeo_symmetric_mesh_destroy`

```c
CPGEO_API void cpgeo_symmetric_mesh_destroy(const cpgeo_symmetric_mesh* mesh);
```

**功能**　释放对称预览结果，包括预览网格和对称对应表。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `mesh` | 输入 | `const cpgeo_symmetric_mesh*` | 由 `cpgeo_surface_symmetry_mirror_preview` 或 `cpgeo_surface_symmetry_rotational_preview` 返回的顶层预览结果。接受 `NULL`。 |

**返回值**　`void`。调用结束后，该对象及其所属数组的生命周期结束。

<a id="spline"></a>

## B 样条拟合与 STEP 导出

### `cpgeo_surface_fit_spline_patches`

```c
CPGEO_API cpgeo_status cpgeo_surface_fit_spline_patches(const cpgeo_surface* surface,
    const cpgeo_fit_options* options, const cpgeo_spline_fit** out_fit);
```

**功能**　将连续曲面拟合为分片双三次 B 样条，给出每个面片的控制网格、节点分段及整次拟合的采样误差。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `surface` | 输入 | `const cpgeo_surface*` | 供本次查询读取的曲面句柄。 |
| `options` | 输入 | `const cpgeo_fit_options*` | 拟合选项，包括位置误差容限、每轴分段上限和每片目标参考球节点数。传 `NULL` 表示采用 `CPGEO_FIT_OPTIONS_INIT` 的默认值。 |
| `out_fit` | 输出 | `const cpgeo_spline_fit**` | 接收库分配的只读拟合结果，可直接传给 `cpgeo_write_step`。使用 `cpgeo_spline_fit_destroy` 释放。 |

**返回值**　`cpgeo_status`。成功返回 `CPGEO_OK`，错误类别见[状态码](#status)。

### `cpgeo_write_step`

```c
CPGEO_API cpgeo_status cpgeo_write_step(const cpgeo_spline_fit* fit, const char* path);
```

**功能**　将 B 样条拟合结果写入 STEP 文件，坐标单位为毫米。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `fit` | 输入 | `const cpgeo_spline_fit*` | 待导出的 B 样条拟合结果，在调用期间保持有效。 |
| `path` | 输入 | `const char*` | 目标 STEP 文件路径。采用以零结尾的 UTF-8 字符串。 |

**返回值**　`cpgeo_status`。成功写入返回 `CPGEO_OK`。仅含几何内核的构建调用此接口时返回 `CPGEO_BACKEND_UNAVAILABLE`。

### `cpgeo_spline_fit_destroy`

```c
CPGEO_API void cpgeo_spline_fit_destroy(const cpgeo_spline_fit* fit);
```

**功能**　释放B 样条拟合结果及全部面片数据。

| 参数 | 方向 | C 类型 | 说明 |
| --- | --- | --- | --- |
| `fit` | 输入 | `const cpgeo_spline_fit*` | 由 `cpgeo_surface_fit_spline_patches` 返回的拟合结果。接受 `NULL`。 |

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
| `CPGEO_BACKEND_UNAVAILABLE` | 所需可选后端缺失，例如仅含几何内核的构建调用 STEP 导出 |
| `CPGEO_IO_ERROR` | 文件读写错误 |
| `CPGEO_INTERNAL_ERROR` | 库内部错误 |

各曲面句柄可独立使用。同一曲面支持并发只读调用，写操作独占。每个并发调用使用各自的输出数组。对象释放须在相关调用全部结束后进行。

输入数组的借用期为本次调用，元素数为 0 时可传 `NULL`。各结果对象由库分配，调用方使用配套释放函数释放一次，内部数组随对象释放。释放函数接受 `NULL`。

<a id="example"></a>

## STEP 导出示例（C99）

输入为控制网格、影响邻域大小和输出路径。函数按曲面创建、分片拟合、文件写出的顺序执行，每一步检查状态码，在返回前统一释放资源。

```c
#include <cpgeo.h>

cpgeo_status export_step(const cpgeo_mesh* mesh, size_t influence_count,
                         const char* path)
{
    cpgeo_surface_options options = CPGEO_SURFACE_OPTIONS_INIT;
    options.influence_count = influence_count;
    cpgeo_surface* surface = NULL;
    const cpgeo_spline_fit* fit = NULL;

    cpgeo_status status = cpgeo_surface_create(mesh, &options, &surface);
    if (status == CPGEO_OK) {
        status = cpgeo_surface_fit_spline_patches(surface, NULL, &fit);
    }
    if (status == CPGEO_OK) {
        status = cpgeo_write_step(fit, path);
    }
    cpgeo_spline_fit_destroy(fit);
    cpgeo_surface_destroy(surface);
    return status;
}
```
