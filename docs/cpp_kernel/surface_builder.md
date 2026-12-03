<a id="section-builder"></a>

<a id="type-detail-surfacebuilder"></a>

# 参考球构建

[内核目录](../cpp_kernel.md) · [声明](../../src/cpp/include/detail/surface_builder.h) · [实现](../../src/cpp/src/detail/surface_builder.cpp)

构建器将闭合零亏格控制网格参数化到单位球，并按弦长计算支撑半径。

构建过程保持物理顶点编号。参考球网格沿用控制网格的面连接。构建器逐面统一球面绕序，各顶点的第 k 近邻弦长决定其基函数支撑范围。

## 盘形参数化的线性系统

沿半边遍历建立邻接集合 $N(i)$，按图距离切出共享边界的两个盘。设较大盘的内部顶点占全部顶点的比例为 $f$，边界顶点按环序在半径 $r=2\sqrt{f/(1-f)}$ 的圆上等角分布。对每个自由顶点 $i$，图拉普拉斯方程为

$$
|N(i)|u_i-\sum_{j\in N(i)\cap F}u_j=\sum_{j\in N(i)\cap B}u_j .
$$

$F$ 和 $B$ 分别是自由点和固定点集合。矩阵对角元取度数，自由邻点的系数取 $-1$。边界邻点的坐标进入右端项。两个参数分量共用同一稀疏矩阵，分别求解。首张图的内部锚点经单位球转入对侧平面图。形成完整球面后，北、南重叠图依次求解投影平面内的边弹簧与重心弹簧。

构建器根据物理控制网格的顶点和三角面连接关系计算参考球节点、校正绕序并建立支撑邻域，生成 [`detail::SurfaceState`](types.md#type-detail-surfacestate)。


<details>
<summary>完整类声明</summary>

```cpp
class SurfaceBuilder
{
  public:
    [[nodiscard]] SurfaceState build(TriangleMesh p_control_mesh, const SurfaceOptions &p_options,
                                     SymmetryMap p_correspondence = {}, std::vector<Point3> p_reference = {}) const;

  private:
    struct DiskCut
    {
        std::vector<std::uint8_t> m_inside;
        std::vector<Index> m_boundary; // Ordered vertices of the common loop.
    };
    static void validate_control_mesh(const TriangleMesh &p_mesh, std::size_t p_influence_count);
    static std::vector<Point3> restore_reference_nodes(std::vector<Point3> p_reference, const HalfEdgeMesh &p_topology);
    [[nodiscard]] static std::vector<Point3> initialize_knots(const HalfEdgeMesh &p_topology);
    [[nodiscard]] static std::optional<DiskCut> split_into_disks(const HalfEdgeMesh &p_topology, Index p_seed);
    [[nodiscard]] static std::vector<Point3> embed_overlapping_charts(const DiskCut &p_cut,
                                                                      const HalfEdgeMesh &p_topology);
    [[nodiscard]] static std::vector<Point3> embed_polar_disk(const HalfEdgeMesh &p_topology);
    [[nodiscard]] static std::vector<Point2> solve_chart_springs(
        const HalfEdgeMesh &p_topology, std::span<const std::uint8_t> p_free_vertices,
        std::vector<Point2> p_initial_uv, double p_centroid_stiffness = 0.);
    [[nodiscard]] static std::optional<std::vector<Point3>> orient_reference_mesh(
        std::vector<Point3> p_knots, const HalfEdgeMesh &p_topology, bool p_allow_reflection = true);
    [[nodiscard]] static std::vector<Point3> relax_hemisphere_charts(std::vector<Point3> p_nodes,
                                                                     const HalfEdgeMesh &p_topology);
    [[nodiscard]] static std::vector<double> compute_support_thresholds(std::span<const Point3> p_knots,
                                                                        std::size_t p_influence_count);
};
```

</details>

<a id="builder-public"></a>

## 公有接口

| 成员函数 | 访问级别 | 用途 |
| --- | --- | --- |
| [`build`](#fn-cpgeo-detail-surfacebuilder-build) | 公有（`public`） | 构建候选参数化，保留控制点索引及一致的物理绕序。 |

### 构建入口

<a id="fn-cpgeo-detail-surfacebuilder-build"></a>

#### `build`

```cpp
[[nodiscard]] SurfaceState build(TriangleMesh p_control_mesh, const SurfaceOptions &p_options,
                                 SymmetryMap p_correspondence = {}, std::vector<Point3> p_reference = {}) const;
```

**功能**　构建候选参数化，保留控制点索引及一致的物理绕序。应用对称时传入预览对应表。

**所属类**　`cpgeo::detail::SurfaceBuilder`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_control_mesh` | 输入 | `TriangleMesh` | 物理空间中闭合、亏格为零的控制网格。三角面索引引用网格顶点。 |
| `p_options` | 输入 | `const SurfaceOptions &` | 参考球节点的影响邻域大小。 |
| `p_correspondence` | 输入 | `SymmetryMap` | 候选网格上的对称控制点分组。空映射表示常规构建。 |
| `p_reference` | 输入 | `std::vector<Point3>` | 保存状态中的参考球节点。空序列触发拓扑参数化。传入节点时校验球面坐标、绕序及覆盖。 |

**返回值**　`SurfaceState`。拥有定向参考域、支撑半径、搜索索引及对称关系的曲面状态。

<a id="builder-private"></a>

## 私有函数

| 成员函数 | 访问级别 | 用途 |
| --- | --- | --- |
| [`validate_control_mesh`](#fn-cpgeo-detail-surfacebuilder-validate-control-mesh) | 私有（`private`），静态（`static`） | 校验控制网格的连通性、闭合性及零亏格拓扑。 |
| [`initialize_knots`](#fn-cpgeo-detail-surfacebuilder-initialize-knots) | 私有（`private`），静态（`static`） | 用重叠调和参数图构建参考节点。 |
| [`split_into_disks`](#fn-cpgeo-detail-surfacebuilder-split-into-disks) | 私有（`private`），静态（`static`） | 在控制拓扑上寻找两个盘形参数区的公共边界。 |
| [`embed_overlapping_charts`](#fn-cpgeo-detail-surfacebuilder-embed-overlapping-charts) | 私有（`private`），静态（`static`） | 将共享边界的两个盘形参数图嵌入单位球。 |
| [`embed_polar_disk`](#fn-cpgeo-detail-surfacebuilder-embed-polar-disk) | 私有（`private`），静态（`static`） | 利用极区盘形参数图构造备用球面嵌入。 |
| [`solve_chart_springs`](#fn-cpgeo-detail-surfacebuilder-solve-chart-springs) | 私有（`private`），静态（`static`） | 固定边界，求解自由顶点的平面弹簧平衡坐标。 |
| [`orient_reference_mesh`](#fn-cpgeo-detail-surfacebuilder-orient-reference-mesh) | 私有（`private`），静态（`static`） | 检查单次球面覆盖，协调参考域定向与物理绕序。 |
| [`relax_hemisphere_charts`](#fn-cpgeo-detail-surfacebuilder-relax-hemisphere-charts) | 私有（`private`），静态（`static`） | 以球面 Z 坐标阈值交替求解南北重叠 调和参数图。 |
| [`compute_support_thresholds`](#fn-cpgeo-detail-surfacebuilder-compute-support-thresholds) | 私有（`private`），静态（`static`） | 以第 k 个最近邻确定每个控制节点的支撑半径。 |

### 网格校验与参考节点初始化

<a id="fn-cpgeo-detail-surfacebuilder-validate-control-mesh"></a>

#### `validate_control_mesh`

```cpp
static void validate_control_mesh(const TriangleMesh &p_mesh, std::size_t p_influence_count);
```

**功能**　校验物理坐标、邻域大小、顶点编号及闭合零亏格拓扑。

**所属类**　`cpgeo::detail::SurfaceBuilder`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `const TriangleMesh &` | 物理控制点及有向三角连接。 |
| `p_influence_count` | 输入 | `std::size_t` | 每个参考节点的邻域大小。 |

**返回值**　`void`。正常返回表示通过校验。

**异常**　`std::invalid_argument`。触发情形包括开放边界、孤立顶点、多个连通分量或亏格约束冲突。

<a id="fn-cpgeo-detail-surfacebuilder-initialize-knots"></a>

#### `initialize_knots`

```cpp
[[nodiscard]] static std::vector<Point3> initialize_knots(const HalfEdgeMesh &p_topology);
```

**功能**　通过盘形初始嵌入与南北重叠参数图建立参考节点。

**流程**

1. 闭合半边拓扑校验与 BFS 图距离分区。距离层按区域点数接近一半排序，必要时更换 BFS 起点。
2. 从盘形子网格提取单一闭环，并按实际面关联重建盘内顶点集。
3. 选取内点较多的一盘，将边界顶点等角排列在半径 $r$ 的圆上，求解盘内点的平面边弹簧。
4. 取投影半径至多为 $0.7r$ 的盘内点作为锚点，经球面转到对侧参数图；固定锚点，求解剩余顶点的平面边弹簧，得到完整初始球面。
5. 从南极投影求北图（自由集 $z>-0.7$），再从北极投影求南图（自由集 $z<0.7$）。每张图的二维能量包含全部网格边的弹簧与全部投影点重心到平面原点的弹簧。
6. 每步沿平面平衡解方向尝试更新，检验提升到球面的网格定向与单覆盖。完整一轮中各步最大坐标变化小于 $10^{-8}$ 时停止，最多 16 轮。
7. 逐面定向及总立体角 `4π` 验证。小规模特殊拓扑采用 调和极区盘形备用嵌入。
8. 按最终参考节点计算第 k 近邻弦长支撑半径，构建支撑域搜索索引。

**所属类**　`cpgeo::detail::SurfaceBuilder`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_topology` | 输入 | `const HalfEdgeMesh &` | 按原顶点和面索引组织的有向半边拓扑。 |

**返回值**　`std::vector<Point3>`。按控制点顺序排列的定向参考球节点，连接复用输入半边对象。

### 盘形分区与调和参数化

[DiskCut](#type-detail-surfacebuilder-diskcut)

<a id="fn-cpgeo-detail-surfacebuilder-split-into-disks"></a>

#### `split_into_disks`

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

#### `embed_overlapping_charts`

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

#### `embed_polar_disk`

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

<a id="fn-cpgeo-detail-surfacebuilder-solve-chart-springs"></a>

#### `solve_chart_springs`

```cpp
[[nodiscard]] static std::vector<Point2> solve_chart_springs(const HalfEdgeMesh &p_topology, std::span<const std::uint8_t> p_free_vertices,
                                                              std::vector<Point2> p_initial_uv, double p_centroid_stiffness = 0.);
```

**功能**　固定边界，求解自由顶点的平面弹簧平衡坐标。

**所属类**　`cpgeo::detail::SurfaceBuilder`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_topology` | 输入 | `const HalfEdgeMesh &` | 按原顶点和面索引组织的有向半边拓扑。 |
| `p_free_vertices` | 输入 | `std::span<const std::uint8_t>` | 按顶点排列的标记。大于零的标记项表示对应顶点的两个 UV 坐标参与求解。 |
| `p_initial_uv` | 输入 | `std::vector<Point2>` | 所有顶点的初始 UV 坐标，包含固定边界值。 |
| `p_centroid_stiffness` | 输入 | `double` | 南北两图按投影总点数 $N$ 对数缩放，计入固定球冠。盘形初始化取 0。 |

**返回值**　`std::vector<Point2>`。按顶点排列的全体 UV 坐标，其中固定顶点取 `p_initial_uv` 的原值。

### 参考域定向与支撑半径

<a id="fn-cpgeo-detail-surfacebuilder-orient-reference-mesh"></a>

#### `orient_reference_mesh`

```cpp
[[nodiscard]] static std::optional<std::vector<Point3>> orient_reference_mesh(
            std::vector<Point3> p_knots, const HalfEdgeMesh &p_topology, bool p_allow_reflection = true);
```

**功能**　检查单次球面覆盖，协调参考域定向与物理绕序。构造新图时，可反射整体反向的节点。恢复已存节点时，按存档方向检查。

**所属类**　`cpgeo::detail::SurfaceBuilder`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_knots` | 输入 | `std::vector<Point3>` | 按控制点索引排列的参考球节点。 |
| `p_topology` | 输入 | `const HalfEdgeMesh &` | 只读借用原控制网格的有向半边连接。 |
| `p_allow_reflection` | 输入 | `bool` | 允许用整体反射调整参数图绕序。 |

**返回值**　`std::optional<std::vector<Point3>>`。定向后的参考节点，覆盖检查失败返回空值。

<a id="fn-cpgeo-detail-surfacebuilder-relax-hemisphere-charts"></a>

#### `relax_hemisphere_charts`

```cpp
[[nodiscard]] static std::vector<Point3> relax_hemisphere_charts(std::vector<Point3> p_nodes,
                                                               const HalfEdgeMesh &p_topology);
```

**功能**　北图从南极投影，南图从北极投影，两图只沿 Z 轴交替。对侧球冠固定，参与整张投影图的重心计算。投影极点与节点重合时，沿用 Python 初始化器对该固定节点的 UV 零值约定。

**所属类**　`cpgeo::detail::SurfaceBuilder`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_nodes` | 输入 | `std::vector<Point3>` | 已通过定向及单覆盖校验的初始参考节点。 |
| `p_topology` | 输入 | `const HalfEdgeMesh &` | 原控制点索引及有向三角面连接。 |

**迭代**　设 $u_i\in\mathbb R^2$ 是当前图上第 $i$ 个节点的投影坐标，$N$ 是全网格节点数，$\mathcal E$ 是无向边集。每条边的刚度为 1，重心弹簧刚度取 $k(N)=10.25\ln(1+N)/\ln(3281)$，以第 21 步中间气腔的 3,280 点和刚度 10.25 作为标定值。两类弹簧的原长均为零。

$$
E(u)=\tfrac12\sum_{(i,j)\in\mathcal E}\|u_i-u_j\|^2+
\tfrac{k}{2}\left\|\tfrac1N\sum_{i=1}^N u_i\right\|^2 .
$$

对每个平面坐标分量，令 $L$ 为自由顶点的狄利克雷图拉普拉斯矩阵，$b$ 为固定邻点对右端项的贡献，$s_B$ 为全部固定点的坐标和。先求解 $Lu^0=b$ 与 $Lh=\mathbf1$。两坐标分量共用响应 $h$。设 $S=\mathbf1^Th$，两张图使用相同的投影总点数 $N$ 和重心刚度 $k(N)$，各自的自由点和边界决定 $h$ 与 $S$。自由点的平衡位置为

$$
u^*=u^0-h\,\frac{s_B+\mathbf1^Tu^0}{N^2/k(N)+S}.
$$

沿 $u^*-u$ 取步长 $1,1/2,\ldots,1/1024$，接受首个经逆投影保持球面正定向和单覆盖的步长。全部试探步被拒绝时保留该半步的起始坐标。

**返回值**　`std::vector<Point3>`。按原控制点索引排列的参考球节点。

<a id="fn-cpgeo-detail-surfacebuilder-compute-support-thresholds"></a>

#### `compute_support_thresholds`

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

## 私有类型

### `SurfaceBuilder::DiskCut`

[头文件](../../src/cpp/include/detail/surface_builder.h)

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
