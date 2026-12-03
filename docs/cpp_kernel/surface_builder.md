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

$F$ 和 $B$ 分别是自由点和固定点集合。矩阵对角元取度数，自由邻点的系数取 $-1$。边界邻点的坐标进入右端项。两个参数分量共用同一稀疏矩阵，分别求解。首张图的内部锚点经单位球转入对侧平面图。形成完整球面后，沿三个坐标轴的正反方向顺序求解平面边弹簧。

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
        std::vector<Point2> p_initial_uv);
    [[nodiscard]] static std::optional<std::vector<Point3>> orient_reference_mesh(
        std::vector<Point3> p_knots, const HalfEdgeMesh &p_topology, bool p_allow_reflection = true);
    [[nodiscard]] static std::vector<Point3> relax_axial_charts(std::vector<Point2> p_uv,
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
| [`relax_axial_charts`](#fn-cpgeo-detail-surfacebuilder-relax-axial-charts) | 私有（`private`），静态（`static`） | 沿三个坐标轴顺序求解六张重叠调和参数图。 |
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

**功能**　通过盘形初始嵌入与六方向调和参数图建立参考节点。

**流程**

1. 以顶点 50 为图距离起点，小网格以顶点 0 为起点。取顶点图距离的中位层，提取层内网格的公共边界。边界含多个环时按 $\lfloor 2d/3\rfloor$ 缩小距离层 $d$。
2. 选取顶点较多的一侧。以边界上编号最小的顶点为圆周起点，沿两个相邻边界顶点中编号较小者的方向，在半径 $r$ 的圆上等角排列节点。求解首张 Z 图的盘内自由坐标。
3. 将半径至多为 $0.7r$ 的盘内点作为锚点。球极逆投影后反射 Z 坐标，在对侧 Z 图固定这些锚点，求解其余节点。
4. 沿 X、Y 轴分别完成正反向投影与平面边弹簧求解，完成首轮六图。随后各轮沿 $Z^+,Z^-,X^+,X^-,Y^+,Y^-$ 顺序更新节点，每张图继承前一张图的解。
5. 每轮检查三角面的统一定向和总立体角 $4\pi$，输出最后一轮通过检查的节点。备用起点和极区盘形嵌入覆盖特殊拓扑。
6. 计算各顶点的第 $k$ 近邻弦长，建立支撑域搜索索引。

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
                                                              std::vector<Point2> p_initial_uv);
```

**功能**　固定边界，求解自由顶点的平面弹簧平衡坐标。

**所属类**　`cpgeo::detail::SurfaceBuilder`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_topology` | 输入 | `const HalfEdgeMesh &` | 按原顶点和面索引组织的有向半边拓扑。 |
| `p_free_vertices` | 输入 | `std::span<const std::uint8_t>` | 按顶点排列的标记。大于零的标记项表示对应顶点的两个 UV 坐标参与求解。 |
| `p_initial_uv` | 输入 | `std::vector<Point2>` | 所有顶点的初始 UV 坐标，包含固定边界值。 |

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

<a id="fn-cpgeo-detail-surfacebuilder-relax-axial-charts"></a>

#### `relax_axial_charts`

```cpp
[[nodiscard]] static std::vector<Point3> relax_axial_charts(std::vector<Point2> p_uv,
                                                               const HalfEdgeMesh &p_topology);
```

**功能**　首轮接收第二张 Z 图的解，依次求解 X、Y 两轴的四张图。后续各轮求解六张图。每次换轴采用循环置换 $(x,y,z)\mapsto(y,z,x)$，对侧投影通过局部 Z 坐标反射实现。

**所属类**　`cpgeo::detail::SurfaceBuilder`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_uv` | 输入 | `std::vector<Point2>` | 首轮第二张 Z 图的平面节点坐标。 |
| `p_topology` | 输入 | `const HalfEdgeMesh &` | 原控制网格的有向半边连接。 |

**单图求解**　设当前投影点为 $u_i$，半径 $r_i=\|u_i\|$，节点数为 $N$。将半径从小到大排序，下标从零起算，取 $r_*=r_{(\lfloor 0.9N\rfloor)}$。自由集为 $F=\{i:r_i<r_*\}$，其余点固定。以网格无向边集 $\mathcal E$ 定义平面能量

$$
E(u)=\tfrac12\sum_{(i,j)\in\mathcal E}\|u_i-u_j\|^2 .
$$

两个平面坐标分量共用图拉普拉斯矩阵。解出自由顶点后，按首个三角面的平面绕序统一图的方向，经球极逆投影转入下一张图。投影极点的平面坐标按原初始化器的约定取零。

**多轮迭代**　最多执行四个完整轮次。相邻两轮的球面节点最大坐标变化量小于 $10^{-8}$ 时结束。某轮失去统一定向或单覆盖时，返回上一轮通过检查的节点。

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
