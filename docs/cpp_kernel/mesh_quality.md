<a id="mesh-quality-standard"></a>

# 三角面与法向质量

[内核目录](../cpp_kernel.md) · [声明](../../src/include/utils/mesh_quality.h) · [实现](../../src/kernel/utils/mesh_quality.cpp)

## 正三角形偏差、边长与法向

分边、缩边、翻边与对称补缝使用同一个无量纲罚函数。三个质量指标的理想值均为 1。

$$
\phi(q)=(q^{-1}-1)^2,\qquad 0<q\le 1.
$$

| 指标 | 定义 | 零代价条件 |
| --- | --- | --- |
| 三角形平均比 | $q_T=4\sqrt{3}A_T/\sum_{e\subset T}\ell_e^2$ | 正三角形 |
| 边长匹配度 | $q_e=2h\ell_e/(h^2+\ell_e^2)$ | 边长 $\ell_e$ 等于目标间距 $h$ |
| 法向一致性 | $q_{TU}=(1+\mathbf n_T\cdot\mathbf n_U)/2$ | 两面单位法向相同 |

设 $\mathcal T$ 为受评三角面集合，$A_T$ 为物理面积，$\mathcal A$ 为至少一面属于 $\mathcal T$ 的无序邻面集合。默认平均代价为

$$
\bar E=\frac{1}{|\mathcal T|}
\left[
\sum_{T\in\mathcal T}\left(\phi(q_T)+\sum_{e\subset T}\phi(q_e)\right)
+\sum_{\{T,U\}\in\mathcal A}\phi(q_{TU})
\right].
$$

每个受评三角形计入自己的三条边，片内公共边计入两次。法向项按共享边计入一次，覆盖片内邻面和边界外侧的保留面。翻边比较固定面数下的代价总和。分片位置优化单独使用[物理边长的四次方势能](surface_reconstructor.md#从采样网格到控制网格)。

设 $r=\ell_e/h$，$\alpha$ 为相邻面法向夹角。边长项等于 $(r-1)^4/(4r^2)$，法向项等于 $\tan^4(\alpha/2)$。两项在理想状态附近均以四次方增长。$q$ 趋近零时 $\phi(q)$ 趋向正无穷。实现用双精度机器精度作为 $q_{TU}$ 的数值下界，保持完全反折时的有限评分。退化面代价为正无穷。几何有效性由流形、绕序、正面积和相交检查独立判定。

## 可选角度软目标

默认内角下限为 0°，法向夹角上限为 180°，附加项均为零。显式设置或读取存档中的角度目标时，记内角为 $\theta_i$，内角下限为 $\theta_0$，法向夹角上限为 $\alpha_0$，$[x]_+=\max(0,x)$。以下附加项分别计入单面和邻面代价。

$$
\Delta C_T=\sum_{i=1}^3[1-\theta_i/\theta_0]_+^2,
\qquad \Delta C_N=[\cos\alpha_0-\cos\alpha]_+^2.
$$

$\theta_0=0$ 时内角附加项取零。内核操作的 $h=0$ 表示仅计算形状、法向及可选角度项。

[条带搜索](surface_symmetry.md#同侧补面与跨链连接)同时评价候选面与已有邻面、预计下一面之间的法向变化。交口扇形剖分按整片累计，翻边仅比较受替换面及周边邻接关系的代价变化。

## `mesh_quality_options`

```cpp
[[nodiscard]] MeshQualityOptions mesh_quality_options(const SymmetryGroup &p_constraints, double p_spacing);
```

**功能**　将实例的角度目标与本次操作的物理间距组合为统一评分选项。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_constraints` | 输入 | `const SymmetryGroup &` | 最小内角和最大相邻法向夹角目标，单位为度。 |
| `p_spacing` | 输入 | `double` | 目标物理边长。 |

**返回值**　`MeshQualityOptions`，包含弧度制最小角、最大法向夹角余弦和目标边长。

## `triangle_minimum_angle`

```cpp
[[nodiscard]] double triangle_minimum_angle(std::span<const Point3> p_vertices,
                                            const Triangle &p_triangle);
```

**功能**　通过缩放边向量和 `atan2` 计算物理三角形的最小内角。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_vertices` | 输入 | `std::span<const Point3>` | 按顶点索引排列的物理坐标。 |
| `p_triangle` | 输入 | `const Triangle &` | 三个有效顶点索引。 |

**返回值**　`double`，弧度制最小角。退化面为 0。

## `triangle_quality_cost`

```cpp
[[nodiscard]] double triangle_quality_cost(std::span<const Point3> p_vertices,
                                           const Triangle &p_triangle,
                                           const MeshQualityOptions &p_options = {});
```

**功能**　计算三角形平均比、三条边长和可选内角目标的累计代价。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_vertices` | 输入 | `std::span<const Point3>` | 物理顶点坐标。 |
| `p_triangle` | 输入 | `const Triangle &` | 候选面的三个有效索引。 |
| `p_options` | 输入 | `const MeshQualityOptions &` | 最小角和目标间距等软目标。 |

**返回值**　`double`，形状、相对边长及各内角软目标的累计代价。目标边长的正三角形取零，退化面取正无穷。

## `normal_difference_cost`

```cpp
[[nodiscard]] double normal_difference_cost(std::span<const Point3> p_vertices,
                                            const Triangle &p_first, const Triangle &p_second,
                                            const MeshQualityOptions &p_options = {});
```

**功能**　计算一对相邻面的法向一致性代价及可选的夹角超限项。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_vertices` | 输入 | `std::span<const Point3>` | 两面共用的物理顶点坐标。 |
| `p_first` | 输入 | `const Triangle &` | 第一侧有向三角面。 |
| `p_second` | 输入 | `const Triangle &` | 第二侧有向三角面。 |
| `p_options` | 输入 | `const MeshQualityOptions &` | 法向夹角软目标。 |

**返回值**　`double`，法向差与夹角超限累计代价。面积为正且法向相反的相邻面保持有限值，退化面为$+\infty$。

## `patch_quality_cost`

```cpp
[[nodiscard]] double patch_quality_cost(std::span<const Point3> p_positions, std::span<const Triangle> p_faces,
                                        std::span<const Triangle> p_existing,
                                        const std::map<std::pair<Index, Index>, Index> &p_boundary,
                                        const MeshQualityOptions &p_quality);
```

**功能**　计算候选区域的平均代价，包含与保留网格之间的法向过渡。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_positions` | 输入 | `std::span<const Point3>` | 含候选点的物理坐标。 |
| `p_faces` | 输入 | `std::span<const Triangle>` | 受评三角面。 |
| `p_existing` | 输入 | `std::span<const Triangle>` | 原网格的三角面。 |
| `p_boundary` | 输入 | `const std::map<std::pair<Index, Index>, Index> &` | 无向边到外侧保留面编号的映射。 |
| `p_quality` | 输入 | `const MeshQualityOptions &` | 共享评分选项。 |

**返回值**　`double`，每个受评面的平均代价。空片或退化面对应正无穷。

## 物理相交检查

[`cpgeo::detail::FaceIndex` 声明](../../src/include/detail/face_index.h) · [实现](../../src/kernel/detail/face_index.cpp)

`FaceIndex` 借用半边网格，沿物理跨度最大的坐标轴分桶。公开方法 `intersects` 检查候选面之间及其与保留面之间的内部相交，共享顶点和公共边允许接触。`replace` 在分边或缩边通过后更新当前批次的受评面，`refresh` 在翻边提交后更新两个面的位置。私有方法 `slab`、`face`、`insert`、`erase` 负责分桶定位、面索引访问和桶内记录维护。
