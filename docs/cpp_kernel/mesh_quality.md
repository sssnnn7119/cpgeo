<a id="mesh-quality-standard"></a>

# 三角面与法向质量

[内核目录](../cpp_kernel.md) · [声明](../../src/include/utils/mesh_quality.h) · [实现](../../src/kernel/utils/mesh_quality.cpp)

分边、缩边、翻边和对称补缝按物理坐标评价三角形质量。设 $F$ 为受评三角面数，局部代价为

$$
\bar E=\frac{\sum_T C_T+\sum_{(T,U)} C_N(T,U)}{F}.
$$

每个受评面计入一次。相邻面包括片内共享边两侧的面和边界外侧的保留面，每对计入一次。分边、缩边和切宽选择涉及面数变化，使用平均代价。翻边比较固定面数下的代价总和。同侧补面和跨链缝合比较局部平均代价。分片位置优化单独使用[物理边长的四次方势能](surface_reconstructor.md#从采样网格到控制网格)。

设三角形最小角为 $\theta$，软目标为 $\theta_0$，物理边长为 $\ell_e$，目标间距为 $h$，$r_e=\ell_e/h$，$[x]_+=\max(0,x)$。单面代价为

$$
C_T=A(\theta)+8\left[1-\frac{\theta}{\theta_0}\right]_+^2+
8\sum_{e\subset T}\frac{(r_e-1)^2}{r_e}.
$$

令 $s=\pi/(3\theta)$。最小角达到 10° 时，形状项 $A=s^2$。小于 10° 时，$A=36(3-12/s)$。两段在 10° 处的函数值及一阶导数相同。极小角的形状项趋近 108，使相邻法向变化仍能影响候选排序。退化面代价为正无穷。

边长项在 $r_e=1$ 时取零，互为倒数的长度比例具有相同代价。闭合网格的两个邻面各承担一半权重，每条边的总权重为 16。$\theta_0=0$ 时角度目标项取零，$h=0$ 时边长项取零。

相邻单位法向点积为 c，最大夹角软目标的余弦为 c₀。相邻代价由下式给出。

$$
d=\max(10^{-3},1+c),\qquad
C_N=1-c+\frac{32[-c]_+^2}{d}+8\left(\frac{[c_0-c]_+}{d}\right)^2 .
$$

当相邻法向夹角超过 90° 时，第二项随反折程度连续增加。第三项度量超过用户角度目标的部分。

第一项等于两个单位法向之差的模长平方的一半。有效面的角度目标均作为软偏好，几何有效性由流形、绕序、正面积与相交检查承担。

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

**功能**　计算统一目标的单面代价 C_T。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_vertices` | 输入 | `std::span<const Point3>` | 物理顶点坐标。 |
| `p_triangle` | 输入 | `const Triangle &` | 候选面的三个有效索引。 |
| `p_options` | 输入 | `const MeshQualityOptions &` | 最小角和目标间距等软目标。 |

**返回值**　`double`，最小角、角度目标和双向边长累计代价。退化面为$+\infty$。正三角形基础代价为 1。

## `normal_difference_cost`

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
