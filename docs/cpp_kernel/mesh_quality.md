<a id="mesh-quality-standard"></a>

# 三角面与法向质量

[内核目录](../cpp_kernel.md) · [声明](../../src/include/utils/mesh_quality.h) · [实现](../../src/kernel/utils/mesh_quality.cpp)

面内角、边长和相邻法向共同定义几何代价。条带搜索与翻边优化使用同一套评分函数。

翻边、接缝动态规划、接口相位选择和网络局部优化共同最小化 `E = Σ面 C_T + Σ内部共享边 C_N`。已有邻面参与边界法向评分。每个面计入一次，每对内部邻面计入一次。

三角面最小角为 θ，软目标为 θ₀，正三角形角度为 π/3。实现用下式累计面代价。

$$
C_T=\left(\frac{\pi}{3\theta}\right)^2+
8\left[1-\frac{\theta}{\theta_0}\right]_+^2+
\frac12\sum_{e\subset T}\left[\frac{\ell_e}{1.5h}-1\right]_+^2 .
$$

这里 $[x]_+=\max(0,x)$，$\ell_e$ 为物理边长。

对称重建的接缝搜索和全域翻边启用 `m_balance_slivers`。设 $r=\pi/(3\theta)$。最小角达到 10° 时，基础代价取 $r^2$。小于 10° 时，基础代价取 $36(3-12/r)$，与原式在 10° 处的函数值及一阶导数相同。该项随角度趋近零而趋近 108，使相邻面法向突变对候选排序保持影响。退化面的代价仍为正无穷。

θ₀ 为 0 时角度目标超限项取 0。h 为 0 时长边项取 0。闭合网格中每条边的两个半份长边贡献合计为一份。最小角增大使基础代价下降，长边代价随相对目标间距连续增长。

相邻单位法向点积为 c，最大夹角软目标的余弦为 c₀。相邻代价由下式给出。

$$
d=\max(10^{-3},1+c),\qquad
C_N=1-c+\frac{32[-c]_+^2}{d}+8\left(\frac{[c_0-c]_+}{d}\right)^2 .
$$

当相邻法向夹角超过 90° 时，第二项随反折程度连续增加。第三项度量超过用户角度目标的部分。

第一项等于两个单位法向之差的模长平方的一半。有效面的角度目标均作为软偏好，几何有效性由流形、绕序、正面积与相交检查承担。

条带动态规划将前驱三角面纳入状态，以便在添加一个面时计入共享边法向项。交口扇形剖分按整片累计，翻边仅比较受替换面及周边邻接关系的代价变化。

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

**返回值**　`double`，最小角、角度目标和长边累计代价。退化面为$+\infty$。正三角形基础代价为 1。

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
