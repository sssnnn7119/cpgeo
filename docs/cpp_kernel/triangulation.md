<a id="ref-utils-triangulation"></a>

# 三角剖分与翻边

[内核目录](../cpp_kernel.md) · [声明](../../src/include/utils/triangulation.h) · [实现](../../src/kernel/utils/triangulation.cpp)

平面点和参考球点生成有向三角网格。已有连接通过局部翻边降低物理空间中的几何代价。

## 增量剖分与球面封口

1. 平面点按最大坐标绝对值缩放，初始超三角形包围点集。
2. 按输入顺序插入点。圆内判定选出外接圆覆盖该点的三角形，这些面组成插入空腔。通过半边对偶找到空腔的外边界。
3. 逐条连接空腔边界边与当前点，形成新面，最后移除含超三角形顶点的面。
4. 对球面点集，以末点作为投影极点，将其余点投影到局部平面并剖分。将平面剖分的外环逐边连接到极点，得到闭合球面连接。

## `planar_determinant`

```cpp
[[nodiscard]] double planar_determinant(Point2 p_first_point, Point2 p_second_point,
                                      Point2 p_third_point);
```

**功能**　计算二维三角形的有向面积行列式，用于确定平面 Delaunay 三角形的绕序。坐标差和结果采用 `double`，行列式的两个乘积通过 `std::fma` 补偿乘法舍入误差。

**作用域**　`cpgeo::utils`，命名空间函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_first_point` | 输入 | `Point2` | 三角形第一个二维顶点。 |
| `p_second_point` | 输入 | `Point2` | 三角形第二个二维顶点。 |
| `p_third_point` | 输入 | `Point2` | 三角形第三个二维顶点。 |

**返回值**　`double`，三角形有向面积两倍的双精度近似值。正值表示逆时针，负值表示顺时针，零表示计算结果共线。

<a id="fn-cpgeo-utils-triangulate-delaunay"></a>

## `triangulate_delaunay`

```cpp
[[nodiscard]] HalfEdgeMesh triangulate_delaunay(std::span<const Point2> p_points);
```

**功能**　对平面点集进行 Delaunay 三角剖分。坐标按最大绝对分量归一化，所有计算采用 `double`。方向判定复用 `planar_determinant`，圆内判定采用 `std::fma` 乘积补偿。圆内行列式的容差取各项绝对值上界之和的 `64 × std::numeric_limits<double>::epsilon()`。容差范围内按共圆处理，将对应三角形纳入本次插入空腔。该规则允许近共圆四边形采用等价对角线。

**作用域**　`cpgeo::utils`，命名空间函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_points` | 输入 | `std::span<const Point2>` | 平面上的顶点序列，输入顺序对应结果的顶点索引。 |

**返回值**　`HalfEdgeMesh`。逆时针有向三角面，索引引用原平面点集。

<a id="fn-cpgeo-utils-triangulate-unit-sphere"></a>

## `triangulate_unit_sphere`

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

## `optimize_edge_flips`

```cpp
void optimize_edge_flips(std::span<const Point3> p_vertices,
                                                   HalfEdgeMesh &p_topology, std::size_t p_max_iterations,
                                                   std::span<const Point3> p_reference_points = {},
                                                   std::size_t p_fixed_count = 0,
                                                   const MeshQualityOptions &p_quality = {}, std::size_t p_copy_vertex_count = 0);
```

**功能**　通过翻转内部边降低统一网格质量总代价。每次比较包括替换两面的面代价、两面共享边的法向项、四条周边与固定邻面之间的法向项。下降超过 `1e-10 × max(1, |原代价|)` 时尝试半边翻转。参考球坐标用于校验替换面的参考绕序，半边结构维护流形连接及固定边。提交前通过 [FaceIndex](mesh_quality.md#物理相交检查) 检查替换面之间及其与保留面之间的内部相交。

**作用域**　`cpgeo::utils`，命名空间函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_vertices` | 输入 | `std::span<const Point3>` | 计算三角形质量所用的顶点坐标。 |
| `p_topology` | 输入/输出 | `HalfEdgeMesh &` | 原地翻边的半边对象。连接与顶点入口同步更新。 |
| `p_max_iterations` | 输入 | `std::size_t` | 翻边迭代上限。 |
| `p_reference_points` | 输入 | `std::span<const Point3>` | 与物理顶点逐一对应的可选参考球坐标，用于校验新面绕序。 |
| `p_fixed_count` | 输入 | `std::size_t` | 保护固定前缀内部的边。 |
| `p_quality` | 输入 | `const MeshQualityOptions &` | 统一评分所用的软角度及目标间距。默认值为 `MeshQualityOptions{}`。 |
| `p_copy_vertex_count` | 输入 | `std::size_t` | 对称缝合时每份副本的顶点数，用于保护副本面。默认 0。 |

**返回值**　`void`。翻边直接更新借用的半边对象，保留原顶点索引。

## 顶点前缀重排

```cpp
[[nodiscard]] std::vector<Index> move_vertices_to_front(TriangleMesh &p_mesh,
                                                        std::span<const Index> p_first_vertices);
```

**功能**　`cpgeo::utils` 按指定次序排列固定点，同步更新顶点坐标与半边拓扑的顶点编号。其余顶点保持原相对顺序。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入输出 | `TriangleMesh &` | 参与重排的物理网格或参考网格。 |
| `p_first_vertices` | 输入 | `std::span<const Index>` | 按目标顺序给出的互异原编号。重建传入固定种子，对称传入主区固定点对应的完整轨道。 |

**返回值**　`std::vector<Index>`，按旧编号查询新编号。重复或越界的输入编号触发 `std::invalid_argument`。[声明](../../src/include/utils/triangulation.h)
