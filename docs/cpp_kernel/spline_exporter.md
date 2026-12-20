<a id="type-detail-splineexporter"></a>

# B 样条拟合与 STEP 实体导出

[内核目录](../cpp_kernel.md) · [声明](../../src/include/detail/spline_exporter.h) · [实现](../../src/kernel/detail/spline_exporter.cpp)

`cpgeo::detail::SplineExporter` 通过静态函数组织参数分区、双三次样条逼近和闭合实体构造。拟合阶段读取[曲面映射](surface_mapper.md)，输出一组共享边界的 [`SplinePatch`](types.md#type-splinepatch)。写出阶段通过 Gmsh 的 OpenCASCADE 接口建立边界表示，保留各片的控制点与节点分段，按毫米解释物理坐标。

## 调用流程

| 曲面接口 | 内核数据流 | 结果 |
| --- | --- | --- |
| [`CPGEO::export_step`](surface.md#fn-cpgeo-surface-export-step) | 在曲面读锁内拟合面片，释放读锁后直接将面片交给写出器 | 指定路径的 STEP 文件 |
| [`CPGEO::fit_spline_patches`](surface.md#fn-cpgeo-surface-fit-spline-patches) | 在曲面读锁内拟合面片，将结果的所有权交给调用方 | [`SplineFit`](types.md#type-splinefit) 持有面片、参数图与误差统计 |
| `SplineExporter::write_step` | 借用已有的面片序列，缝合公共边界并写入文件 | 指定路径的 STEP 文件 |

直接导出在内核中传递面片序列，C 接口仅接收曲面句柄、文件路径和拟合选项。分步调用可读取面片数据或复用同一组面片。

## 参考球参数化与分区

设 $q_i$ 为第 $i$ 个单位球节点，$r_i$ 为其支撑半径。标准参数图采用径向映射 $c=q/\lVert q\rVert_\infty$，逆映射为 $q=c/\lVert c\rVert_2$。立方体的六个根面依次对应 $+X,-X,+Y,-Y,+Z,-Z$。根面内的两个坐标由 $[-1,1]$ 线性映射至 $[0,1]$。负向根面交换面内坐标轴，使各根面的局部方向一致。

对参考节点沿轴向集中的模型，导出器从二阶矩矩阵

$$
M=\frac{1}{N}\sum_{i=1}^{N}q_iq_i^{\mathsf T}
$$

的最大对角元对应坐标轴出发，执行 32 次幂迭代得到主方向 $d$。当 $d^{\mathsf T}Md\geq 0.68$ 时，按 $d^{\mathsf T}q_i$ 的符号将节点分为两组。在每组中，支撑半径的第 90 百分位数达到最小值 $r_{\min}$ 的 16 倍时，以 $(r_{\min}/r_i)^2$ 为权重求节点方向的加权和，再归一化。两组均满足该条件且两极方向内积为负时启用轴向参数图，其余情形采用标准参数图。

轴向参数图以北极、切向和副切向建立正交标架，将两极附近的球极投影区域分别映射到立方体上下端面，端面半径参数为 $\min(0.25,2r_{\min})$。中间区域沿投影射线的对数半径线性插值，形成四个侧面。拟合结果中的 [`AxialChart`](types.md#type-axialchart) 保存标架、两极位置关系和半径参数。

初始分区从六个根面开始。每轮选择参考节点最多的子区，优先沿较长参数轴切分。参数中点两侧各含至少四分之一节点时采用中点，其余情形选取排序后中部两个节点坐标的均值。切分位置落在数据端点时取数据范围中点。切分沿同一立方体坐标轴传播到所有跨越该位置的子区，使相邻片具有一致的边界分区。每片的目标参考节点数由 [`FitOptions::m_target_nodes`](types.md#type-fitoptions) 给出。

## 双三次控制网

设某一参数方向的分段端点为 $0=t_0<t_1<\cdots<t_m=1$。三次夹持样条的两端重数为 4，内部节点重数为 1。展开后的节点向量为

$$
T=(0,0,0,0,t_1,\ldots,t_{m-1},1,1,1,1).
$$

该方向共有 $m+3$ 个基函数，即分段端点数加二。记两个方向的基函数数目为 $n_u,n_v$，控制点为 $P_{ij}$，曲面为

$$
S(u,v)=\sum_{i=0}^{n_u-1}\sum_{j=0}^{n_v-1}
N_{i,3}(u;T_u)N_{j,3}(v;T_v)P_{ij}.
$$

沿两轴取 Greville 配点 $\xi_i=(T_{i+1}+T_{i+2}+T_{i+3})/3$。记 $\Phi(u,v)$ 为子区参数映射至参考球的方向，$X(q)$ 为源曲面在该方向的物理位置。对配点 $(\xi_a,\eta_b)$ 构造目标点阵 $Q_{ab}=X(\Phi(\xi_a,\eta_b))$，两轴配点矩阵分别为

$$
A_{ai}=N_{i,3}(\xi_a;T_u),\qquad B_{bj}=N_{j,3}(\eta_b;T_v).
$$

对每个物理坐标分量，控制网 $P$ 满足 $APB^{\mathsf T}=Q$。先沿 $u$ 轴求解 $AY=Q$，再沿 $v$ 轴求解 $BP^{\mathsf T}=Y^{\mathsf T}$。每个参数点涉及四个活动三次基函数，配点矩阵以带状结构存储。同一轴的各条坐标线复用一次矩阵分解。

导出器按立方体坐标轴和参数区间标识参数带。同一参数带共享分段值。相邻面片的边界控制点以 Greville 配点在立方体上的位置为键，统一采用分片顺序中首个对应控制点的物理坐标。公共边的分段、重数和控制点由此保持一致。

## 位置误差与接缝细化

每个分段沿参数轴取起点、四分之一点、中点和四分之三点，末段补入终点。两个方向的采样值组成张量积网格，并追加子区内原有参考节点的局部参数。设共得到 $K$ 个验证样本，统计量为

$$
e_k=\lVert S(u_k,v_k)-X(\Phi(u_k,v_k))\rVert_2,\qquad
e_{\max}=\max_k e_k,\qquad
e_{\mathrm{rms}}=\sqrt{\frac{1}{K}\sum_{k=1}^K e_k^2}.
$$

每个双三次单元覆盖 $5\times5$ 个等距验证点。规则网格或原参考节点的误差超过公差时，导出器依据四阶差分选取细化方向。设 $Q_{ij}=X(\Phi(u_i,v_j))$ 为单元内的目标位置，定义

$$
D_u=\max_{0\le j\le4}\left\|\sum_{i=0}^{4}(-1)^i\binom{4}{i}Q_{ij}\right\|_2,\qquad
D_v=\max_{0\le i\le4}\left\|\sum_{j=0}^{4}(-1)^j\binom{4}{j}Q_{ij}\right\|_2.
$$

在固定另一参数的条件下，单元内的三次多项式具有零四阶差分。因此 $D_u,D_v$ 反映两个参数方向上目标曲面偏离三次多项式的程度。较大者对应的参数区间进入细化集合，两者相等时同时细化。四阶差分用于选方向，位置公差仍由全部验证样本的 $e_{\max}$ 判定。验证过程按行扫描，以五行缓冲区复用相邻单元的公共采样点。

各参数带合并同一区间的细化请求并在区间中点插入分段值。单轴分段数由 `m_max_spans` 限定。细化请求达到分段上限且位置误差仍超差时，选取最大误差面片所标记的参数带，双向均有标记时优先选择平均分段宽度较大的方向。对已分成 $m$ 段的参数带，以中间节点 $c=t_{\lfloor(m+1)/2\rfloor}$ 切分。两侧按 $t/c$ 和 $(t-c)/(1-c)$ 映射至各自的单位参数域，使子带各自继承约一半的原有分段。该操作适用于分段上限至少为 4 的配置，各带最多递归切分 6 层。

接缝采样点以单位法向 $n=(S_u\times S_v)/\lVert S_u\times S_v\rVert_2$ 表征面片的切平面方向。位置误差达标后，按公共立方体坐标配对法向，以 $\theta=\arccos(\operatorname{clamp}(n_1\cdot n_2,-1,1))$ 计算接缝夹角。公共边界曲线决定沿缝切向量。当夹角大于 $0.24^\circ$ 时，在接缝两侧分别细化垂直接缝的端部参数区间，以改善横向导数。角点同时细化相交的两个端部区间。角度细化至多执行两轮，每轮后重新检查位置误差。最终结果记录实测最大接缝角，单位为度。

## 拟合结果复用

一次拟合过程中，参数子区的边界和两轴分段共同决定其插值问题。导出器保留各片的控制网和验证统计，仅重算参数域或节点分段发生变化的面片。公共边界统一后，接收新边界控制点的邻片也重新验证。切分参数带时，原子区保留顺序，新子区追加至末尾，统计量始终按子区顺序归并。

每张面片的插值和验证各自复用一个[位置求值工作区](surface_mapper.md)，保存候选控制点下标和径向权重。工作区在面片内部逐点复用，线程之间各自持有存储。

## 曲面缝合与实体构造

1. 设置几何容差 $10^{-7}$ 和长度单位毫米，逐片建立 B 样条面。CPGEO 按 $i n_v+j$ 存储控制点，Gmsh 按 $j n_u+i$ 接收几何点编号。导出器外层遍历 $j$，内层遍历 $i$，同步传入 $n_u$、两个方向的次数、分段端点及重数。
2. 开启 Gmsh 曲面环的缝合选项，由 OpenCASCADE 合并几何重合的边。以缝合所得的壳为外边界创建体。
3. 完成全部面片和体的构造后，将 OpenCASCADE 几何一次同步至 Gmsh 模型。
4. 提取体的边界面集合 $F$，核对面数与拟合面片总数。对所有面联合求边界，成对公共边相互抵消，闭合壳满足 $\partial F=\varnothing$。再由体积分计算体积 $V$，要求 $V$ 有限且 $V>0$。曲面的几何自交检测由调用方单独执行。

## 导出范围与内存

Gmsh 逐点删除构造点时，每个点均触发边关联查询和点编号上界的重新计算。内核将构造点、原始面片和缝合后的实体保存在同一个临时模型中，启用 `Geometry.OCCExportOnlyVisible`，批量隐藏所有几何对象，再单独显示通过闭合性检查的体。STEP 写出器从该体遍历所属的壳、面、边与顶点。导出结束后，内核统一释放临时模型。

设第 $k$ 张面片的两个方向各有 $n_{u,k}$ 和 $n_{v,k}$ 个基函数，临时模型同时保留的构造点数为 $\sum_k n_{u,k} n_{v,k}$。该策略以较高的峰值内存换取批量处理效率。

## 会话和文件

内核用互斥锁串行执行 Gmsh 建模与写文件操作。已有 Gmsh 会话时，记录当前模型、终端输出设置、几何容差、目标单位和可见实体导出选项。离开作用域时恢复各项设置。由内核初始化的会话在导出结束时释放。应用程序直接调用 Gmsh 时需协调同一进程内的模型访问时序。

内核在目标文件的父目录下创建临时目录，将实体写入 `solid.step`。写入成功且文件含有数据时，将临时文件重命名为目标路径。异常退出时清理临时资源，保留原目标文件。

## 公有接口

<a id="fn-cpgeo-detail-splineexporter-fit"></a>

### `fit`

```cpp
[[nodiscard]] static SplineFit fit(const SurfaceState &p_source, const FitOptions &p_options);
```

**功能**　在指定的采样位置公差内，以双三次 B 样条面片逼近曲面。

**所属类**　`cpgeo::detail::SplineExporter`。

**访问级别**　公有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceState &` | 提供本次操作所需几何和映射的原曲面。 |
| `p_options` | 输入 | `const FitOptions &` | 位置公差、单轴分段上限与每片目标节点数。 |

**返回值**　`SplineFit`。拟合面片、参数图以及位置误差与接缝误差统计。

<a id="fn-cpgeo-detail-splineexporter-write-step"></a>

### `write_step`

```cpp
static void write_step(std::span<const SplinePatch> p_patches, const std::filesystem::path &p_path);
```

**功能**　将已拟合的面片缝合为单一闭合实体，并将其边界表示写入 STEP 文件。

**所属类**　`cpgeo::detail::SplineExporter`。

**访问级别**　公有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_patches` | 输入 | `std::span<const SplinePatch>` | 调用期间借用的面片序列。控制网按 $[u][v]$ 存放，$v$ 变化最快。 |
| `p_path` | 输入 | `const std::filesystem::path &` | STEP 目标路径。 |

**返回值**　`void`。基础版抛出 `cpgeo::detail::GmshUnavailable`。

## 私有函数

### B 样条面片拟合

<a id="fn-cpgeo-detail-splineexporter-partition-spline-tiles"></a>

#### `partition_spline_tiles`

```cpp
[[nodiscard]] static std::vector<SplineTile> partition_spline_tiles(const SurfaceState &p_source,
    const std::optional<AxialChart> &p_chart, const FitOptions &p_options);
```

**功能**　按每片目标参考节点数对参考域进行分片。

**所属类**　`cpgeo::detail::SplineExporter`。

**访问级别**　私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceState &` | 提供本次操作所需几何和映射的原曲面。 |
| `p_chart` | 输入 | `const std::optional<AxialChart> &` | 轴向参数图，空值选择标准立方体球面参数图。 |
| `p_options` | 输入 | `const FitOptions &` | 位置公差、单轴分段上限与每片目标节点数。 |

**返回值**　`std::vector<SplineTile>`。分配了节点的参数子区，各子区记录根面和 UV 范围。

<a id="fn-cpgeo-detail-splineexporter-fit-spline-tiles"></a>

#### `fit_spline_tiles`

```cpp
[[nodiscard]] static SplineFit fit_spline_tiles(const SurfaceState &p_source, std::vector<SplineTile> p_tiles,
    const std::optional<AxialChart> &p_chart, const FitOptions &p_options);
```

**功能**　拟合带公共边界曲线的相邻面片，并在规定分段上限内细化。每轮按库级线程上限并行求解发生变化的面片。公共边界控制点按分片顺序统一后，重新验证受影响的面片，记录位置误差、接缝法向和待细化的节点区间。误差平方和先在片内累计，再按分片顺序汇总。位置误差达标后比较接缝法向并应用角度细化判据。

**所属类**　`cpgeo::detail::SplineExporter`。

**访问级别**　私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceState &` | 提供本次操作所需几何和映射的原曲面。 |
| `p_tiles` | 输入 | `std::vector<SplineTile>` | 待拟合参数子区及各自的范围和参考节点。 |
| `p_chart` | 输入 | `const std::optional<AxialChart> &` | 轴向参数图，空值选择标准立方体球面参数图。 |
| `p_options` | 输入 | `const FitOptions &` | 位置公差、单轴分段上限与每片目标节点数。 |

**返回值**　`SplineFit`。双三次面片及独立验证采样点上的误差。

#### `share_spline_boundaries`

```cpp
static void share_spline_boundaries(std::span<const SplineTile> p_tiles, std::span<SplinePatch> p_patches,
                                    std::span<SplineTileCheck> p_checks);
```

**功能**　按分片顺序遍历公共边和角点，同一立方体参数位置采用首次出现的样条控制点坐标。

**访问级别**　私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_tiles` | 输入 | `std::span<const SplineTile>` | 本轮有序参数子区。 |
| `p_patches` | 输入输出 | `std::span<SplinePatch>` | 与子区一一对应的拟合面片，原地统一边界控制点。 |
| `p_checks` | 输入输出 | `std::span<SplineTileCheck>` | 每片的验证统计。公共控制点改变时，清空相应记录，供本轮重算。 |

**返回值**　`void`。

#### `check_spline_tile`

```cpp
[[nodiscard]] static SplineTileCheck check_spline_tile(const SurfaceState &p_state, const SplineTile &p_tile,
                                                       const SplinePatch &p_patch, const std::optional<AxialChart> &p_chart,
                                                       double p_tolerance);
```

**功能**　逐点检查单片规则网格和该片的原参考节点，按行、列复用规则网格上的基函数。接缝采样点同时计算单位法向。

**访问级别**　私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_state` | 输入 | `const SurfaceState &` | 原曲面的物理坐标映射。 |
| `p_tile` | 输入 | `const SplineTile &` | 子区边界及所属参考节点。 |
| `p_patch` | 输入 | `const SplinePatch &` | 已统一边界控制点的面片。 |
| `p_chart` | 输入 | `const std::optional<AxialChart> &` | 参考球参数图，空值选择标准立方体球面图。 |
| `p_tolerance` | 输入 | `double` | 模型单位下的采样位置误差上限。 |

**返回值**　`SplineTileCheck`。采样点数、误差平方和、最大位置误差、两个方向的待细化区间标记及按采样顺序排列的接缝法向。

#### `tile_cube_site`

```cpp
[[nodiscard]] static Point3 tile_cube_site(const SplineTile &p_tile, const Point2 &p_parameters);
```

**功能**　将子区局部 UV 坐标转换为公共边界匹配所用的立方体坐标。

**访问级别**　私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_tile` | 输入 | `const SplineTile &` | 子区所在根面及其参数范围。 |
| `p_parameters` | 输入 | `const Point2 &` | 单位正方形内的局部 UV 坐标。 |

**返回值**　`Point3`。立方体表面上的三维坐标。

### 样条参数域与配点辅助函数

#### `select_axial_chart`

```cpp
[[nodiscard]] static std::optional<AxialChart> select_axial_chart(const SurfaceSnapshot &p_geometry);
```

**功能**　根据参考节点二阶矩和两极支撑半径，选择适合节点分布的轴向参数图。

**访问级别**　`SplineExporter` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_geometry` | 输入 | `const SurfaceSnapshot &` | 参考节点及其支撑半径。 |

**返回值**　`std::optional<AxialChart>`，轴向参数图或标准立方体球面图标记。

#### `to_cube`

```cpp
[[nodiscard]] static Point3 to_cube(const Point3 &p_reference_point, const std::optional<AxialChart> &p_chart);
```

**功能**　将参考球方向转换为拟合所用的立方体表面坐标。

**访问级别**　`SplineExporter` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_reference_point` | 输入 | `const Point3 &` | 世界坐标系中的单位参考球方向。 |
| `p_chart` | 输入 | `const std::optional<AxialChart> &` | 轴向参数图。空值选择标准立方体球面参数图。 |

**返回值**　`Point3`，位于 `[-1,1]³` 边界上的坐标。

#### `from_cube`

```cpp
[[nodiscard]] static Point3 from_cube(const Point3 &p_cube, const std::optional<AxialChart> &p_chart);
```

**功能**　将立方体表面坐标转换为参考球方向。

**访问级别**　`SplineExporter` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_cube` | 输入 | `const Point3 &` | 位于 `[-1,1]³` 边界上的坐标。 |
| `p_chart` | 输入 | `const std::optional<AxialChart> &` | 轴向参数图。空值选择标准立方体球面参数图。 |

**返回值**　`Point3`，参考球上的单位向量。

#### `face_axes`

```cpp
[[nodiscard]] static std::array<int, 2> face_axes(Index p_face);
```

**功能**　确定根面的两个面内坐标轴及其正向顺序。

**访问级别**　`SplineExporter` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_face` | 输入 | `Index` | 按 +X、−X、+Y、−Y、+Z、−Z 排列的根面编号。 |

**返回值**　`std::array<int,2>`，递增 U、V 对应的坐标轴编号。

#### `cube_site`

```cpp
[[nodiscard]] static Point3 cube_site(Index p_face, double p_u_parameter, double p_v_parameter);
```

**功能**　将归一化根面参数嵌入立方体表面。

**访问级别**　`SplineExporter` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_face` | 输入 | `Index` | 根面编号。 |
| `p_u_parameter` | 输入 | `double` | 根面 U 参数，范围 `[0,1]`。 |
| `p_v_parameter` | 输入 | `double` | 根面 V 参数，范围 `[0,1]`。 |

**返回值**　`Point3`，立方体表面坐标。

#### `spline_sites`

```cpp
[[nodiscard]] static std::vector<double> spline_sites(std::span<const double> p_breaks);
```

**功能**　计算夹持三次 B 样条的 Greville 配点。

**访问级别**　`SplineExporter` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_breaks` | 输入 | `std::span<const double>` | 单参数轴的有序互异节点，包含区间首尾值。 |

**返回值**　`std::vector<double>`，每个控制点对应一个配点参数。

#### `evaluate_patch`

```cpp
[[nodiscard]] static PatchEvaluation evaluate_patch(const SplinePatch &p_patch, const CubicBasis &p_u_basis,
                                                    const CubicBasis &p_v_basis, bool p_tangents);
```

**功能**　使用预先计算的单轴基函数求面片位置，并按需计算接缝切向量。

**访问级别**　`SplineExporter` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_patch` | 输入 | `const SplinePatch &` | 拟合面片及其两轴节点。 |
| `p_u_basis` | 输入 | `const CubicBasis &` | U 方向活跃基函数的起始索引、基值和一阶导数。 |
| `p_v_basis` | 输入 | `const CubicBasis &` | V 方向活跃基函数的起始索引、基值和一阶导数。 |
| `p_tangents` | 输入 | `bool` | 接缝采样取 `true`，同时计算 U、V 切向量。 |

**返回值**　`PatchEvaluation`，位置及请求的切向量。

#### `spline_dot_product`

```cpp
[[nodiscard]] static double spline_dot_product(const Point3 &p_first_vector,
                                                const Point3 &p_second_vector);
```

**功能**　按坐标轴顺序计算轴向参数图使用的向量内积。

**访问级别**　`SplineExporter` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_first_vector` | 输入 | `const Point3 &` | 第一个参考空间向量。 |
| `p_second_vector` | 输入 | `const Point3 &` | 第二个参考空间向量。 |

**返回值**　`double`，逐坐标乘积之和。

#### `normalize_spline_direction`

```cpp
[[nodiscard]] static Point3 normalize_spline_direction(Point3 p_direction);
```

**功能**　按轴向样条参数图的范数计算顺序归一化方向。

**访问级别**　`SplineExporter` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_direction` | 输入 | `Point3` | 按值传入的长度大于零的参考空间方向。 |

**返回值**　`Point3`，归一化方向。

#### `spline_knot`

```cpp
[[nodiscard]] static double spline_knot(std::span<const double> p_breaks, int p_knot_index);
```

**功能**　从互异节点读取含重复端点的完整夹持三次节点向量。

**访问级别**　`SplineExporter` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_breaks` | 输入 | `std::span<const double>` | 单参数轴的有序互异节点，包含区间首尾值。 |
| `p_knot_index` | 输入 | `int` | 完整节点向量中的节点编号。 |

**返回值**　`double`，对应节点值。

#### `evaluate_cubic_basis`

```cpp
[[nodiscard]] static CubicBasis evaluate_cubic_basis(std::span<const double> p_breaks,
                                                     double p_parameter);
```

**功能**　通过 Cox–de Boor 递推计算四个活动三次基函数及其一阶导数。

**访问级别**　`SplineExporter` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_breaks` | 输入 | `std::span<const double>` | 单参数轴的有序互异节点，包含区间首尾值。 |
| `p_parameter` | 输入 | `double` | 该参数轴上的归一化查询坐标。 |

**返回值**　`CubicBasis`，首个活动基函数编号、四个基函数值及一阶导数。

#### `solve_spline_axis`

```cpp
[[nodiscard]] static std::vector<Point3> solve_spline_axis(std::span<const double> p_breaks,
                                                           std::vector<Point3> p_values,
                                                           int p_stride, int p_lines);
```

**功能**　对一个参数轴分解带状配点矩阵，依次求解各条坐标线。

**访问级别**　`SplineExporter` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_breaks` | 输入 | `std::span<const double>` | 单参数轴的有序互异节点，包含区间首尾值。 |
| `p_values` | 输入 | `std::vector<Point3>` | 按值转移的物理采样点阵。 |
| `p_stride` | 输入 | `int` | 同一条线相邻采样点的存储间隔。 |
| `p_lines` | 输入 | `int` | 共享配点矩阵的采样线数量。 |

**返回值**　`std::vector<Point3>`，完成该轴求解的点阵。

#### `split_strip`

```cpp
[[nodiscard]] static std::vector<SplineTile> split_strip(std::vector<SplineTile> p_tiles,
                                                         int p_axis, double p_split_coordinate);
```

**功能**　沿公共立方体坐标切分经过该坐标的参数子区，维持相邻分片的共形分区。

**访问级别**　`SplineExporter` 的私有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_tiles` | 输入 | `std::vector<SplineTile>` | 按值转移的当前参数子区。 |
| `p_axis` | 输入 | `int` | 立方体坐标轴编号。 |
| `p_split_coordinate` | 输入 | `double` | 范围 `[0,1]` 内的根面切分位置。 |

**返回值**　`std::vector<SplineTile>`，各参考节点归属唯一子片的更新分区。

## 私有类型

<a id="type-detail-splineexporter-splinetile"></a>

### `SplineExporter::SplineTile`

[头文件](../../src/include/detail/spline_exporter.h)

```cpp
struct SplineTile
{
    Index m_face{};
    std::array<double, 4> m_bounds{};
    std::vector<Point2> m_nodes;
};
```

**访问级别**　`SplineExporter` 的私有（`private`）嵌套结构体。

**功能**　记录根面上的 UV 子区及分配给它的参考球节点。

### `SplineExporter::CubicBasis`

```cpp
struct CubicBasis
{
    Index m_first;
    std::array<double, 4> m_value;
    std::array<double, 4> m_derivative;
};
```

**访问级别**　`SplineExporter` 的私有（`private`）嵌套结构体。

**功能**　记录查询参数所在区间的首个活动基函数索引及四个三次基函数的值和一阶导数。

### `SplineExporter::PatchEvaluation`

```cpp
struct PatchEvaluation
{
    Point3 m_position;
    Point3 m_tangent_u;
    Point3 m_tangent_v;
};
```

**访问级别**　`SplineExporter` 的私有（`private`）嵌套结构体。

**功能**　记录单个面片参数点的位置与沿 U、V 方向的切向量。

### `SplineExporter::SeamProbe`

```cpp
struct SeamProbe
{
    Point2 m_parameters;
    Point3 m_normal;
};
```

**功能**　保存边界采样点的面片局部参数与单位法向。接缝统计将局部参数转换为立方体表面坐标，用于相邻面片间的法向配对。

### `SplineExporter::SplineTileCheck`

```cpp
struct SplineTileCheck
{
    std::size_t m_sample_count{};
    double m_squared_error_sum{};
    double m_max_error{};
    std::array<std::vector<bool>, 2> m_split_intervals;
    std::vector<SeamProbe> m_seam_probes;
};
```

**功能**　按面片记录验证样本数、位置误差平方和、最大位置误差、两个参数方向的区间细化标记和接缝采样结果。各片的统计量按分片顺序汇总。
