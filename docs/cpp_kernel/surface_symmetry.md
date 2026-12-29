<a id="section-symmetry"></a>

<a id="type-detail-surfacesymmetry"></a>

# 对称重建

[内核目录](../cpp_kernel.md) · [声明](../../src/include/detail/surface_symmetry.h) · [实现](../../src/kernel/detail/surface_symmetry.cpp)

有限群确定主区域。内核复制主区域的控制点和面，在物理空间连接交口与条带，再按轨道整理固定点。

## 从切割到固定点编号

设标称控制点间距为 $h>0$，顶点的净距为其到主区域各边界平面的最小有向距离。主区域内侧取正值。

1. **选取主区域。** 旋转扇区内出现多个连通分量时，先按对称关系选取一组切缝，接回其余切缝。三个顶点的有效净距均大于 $10^{-8}h$ 的源面进入初始面集。沿开放边界按目标宽度剥离，并记录边界边及其相邻群元素。
2. **调整边界。** 内核先缝合原候选，再对具备补点条件的源边尝试细分或恢复原顶点。调整候选须包含原候选的全部主点。评估范围包含同侧新增面、跨副本面及含新增顶点的细分面。
3. **复制与配对。** 每个群元素复制主区域的顶点和面，反射副本反转面绕序。每条接口链匹配一条伙伴链，多路交口以环上已有顶点为极点构造三角扇。
4. **逐条缝合。** 在更新后的两条边界链上进行三步前瞻，每次提交首个操作。每个新增面消耗一个边界顶点。两条链的顶点数为 $m,n$ 时，最终生成 $m+n-2$ 个面。闭环的重复首点计入链长。
5. **优化与编号。** 内核对跨副本三角面尝试翻边，按面包围盒的横坐标排序，沿扫描轴检查缝合面与邻近面的相交。输出时先排列主侧固定点的完整轨道，再排列自由点，同步重排三角面和对应表。

目标切宽依次取 $h$ 的 0.18、0.09、0、0.36、0.54、0.72、0.90、1.00 倍。实现按保留源点编号序列去重。控制网格对称与重建对称均按[统一网格质量标准](mesh_quality.md)选择平均代价较低的候选。最小角达到 15° 且最大相邻法向代价至多为 1 时提前结束。当前最佳候选出现小于 5° 的角、超过 $2.5h$ 的边或超过 1 的相邻法向代价时，搜索可延伸至 0.36 和 0.54 倍间距。上述阈值仅控制搜索范围。后三个宽度用于前五种宽度全部求解失败的情况。

## 旋转主区与切缝分组

对绕同一轴的 $n$ 重旋转，主方向确定第一个扇区。相邻扇区之间的旋转记为 $R$。镜面保持独立的几何裁切，带有多组独立旋转边界的组合群沿用原有的半空间选区。

1. 按三角形重心所在扇区分类，沿半边的孪生边遍历同扇区的相邻面。每个连通分量作为区域图的一个节点，跨区共享边记录相邻区域对。同一对区域之间的接口共同参与合并。
2. 将区域的面积重心旋转至下一扇区，以该扇区内最近的区域重心确定候选对应关系。对相邻区域对同时施加 $R$，连续旋转 $n$ 次后回到原区域对，且每一步均有对应接口，形成一组候选切缝。
3. 每次仅保留一组切缝。其余接口通过并查集合并两端的区域。每次合并两个不同的集合，连通块数减少一。接受包含 $n$ 个连通块且沿保留接口依次对应 $n$ 个不同副本的方案。多个有效方案按各块留在对应扇区内的原面面积之和择优。
4. 主方向所在扇区的保留接口起点确定主区。接回的分支沿用原控制点、坐标和源面。实际切缝附近继续执行整面裁切和边界剥离。跨界分支的副本与其他副本之间进行相交检查。

以三重旋转为例，第一组接口为 $AB,AC,BC$，第二组为 $AD,BE,CF$。保留第一组得到 $AD,BE,CF$ 三块。保留第二组得到 $ABC,D,E,F$ 四块。第一组满足目标。

## 调用顺序

`build_group` 依次调用 `prepare_cut_domain` 建立群作用、逆变换索引表和切面，并通过 `select_primary_region` 缓存控制点归属，`select_stitched_cut` 搜索切宽与边界细分方案，`validate_cut_clearance` 检查控制点到切面的净距，`index_fixed_orbits` 将固定点轨道编入输出前缀。

每个候选区域的 `copy_and_stitch` 按以下次序生成网格。

1. `copy_primary_patch` 复制主区顶点与三角面，记录主点和副本的对应关系。
2. `copied_edge_windings` 统计有向边关联，`pair_interfaces` 配对边界链。
3. `connect_junctions` 连接多路交口，确定剩余拉链的边界。
4. `select_zipper_strip` 按几何对齐代价遍历接口起点。`stitch_strip_path` 按三步累计能量选择首个操作，遇到冲突按操作回退。首个可行起点的正反向结果按整条带平均代价择优。
5. `optimize_closed_seams` 校验闭合性，在接缝区域进行局部翻边并复核相交关系。

## 同侧补面与跨链连接

当前前沿由两条剩余边界链 $A=(A_1,A_2,\ldots)$ 与 $B=(B_1,B_2,\ldots)$ 表示。每步从更新后的前沿生成下列操作。表中顶点顺序表示三角形组成，实际绕序由边界方向和反射标记确定。

| 操作 | 新增面 | 前沿更新 |
| --- | --- | --- |
| $S_A$ | $A_1 A_2 A_3$ | 保留 $A_1$，移去 $A_2$ |
| $S_B$ | $B_1 B_2 B_3$ | 保留 $B_1$，移去 $B_2$ |
| $C_A$ | $A_1 A_2 B_1$ | 移去 $A_1$ |
| $C_B$ | $A_1 B_1 B_2$ | 移去 $B_1$ |

同侧补面要求三点的固定标记一致、两条连续边已存在且弦为新增边。前沿移去的点仍保留在网格内。例如 $S_A$ 将链首更新为 $(A_1,A_3,A_4,\ldots)$，下一步可以继续同侧补面 $A_1 A_3 A_4$，也可以在 $B$ 侧补面或选择任一方向跨链连接。

**同源链配对**　两链长度相同且对应顶点逐点同源时，一次操作包含两个面。同侧补面同步生成两侧的对应面。跨链连接按所选对角线生成互补的两个面。对应的两个面共同试探、提交和回退，故每步有一组同侧补面和两种跨链连接。

### 三步前瞻

设 $M$ 为当前网格，$P$ 为一条合法操作序列产生的面集。记 $E_\triangle$ 为[三角形形状和边长代价](mesh_quality.md)，$E_N$ 为共边法向代价，$\mathcal N(P;M)$ 为 $M\cup P$ 中至少有一面属于 $P$ 的无序共边面片对。每条共边计一次。

$$
\Delta E(P\mid M)=\sum_{T\in P}E_\triangle(T)+
\sum_{\{T,U\}\in\mathcal N(P;M)}E_N(T,U).
$$

记 $r$ 为剩余操作数，$d=\min(3,r)$。在逐步更新的前沿上，选择平均增量最低的合法序列，仅提交其首个操作。

$$
(a_1^*,\ldots,a_d^*)=\arg\min_{(a_1,\ldots,a_d)\in\mathcal F_d(M)}
\frac{\Delta E(P\mid M)}{|P|}.
$$

普通链的三步窗口最多包含 $4^3=64$ 条序列。同源链的三步窗口最多包含 $3^3=27$ 条序列。窗口结束时若仍有待缝区域，则验证至少存在一个合法的后继操作，评分范围仍为前 $d$ 步。每条路径的新增面数在同一窗口中相等，因此排序可直接使用能量和。各项代价非负，部分路径的累计代价达到当前最优完整路径的代价时即可剪枝。

### 局部能量缓存

缓存的作用域为单个条带的一次定向搜索。每个有序顶点三元组保存面代价、与原网格的邻接法向代价、包围盒和几何可行性。相交的包围盒对应的候选面对共享一条缓存记录，其中保存相交判定或共边法向代价。仅共顶点的两个面之间法向贡献为零。

候选面记录已核对的提交前缀长度。前缀增长后只补算新增部分，试探路径的临时贡献按当前路径分别累加。实际回退时恢复前沿与有向边占用状态，更新前缀版本号。各候选面下次访问时按版本重建前缀累计值，几何与面片对缓存继续复用。正反向比较直接使用各自已提交面的累计能量除以面数。

## 有限群与接口配对

设群元素为 $g(x)=R_gx+t_g$，群阶为 $k$，主方向为单位向量 $v$。内核从恒等变换出发，以生成元复合得到群元素表。所有原点像的平均值 $c=k^{-1}\sum_g g(0)$ 是群的公共固定点。对表中从下标 1 开始的每个群元素，取法向 $n_g=(v-R_gv)/\lVert v-R_gv\rVert$。点 $x$ 到该切面的有向距离为 $n_g^T(x-c)$，各距离的最小值即切割阶段使用的净距。

接口的配对单位是整条边界链。群乘法确定相邻副本，逆变换定位伙伴边界。对同一接口组的多条链，设 $A_{ab}$ 为源链 $a$ 与目标链 $b$ 的配对代价，增广路算法求 $\min_{\pi}\sum_a A_{a,\pi(a)}$，其中 $\pi$ 为伙伴链编号的置换。选定两条链后，顶点连接由条带搜索决定。例如左链含 4 点、右链含 3 点时，一条完整路径缩短左链 3 次、右链 2 次，共生成 5 个三角面。

## 条带回退与验收

1. 在每次试探中检查正面积、已有边关联、绕序及三维内部相交。有向边表记录当前路径中的边占用，包围盒用于筛选相交候选。
2. 当前层候选耗尽时，撤销上一个已提交操作，恢复两条链和已提交能量，重新选择上一层余下的候选。收尾时通过半边网格检查顶点周围的三角扇，失败时继续搜索。
3. 每个起点的两个遍历方向各取首条可行条带。双向均成功时按整条带平均代价择优。双向均失败时尝试下一起点。每个方向首轮最多回退 64 次，全部切宽和边界方案均失败后上限增至 4096 次。搜索范围耗尽时报告求解失败。
4. 所有条带完成后检查整体闭合性与相交关系。翻边后的网格再次接受检查，失败时恢复翻边前的有效网格。

两条链长为 $m,n$ 时，条带搜索栈及已提交路径占用 $O(m+n)$ 空间。若访问了 $F$ 个不同的候选面，缓存了 $K$ 个包围盒相交的面片对，则缓存空间为 $O(F+K)$。前瞻深度固定，实际耗时还受碰撞检测、回退及起点搜索影响。

<a id="symmetry-public"></a>

## 公有接口

### `build_group`

```cpp
[[nodiscard]] SymmetricMesh build_group(const SurfaceSnapshot &p_source, const SymmetryGroup &p_options,
    std::optional<std::reference_wrapper<const SurfaceState>> p_surface = {}) const;
```

**功能**　对镜面、旋转和组合生成元求有限闭包。保留主区域的原控制点和完整三角形，按群元素复制。镜面两侧用三角带连接对应边，周期边界用有序边界链缝合，交汇处使用已有边界点封口。创建副本顶点的同时写入主点、目标点和变换编号。最终按固定前缀排列顶点，同步重编号三角面和对应三元组。保留的主侧固定点与全部副本组成输出固定前缀。重建采样调用可启用一次边中点细分回退。原搜索全部失败后，细分跨越有效切面的边，再执行切割和缝合搜索。固定点之间的边保留原连接。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_source` | 输入 | `const SurfaceSnapshot &` | 原物理曲面。 |
| `p_options` | 输入 | `const SymmetryGroup &` | 生成元、主区域和固定点选项。 |
| `p_surface` | 输入 | `std::optional<std::reference_wrapper<const SurfaceState>>` | 重建时借用的原曲面，提供镜面采样位置和导数求值，允许一次边中点细分回退。默认空值对应直接处理控制网格。 |

**返回值**　`SymmetricMesh`，包含输出网格和共享变换表。

<a id="symmetry-private"></a>

## 私有函数

### `has_seam_conflict`（私有静态函数）

```cpp
[[nodiscard]] static bool has_seam_conflict(const TriangleMesh &p_mesh, std::span<const Triangle> p_triangles);
```

**功能**　检查交口扇形面片中的重复有向边和三角面内部相交。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `const TriangleMesh &` | 只读借用物理控制点及当前已有三角面。 |
| `p_triangles` | 输入 | `std::span<const Triangle>` | 待检查的候选三角面，采用网格控制点编号。 |

**返回值**　`bool`，存在冲突时返回 `true`。

### `stitching_context`（私有静态函数）

```cpp
[[nodiscard]] static StitchingContext stitching_context(const TriangleMesh &p_mesh, std::span<const Index> p_first,
                                           std::span<const Index> p_second = {});
```

**功能**　按接缝边界的包围区域整理已有面的关联和碰撞范围，供同一局部求解复用。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `const TriangleMesh &` | 只读借用物理控制点及当前已有三角面。 |
| `p_first` | 输入 | `std::span<const Index>` | 第一侧有序边界的顶点序列。 |
| `p_second` | 输入 | `std::span<const Index>` | 第二侧有序边界的顶点序列。 |

**返回值**　`StitchingContext`，边关联、候选源面编号及对应包围盒。

### `boundary_compatible`（私有静态函数）

```cpp
[[nodiscard]] static bool boundary_compatible(const TriangleMesh &p_mesh, const StitchingContext &p_context,
                         const Triangle &p_triangle);
```

**功能**　检查候选三角面的正面积、已有边关联、绕序和局部几何相交。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `const TriangleMesh &` | 只读借用物理控制点及当前已有三角面。 |
| `p_context` | 输入 | `const StitchingContext &` | 本次局部求解复用的边关联及相邻面范围。 |
| `p_triangle` | 输入 | `const Triangle &` | 采用最终物理绕序的候选三角面。 |

**返回值**　`bool`，候选面连接的可行标记。

### `candidate_cost`（私有静态函数）

```cpp
[[nodiscard]] static double candidate_cost(const TriangleMesh &p_mesh, const StitchingContext &p_context,
                      const Triangle &p_triangle, const MeshQualityOptions &p_limits);
```

**功能**　累加 `utils::triangle_quality_cost` 和候选面与已有相邻面之间的 `utils::normal_difference_cost`，作为统一目标的单面贡献。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `const TriangleMesh &` | 只读借用物理控制点及当前已有三角面。 |
| `p_context` | 输入 | `const StitchingContext &` | 本次局部求解复用的边关联及相邻面范围。 |
| `p_triangle` | 输入 | `const Triangle &` | 采用最终物理绕序的候选三角面。 |
| `p_limits` | 输入 | `const MeshQualityOptions &` | 最小角、相邻法向及目标边长。 |

**返回值**　`double`，正面积候选面的累计代价。退化面对应$+\infty$。

### `patch_cost`（私有静态函数）

```cpp
[[nodiscard]] static double patch_cost(const TriangleMesh &p_mesh, const StitchingContext &p_context,
                                        std::span<const Triangle> p_triangles,
                                        const MeshQualityOptions &p_limits);
```

**功能**　对完整候选片累加统一面代价、与已有边界的法向代价及片内每条共享边的一次法向代价，供交口极点选择。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `const TriangleMesh &` | 物理控制点及片外已有面。 |
| `p_context` | 输入 | `const StitchingContext &` | 本次候选片的已有边关联。 |
| `p_triangles` | 输入 | `std::span<const Triangle>` | 候选片的完整面集合。 |
| `p_limits` | 输入 | `const MeshQualityOptions &` | 统一软目标及当前缝合配置。 |

**返回值**　`double`，完整候选片的平均代价。

### `stitch_strip_path`（私有静态函数）

```cpp
[[nodiscard]] static StripResult stitch_strip_path(
    std::span<const Index> p_first, std::span<const Index> p_second, const TriangleMesh &p_mesh,
    const StitchingContext &p_context, bool p_reverse, const CutDomain &p_domain,
    std::span<const Index> p_sources);
```

**功能**　按三步前瞻的平均能量增量选择同侧补面与跨链连接。逐面检查已有网格和当前条带，候选耗尽时回退。收尾阶段通过半边结构校验条带连通关系。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_first` | 输入 | `std::span<const Index>` | 第一侧有序边界的顶点序列。 |
| `p_second` | 输入 | `std::span<const Index>` | 第二侧有序边界的顶点序列。 |
| `p_mesh` | 输入 | `const TriangleMesh &` | 只读借用物理控制点及当前已有三角面。 |
| `p_context` | 输入 | `const StitchingContext &` | 覆盖两条边界的碰撞和边关联数据。 |
| `p_reverse` | 输入 | `const bool` | 反射副本的面绕序调整标记。 |
| `p_domain` | 输入 | `const CutDomain &` | 网格质量目标、固定点标记和单次搜索的回退上限。 |
| `p_sources` | 输入 | `std::span<const Index>` | 主区控制点对应的源点编号，供固定点识别和同源链配对使用。 |

**返回值**　`StripResult`，条带半边拓扑与平均能量。

### `validate_restored`（公有静态函数）

根据生成元重算群闭包，对照存档中的 3 × 4 仿射矩阵、主点、群像和变换编号。每个输出顶点在轨道表内恰好出现一次，固定前缀覆盖完整轨道。恢复成功后沿用存档拓扑和编号。

### `validate_seams`（公有静态函数）

```cpp
static void validate_seams(const TriangleMesh &p_mesh, std::size_t p_preserved_faces);
```

**功能**　遍历面邻接关系，并按包围盒排序筛选涉及新增面的相交候选对。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `const TriangleMesh &` | 只读借用物理控制点及当前已有三角面。 |
| `p_preserved_faces` | 输入 | `const std::size_t` | 受保护的复制原面前缀长度。 |

**异常**　`NumericalError` 表示候选连接的拓扑、面积或内部相交检查触发异常。

### `cutting_planes`（私有静态函数）

```cpp
[[nodiscard]] static std::vector<CuttingPlane> cutting_planes(
    std::span<const AffineTransform> p_group, const Point3 &p_center, const Point3 &p_direction);
```

**功能**　根据有限群 `p_group`、公共中心 `p_center` 和主区域内部方向 `p_direction` 构造有向边界平面。返回 `std::vector<CuttingPlane>`，其顺序对应群元素表中从下标 1 开始的各项。

### `active_boundaries`（私有静态函数）

```cpp
[[nodiscard]] static std::vector<char> active_boundaries(
    std::span<const CuttingPlane> p_planes, const Point3 &p_direction);
```

**功能**　在 `p_planes` 中识别主区域的实际边界，`p_direction` 为区域内部方向。返回 `std::vector<char>`，逐平面记录其边界标记。

### `select_primary_region`（私有静态函数）

```cpp
[[nodiscard]] static std::vector<Membership> select_primary_region(
    const TriangleMesh &p_mesh, const CutDomain &p_domain);
```

**功能**　建立旋转扇区的面连通分量和区域邻接图，调用 `select_seam_orbit` 选取切缝组，按入射面归属标记跨界分支。各次切宽搜索复用同一份标记。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `const TriangleMesh &` | 闭合的源控制网格。 |
| `p_domain` | 输入 | `const CutDomain &` | 对称变换、主方向、公共固定点和有效切面。 |

**返回值**　`std::vector<Membership>`。空数组表示采用几何选区。逐点标记包括按几何裁切的 `geometric`、接回主区的 `restored` 和归入其他副本的 `excluded`。

### `select_seam_orbit`（私有静态函数）

```cpp
[[nodiscard]] static std::vector<char> select_seam_orbit(
    std::span<const SectorRegion> p_regions, const std::set<std::pair<Index, Index>> &p_seams,
    const AffineTransform &p_step, std::size_t p_order);
```

**功能**　按旋转对应关系逐组试切，合并其余接口，检查连通块数及保留接口的循环对应关系。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_regions` | 输入 | `std::span<const SectorRegion>` | 各面连通分量的扇区编号、面积重心和双倍面积。 |
| `p_seams` | 输入 | `const std::set<std::pair<Index, Index>> &` | 共享边两侧的区域编号对。 |
| `p_step` | 输入 | `const AffineTransform &` | 从主扇区到下一扇区的旋转变换。 |
| `p_order` | 输入 | `std::size_t` | 旋转阶数及目标连通块数。 |

**返回值**　`std::vector<char>`，按区域编号排列的主区掩码。候选全部失败时抛出 `NumericalError`。

### `cut_primary_region`（私有静态函数）

```cpp
[[nodiscard]] static CutRegion cut_primary_region(const TriangleMesh &p_mesh,
    std::span<const double> p_clearance, double p_margin, double p_tolerance,
    std::span<const Index> p_fixed_indices);
```

**访问级别**　私有（`private`）。

**功能**　先按主区有效净距标记完整原面，再从保留区域的实际开放边界生长删除条带。距离较近的内部区域保持原面。条带扩展检查剩余顶点扇形、边界接触和固定点支撑，细颈处保留较窄条带。强制切割产生的多接口顶点作为交口保留，最终曲面的顶点扇形由完整接缝恢复。粗网格中的源边保留两侧接口来源，供镜面与旋转连接使用。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_mesh` | 输入 | `const TriangleMesh &` | 闭合、有向原控制网格。 |
| `p_clearance` | 输入 | `std::span<const double>` | 各控制点的有效净距。接回的分支仅受镜面限制，归入其他副本的点取负值。 |
| `p_margin` | 输入 | `double` | 可选边界条带的目标宽度，单位沿用物理网格。 |
| `p_tolerance` | 输入 | `double` | 切缝点的距离判定值。 |
| `p_fixed_indices` | 输入 | `std::span<const Index>` | 原控制点编号，参与条带扩展的保留检查。 |

**返回值**　`CutRegion`，包含完整面标记、使用中的控制点标记和有向边界来源。

### `extract_patch`

```cpp
[[nodiscard]] SymmetryPatch extract_patch(const TriangleMesh &p_source,
    const CutDomain &p_domain, double p_margin, std::span<const Index> p_collar_anchors) const;
```

**功能**　调用私有函数 `cut_primary_region` 进行面区域切割，保护内部小区域和细颈。按原舍弃面的来源标记接口所属的相邻群元素，保留多通路交口。同一条粗网格边的两侧接口采用各自的群标签。根据实际使用的面和接口整理控制点编号。

| 参数 | C++ 类型 | 说明 |
| --- | --- | --- |
| `p_source` | `const TriangleMesh &` | 原曲面物理控制网格。 |
| `p_domain` | `const CutDomain &` | 缓存的主区域切面、有效边界标记及物理控制点间距。 |
| `p_margin` | `double` | 边界条带的目标宽度，局部拓扑保护决定实际宽度。 |
| `p_collar_anchors` | `std::span<const Index>` | 可选，候选剥离阶段保护的固定点和可复用源点。 |

**返回值**　`SymmetryPatch`，包含候选控制点、三角面、源编号及开放边界信息。

若粗网格边连接两个保留面扇区，且两侧对应不同切面，则保留该边的两侧接口。细分回退中，仅以一个顶点连接主区、其余两个顶点均为独占新增点且三条边同属一个镜面的孤立面，在复制前移除，防止形成额外闭壳。

### `is_mirror`（私有静态函数）

```cpp
[[nodiscard]] static bool is_mirror(const CutDomain &p_domain, Index p_wall);
```

**功能**　通过逆元编号和线性部分的迹识别镜面反射。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_domain` | 输入 | `const CutDomain &` | 群作用和逆元索引表。 |
| `p_wall` | 输入 | `Index` | 接口对侧的群元素编号。 |

**返回值**　`bool`，镜面反射取 `true`。

### `space_mirror_samples`（私有静态函数）

```cpp
static void space_mirror_samples(SymmetryPatch &p_patch, const CutDomain &p_domain);
```

**功能**　对称重建时，沿原曲面调整切割后保留的近镜面自由采样点。设目标网格尺寸为 h，镜面净距小于 0.09h 的点以 0.18h 为单侧净距目标，镜像点对的间距目标为 0.36h。交口点选取最近镜面。固定点、细分新增点和纯旋转接口保持原坐标。

在以采样点为中心的球极投影参数图中，用原曲面一阶导数求满足净距增量的最短切向位移。候选参数点经参考球逆投影后在原曲面求值。每次试步检查支撑、主区净距、0.25h 位移上限和关联面的有向面积，逐次折半，最多试算六次。全部失败时保留原位置。后续重新参数化和控制点拟合仍为曲面近似过程。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_patch` | 输入输出 | `SymmetryPatch &` | 复制前主区及待更新的采样坐标。 |
| `p_domain` | 输入 | `const CutDomain &` | 原曲面引用、参考球采样点、镜面及固定点标记。 |

**返回值**　`void`。

### 切割后的边界调整

`plan_boundary_refinement` 根据边界链和相邻副本制定调整方案。用 $h$ 表示目标间距。常规边界顶点到切面超过 $h$，且与相邻副本对应边界的最近顶点相距超过 $2h$ 时，沿通向切面另一侧的源边寻找距切面约 $h/2$ 的控制点。剥离阶段可以保留落在 $[0.35h,0.75h]$ 内的合适原点。其余候选记录源边端点及插值权重，避开其他切面和过近的边端点。长度超过 $2h$ 的且至少含一个自由端点的边界边可以在中点细分，两端均为固定点时保留原边。

`subdivide_boundary_edges` 在同一源边两侧使用同一个新编号，沿原面绕序剖分，再提取主区域。原主点继续保留，新点按普通主点复制。原候选和调整候选均有效时，对跨副本面及含新增顶点的细分面评分。调整候选的平均代价更低时，选用调整候选。

### `minimum_assignment`（私有静态函数）

```cpp
[[nodiscard]] static std::vector<Index> minimum_assignment(
    std::span<const double> p_costs, std::size_t p_count);
```

**访问级别**　私有（`private`）。

**功能**　采用增广路和行列势求解最小费用一一匹配，统一确定多条接缝通路的对应伙伴。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_costs` | 输入 | `std::span<const double>` | 按行存储的方阵 `[p_count,p_count]`，$+\infty$表示禁用的配对。 |
| `p_count` | 输入 | `std::size_t` | 两侧接口数量。 |

**返回值**　`std::vector<Index>`，第 `i` 项为源接口 `i` 的目标接口编号。计算复杂度为 `O(p_count³)`。增广路搜索耗尽有限代价边时抛出 `NumericalError`。

### `pair_interfaces`（私有函数）

```cpp
[[nodiscard]] std::vector<SeamInterface> pair_interfaces(const SymmetryPatch &p_patch,
    const CutDomain &p_domain, const TriangleMesh &p_mesh, const EdgeWindings &p_windings) const;
```

**功能**　按群乘法确定相邻副本，按逆变换确定目标接口。镜面接口匹配同一条源边界的镜像。旋转接口匹配相邻扇区的逆向边界。180° 旋转采用旋转接口规则。各副本的三角形绕序依据变换行列式调整。多条边界通过最小费用一一匹配确定伙伴。闭环采用物理位置采样排序，每对接口保留最多三个起点，镜面同源闭环同样比较候选起点。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_patch` | 输入 | `const SymmetryPatch &` | 主区域完整面、边界链及相邻群元素。 |
| `p_domain` | 输入 | `const CutDomain &` | 有限群变换及各元素的逆变换索引，恒等变换位于首项。 |
| `p_mesh` | 输入 | `const TriangleMesh &` | 主侧原面及其副本。 |
| `p_windings` | 输入 | `const EdgeWindings &` | 复制原面的边使用方向。配对后该表继续用于连接交口。 |

**返回值**　`std::vector<SeamInterface>`，每项表示唯一的一对接口及其有序相位候选。

### `connect_junctions`

从复制面的有向边和待缝条带的有向边界中抵消反向边，得到各交口的边界环。同源镜像的成对余环加入条带列表。对其余每个交口，依次以环上的已有控制点为公共极点，尝试扇形剖分。按绕序和内部相交关系筛选三角扇，取三维总代价最低的一组面，先接上各支路的端边。

### `copy_and_stitch`

```cpp
[[nodiscard]] SymmetricMesh copy_and_stitch(const SymmetryPatch &p_patch,
    const CutDomain &p_domain) const;
```

**功能**　复制主区域及其完整面，镜像副本反转绕序，并在创建顶点时记录对应表。先配对边界、连接多路交口，再按两条有序边界逐条缝合。闭环按三维位置选取至多三个起点。首个可行起点的双向结果按条带平均代价择优。

翻边器只处理替换前后均跨副本的三角面，复制面的连接保持原状。若翻边引入内部相交，内核恢复翻边前保存的缝合拓扑。

| 参数 | C++ 类型 | 说明 |
| --- | --- | --- |
| `p_patch` | `const SymmetryPatch &` | 持有原网格连接的主区域。 |
| `p_domain` | `const CutDomain &` | 群变换、三角面质量目标与每次搜索的回退上限。 |

**返回值**　`SymmetricMesh`，含闭合的候选网格与复制时生成的对应表。

## 私有类型

<a id="type-cuttingplane"></a>

### `SurfaceSymmetry::CuttingPlane`

[声明](../../src/include/detail/surface_symmetry.h) · [实现](../../src/kernel/detail/surface_symmetry.cpp)

```cpp
struct CuttingPlane
{
    Point3 m_normal{1., 0., 0.};
    double m_offset = 0.;
    [[nodiscard]] double signed_distance(const Point3 &p_point) const noexcept;
};
```

**访问级别**　`SurfaceSymmetry` 的私有（`private`）内部结构。

**功能**　表示物理空间中的有向切割平面，用于镜面、旋转和组合对称的主区域选取与切缝距离计算。平面方程为 `dot(m_normal, point) = m_offset`，正侧为保留侧。默认值表示通过原点、保留正 X 侧的 YZ 平面。

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_normal` | `Point3` | 指向保留侧的单位法向。 |
| `m_offset` | `double` | 沿该法向的有符号物理偏移。反选保留侧时，同时取反法向和偏移。 |

| 公有成员函数 | 输入 | 返回值与功能 |
| --- | --- | --- |
| `signed_distance` | `const Point3 &p_point`，物理点坐标。 | `double`，点到切割平面的有符号距离，保留侧取正。 |

### `SurfaceSymmetry::StitchingContext`

[头文件](../../src/include/detail/surface_symmetry.h)

```cpp
struct StitchingContext
{
    std::map<std::pair<Index, Index>, Index> m_incident_faces;
    struct FaceBounds
    {
        Index m_face;
        std::array<double, 6> m_box;
        double m_prefix_max;
    };
    std::size_t m_sweep_axis = 0;
    std::vector<FaceBounds> m_faces;
};
```

**访问级别**　`SurfaceSymmetry` 的私有（`private`）嵌套结构体。

**功能**　为条带搜索与交口剖分保存局部边关联表及碰撞候选。查询包围盒覆盖两侧全部候选控制点。组件先筛选包围盒相交的已有面，再建立这些面的边关联表。面编号继续采用原网格编号。候选边位于查询包围盒内，其全部已有相邻面参与局部建表，因此保留边关联数、绕序及法向评分。同一条带各候选起点复用边关联和碰撞数据。

| 字段 | C++ 类型 | 说明 |
| --- | --- | --- |
| `m_incident_faces` | `std::map<std::pair<Index, Index>, Index>` | 开放边存唯一邻面编号，多个面已占用的边记为 -1。 |
| `m_sweep_axis` | `std::size_t` | 两条边界整体包围盒跨度最大的坐标轴。 |
| `m_faces` | `std::vector<FaceBounds>` | 按选定轴的下界排序。查询时用前缀最大上界二分定位，再遍历可能重叠的面，依次核对三轴包围盒和三角形相交。 |

<a id="type-symmetrypatch"></a>

### `SurfaceSymmetry::SymmetryPatch`

[头文件](../../src/include/detail/surface_symmetry.h)

```cpp
struct SymmetryPatch
{
    TriangleMesh m_mesh;
    std::vector<Index> m_source_indices;
    std::vector<std::array<Index, 3>> m_boundary_edges;
    std::vector<std::array<Index, 2>> m_corner_neighbors;
};
```

**访问级别**　`SurfaceSymmetry` 的私有（`private`）嵌套结构体。

**功能**　持有主区域的原网格拓扑与边界信息。

| 字段 | C++ 类型 | 说明 |
| --- | --- | --- |
| `m_mesh` | `TriangleMesh` | 主区域原控制点和完整原面。 |
| `m_source_indices` | `std::vector<Index>` | 主区域顶点对应的源控制点编号。 |
| `m_boundary_edges` | `std::vector<std::array<Index,3>>` | 有向边起点、终点、相邻群元素编号。 |
| `m_corner_neighbors` | `std::vector<std::array<Index,2>>` | 原顶点邻域到达切割边界的记录，包含主顶点编号与相邻群元素编号。 |

<a id="type-cutregion"></a>

### `SurfaceSymmetry::CutRegion`

[头文件](../../src/include/detail/surface_symmetry.h)

```cpp
struct CutRegion
{
    std::vector<char> m_retained_faces;
    std::vector<char> m_face_vertices;
    std::vector<std::array<Index, 3>> m_boundary_edges;
};
```

**访问级别**　`SurfaceSymmetry` 的私有（`private`）嵌套结构体。

**功能**　保存面区域切割结果。

| 字段 | C++ 类型 | 说明 |
| --- | --- | --- |
| `m_retained_faces` | `std::vector<char>` | 按原三角形顺序记录完整面的保留标记。 |
| `m_face_vertices` | `std::vector<char>` | 按原控制点顺序记录完整保留面使用的顶点。提取主区域时并入最终保留的接口端点，统一生成局部编号。 |
| `m_boundary_edges` | `std::vector<std::array<Index,3>>` | 舍弃面绕序中的边起点、边终点及对角顶点，均采用原编号。 |

<a id="type-seaminterface"></a>

### `SurfaceSymmetry::SeamInterface`

[头文件](../../src/include/detail/surface_symmetry.h)

```cpp
struct SeamInterface
{
    Index m_source_copy = -1;
    Index m_source_neighbor = -1;
    bool m_reverse_faces = false;
    std::vector<Index> m_first_chain;
    std::vector<std::vector<Index>> m_second_candidates;
};
```

**访问级别**　`SurfaceSymmetry` 的私有（`private`）嵌套结构体。

**功能**　记录有限对称群下成对接缝的源侧标识、有序边界和相位候选。

| 字段 | C++ 类型 | 说明 |
| --- | --- | --- |
| `m_source_copy` | `Index` | 源副本的群元素编号。 |
| `m_source_neighbor` | `Index` | 源侧相对变换编号。 |
| `m_reverse_faces` | `bool` | 源副本的反射绕序标记。 |
| `m_first_chain` | `std::vector<Index>` | 第一条有序边界，采用复制后的控制点编号。 |
| `m_second_candidates` | `std::vector<std::vector<Index>>` | 目标边界的有序相位候选，最多三项。闭环重复首点表示闭合。 |

### `SurfaceSymmetry::StripResult`

```cpp
struct StripResult
{
    HalfEdgeMesh m_topology;
    double m_mean_cost;
};
```

**访问级别**　私有嵌套结构体。

**功能**　保存闭合条带的半边拓扑和每个新增面的平均能量增量。

### `SurfaceSymmetry::StripSearch`

**访问级别**　私有嵌套类。实例持有单个条带、单一遍历方向的搜索状态。

| 成员函数 | 访问级别 | 功能 |
| --- | --- | --- |
| `StripSearch` | 公有 | 绑定原网格、边界索引、源点对应关系和搜索参数。 |
| `run` | 公有 | 提交最优首步，维护回退栈，完成半边拓扑校验。 |
| `fixed`、`has_edge` | 私有 | 查询固定标记与当前边占用。 |
| `face_index`、`interaction` | 私有 | 复用候选面几何信息和面片对贡献。 |
| `append`、`rewind` | 私有 | 计算新增面能量，追加或撤销路径中的面。 |
| `candidates`、`faces_per_move` | 私有 | 根据当前前沿和配对关系生成合法操作类型及每步面数。 |
| `advance` | 私有 | 对当前操作的面逐一试探并更新前沿。 |
| `best_move` | 私有 | 搜索有限深度内的最优后续路径，按累计能量下界剪枝。 |
