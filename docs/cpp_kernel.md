# CPGEO C++ 内核参考

内核以物理控制网格描述形状，以单位球作为查询与采样的公共参考域。模块按数据流排列。公开接口的参数、返回值与调用约定见 [C API 参考](api.md)。

## 模块索引

| 模块 | 职责 |
| --- | --- |
| [共享数据类型](cpp_kernel/types.md) | 结构体与枚举规定物理网格、参考域、稀疏权重、群作用与求解器之间的数据交换格式。 |
| [半边拓扑](cpp_kernel/half_edge_mesh.md) | 三角面绕序确定半边方向。对偶表描述面间邻接，顶点入口表支持一环遍历和边界环提取。 |
| [曲面入口](cpp_kernel/surface.md) | CPGEO 持有当前几何状态，用读写锁协调批量查询、候选构建和状态提交。 |
| [参考球构建](cpp_kernel/surface_builder.md) | 构建器将闭合零亏格控制网格参数化到单位球，并按弦长计算支撑半径。 |
| [曲面映射与基函数](cpp_kernel/surface_mapper.md) | 映射器对活跃支撑域计算归一化权重，并按控制点坐标的加权和求物理位置及导数。 |
| [采样与重建](cpp_kernel/surface_reconstructor.md) | 重建器借用构建器与映射器，生成采样网格与候选控制网格。 |
| [B 样条拟合与 STEP 实体导出](cpp_kernel/spline_exporter.md) | 导出器划分参数域，拟合共享边界的双三次 B 样条面片，缝合面片并写出闭合实体。 |
| [对称重建](cpp_kernel/surface_symmetry.md) | 有限群确定主区域。内核复制主区域的控制点和面，在物理空间连接交口与条带，再按轨道整理固定点。 |
| [支撑域索引](cpp_kernel/support_index.md) | 索引以单位球弦长为距离，利用八叉树定位查询点的叶块，返回支撑球覆盖该点的控制点编号。 |
| [三角面与法向质量](cpp_kernel/mesh_quality.md) | 面内角、边长和相邻法向共同定义几何代价。条带搜索与翻边优化使用同一套评分函数。 |
| [批量行求值](cpp_kernel/parallel_rows.md) | 批量查询按连续行分块。各任务写入独立的结果区间，输出顺序与查询顺序一致。 |
| [参数图微分](cpp_kernel/chart_derivatives.md) | 在指定正交标架下计算逆球极投影的一阶及二阶导数，供基函数与物理映射应用链式法则。 |
| [运行时线程配置](cpp_kernel/runtime.md) | 进程级线程上限与线程局部预算共同控制一次内核操作的并发度。 |
| [固定 UV 坐标变换](cpp_kernel/surface_functions.md) | 固定标架的极点为参考球北极。两个批量入口在单位球坐标与二维参数坐标间转换。 |
| [共轭梯度求解](cpp_kernel/conjugate_gradient.md) | 迭代器从零向量出发，使用 CSR 矩阵与向量的乘积求解对称正定线性方程组。 |
| [局部球极参数图](cpp_kernel/sphere_frame.md) | 切向基与极点构成局部正交标架。投影和提升在同一标架中互为逆映射。 |
| [三角剖分与翻边](cpp_kernel/triangulation.md) | 平面点和参考球点生成有向三角网格。已有连接通过局部翻边降低物理空间中的几何代价。 |
| [对称生成元](cpp_kernel/symmetry_generators.md) | 镜面法向或旋转轴确定单个物理空间等距变换，矩阵采用行优先的 3 × 4 仿射格式。 |

<a id="section-overview"></a>

## 内核概览

`CPGEO` 是曲面的操作入口。它直接持有曲面状态、读写锁及四个组件。构建器生成配套的几何状态和搜索索引，映射器读取这份状态，重建器借用二者完成采样与重建。对称组件由物理控制网格生成候选网格和对应表。样条拟合与 STEP 导出通过 `SplineExporter` 的静态函数执行，拟合数据由本次调用或返回的拟合结果持有。

```mermaid
classDiagram
    CPGEO *-- SurfaceState : m_state
    SurfaceState *-- SupportIndex : m_support_index
    CPGEO *-- SurfaceBuilder : m_builder
    CPGEO *-- SurfaceMapper : m_mapper
    CPGEO *-- SurfaceReconstructor : m_reconstructor
    CPGEO *-- SurfaceSymmetry : m_symmetry
    CPGEO ..> SplineExporter : 拟合与导出
    SplineExporter ..> SurfaceMapper : 查询物理位置
    SurfaceReconstructor --> SurfaceBuilder : 借用
    SurfaceReconstructor --> SurfaceMapper : 借用
```

### 术语、索引与生命周期

| 术语 | 约定 |
| --- | --- |
| 命名空间 | 曲面及共享类型位于 `cpgeo`，内部组件位于 `cpgeo::detail`，通用算法位于 `cpgeo::utils`。代码块保留各声明所在作用域中的名字。 |
| 计数与坐标 | V、F、N、K 分别表示顶点数、三角面数、查询点数、所有查询行的活跃控制点条目总数。物理坐标采用模型单位，参考球点为单位向量。 |
| 参考球与 UV | 固定球极投影为 (u,v)=(2x,2y)/(1−z)。参考球位置与基函数值查询接受北极 (0,0,1)。固定 UV 图的投影及其导数定义域为北极以外的参考球。分片局部求值的导数以传入的标架为准。 |
| 借用与所有权 | `std::span<const T>` 和只读引用借用输入存储。按值返回的网格、快照和数组拥有结果。重建器在自身生命周期内借用构建器与映射器。移动索引转移其内部存储。 |
| 并发与提交 | 同一曲面允许并发读取，修改时独占。一个操作观察同一版状态。拓扑更新先构建候选状态，成功后连同搜索索引一并提交。失败时保留入口状态。 |
| 接口层级 | 类章节先按公有接口和私有函数分组，组内按功能组织成员条目。`detail` 和 `utils` 中的公开成员供内核组件调用。私有嵌套类型的成员仍受外层类型可见范围约束。 |
