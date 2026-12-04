<a id="ref-half-edge-mesh"></a>

# 半边拓扑

[内核目录](../cpp_kernel.md) · [声明](../../src/cpp/include/half_edge_mesh.h) · [实现](../../src/cpp/src/half_edge_mesh.cpp)

三角面绕序确定半边方向。对偶表描述面间邻接，顶点入口表支持一环遍历和边界环提取。

```cpp
class HalfEdgeMesh
{
public:
    static constexpr Index m_invalid = -1;
    HalfEdgeMesh() = default;
    HalfEdgeMesh(std::size_t p_vertex_count, std::vector<Triangle> p_triangles);
    void validate() const;
    void append_faces(std::span<const Triangle> p_triangles, std::size_t p_vertex_count = 0);
    void replace_faces(std::span<const Index> p_face_indices, std::span<const Triangle> p_triangles);
    void replace_cavity(std::span<const Index> p_removed_faces, std::span<const Triangle> p_triangles);
    void remap_vertices(std::span<const Index> p_vertex_indices, std::size_t p_vertex_count);
    void reverse_winding();
    void remesh_edges(std::span<const std::array<Index, 3>> p_split_edges,
                      std::span<const Index> p_collapses, std::span<const Index> p_vertex_indices,
                      std::size_t p_vertex_count);
    [[nodiscard]] std::span<const Triangle> triangles() const noexcept;
    [[nodiscard]] std::size_t vertex_count() const noexcept;
    [[nodiscard]] Index outgoing(Index p_vertex) const;
    [[nodiscard]] Index origin(Index p_edge) const;
    [[nodiscard]] static Index next(Index p_edge) noexcept;
    [[nodiscard]] Index twin(Index p_edge) const;
    template <class Visitor>
    void visit_closed_fan(Index p_vertex, const Visitor &p_visit, bool p_reverse = false) const;
    [[nodiscard]] EdgeFlipCandidate edge_flip_candidate(Index p_edge) const;
    [[nodiscard]] std::vector<std::vector<Index>> boundary_loops() const;
    [[nodiscard]] bool flip_edge(Index p_edge);
    [[nodiscard]] bool flip_edge(const EdgeFlipCandidate &p_candidate);

private:
    void ensure_connectivity() const;

    std::size_t m_vertex_count = 0;
    std::vector<Triangle> m_triangles;
    mutable std::vector<Index> m_twins;
    mutable std::vector<Index> m_outgoing;
    mutable bool m_connectivity_dirty = false;
};
```

## 网格所有权与编辑批次

`TriangleMesh` 持有坐标和 `HalfEdgeMesh`，`MeshView` 通过引用借用拓扑。构建、参考球参数化、采样、重建、对称与翻边沿用半边对象。索引数组的导入导出集中在 C ABI 和文件边界。`triangles()` 借用所有者内部的面存储，供积分与质量评价使用。动态规划中的单面候选、回溯面和局部积分模板属于临时运算数据。

拓扑编辑通过可写引用独占进行。结构编辑批次完成后，`validate()` 或首次邻接查询建立一次有效连接缓存。原地翻边直接更新相关对偶与顶点入口。参考球节点初始化只生成节点坐标，连接借用控制网格的半边对象。对并行读者发布之前，独占阶段完成 `validate()`。并行工作线程只读共享同一连接。

## 半边编号与边界约定

保存有向三角网格的半边拓扑。顶点与面的编号沿用输入顺序。面 `f` 的第 `i` 条半边编号为 `3*f+i`，起点是该面的第 `i` 个顶点。各半边共享一张对偶索引表，各顶点保存一条出半边。边界顶点的入口为沿面绕序出发的边界半边。孤立顶点入口和边界半边的对偶索引取 `m_invalid`（−1）。

<a id="half-edge-mesh-public"></a>

## 公有接口

| 成员函数 | 访问级别 | 功能 | 输入及返回值 |
| --- | --- | --- | --- |
| `HalfEdgeMesh` | 公有（`public`） | 建立半边配对，验证边的绕序和顶点的一环连通性。 | `vertex_count` 为含孤立顶点的顶点总数，`triangles` 为按值传入的有向三角面。越界顶点、退化或重复面、绕序冲突及单边关联超过两个面或顶点一环分裂引发 `std::invalid_argument`，索引容量溢出引发 `std::length_error`。 |
| `triangles` | 公有（`public`） | 读取当前三角面。 | 空参数。返回借用的只读视图，有效期至下一次拓扑编辑、赋值或销毁。 |
| `vertex_count` | 公有（`public`） | 读取顶点总数。 | 空参数。返回含孤立顶点的顶点数。 |
| `outgoing` | 公有（`public`） | 定位顶点的一环遍历入口。 | 输入顶点索引 `vertex`，返回出半边索引或 `m_invalid`。 |
| `origin` | 公有（`public`） | 读取半边起点。 | 输入半边索引 `edge`，返回顶点索引。 |
| `next` | 公有（`public`），静态（`static`） | 沿面绕序前进一条半边。 | 输入半边索引 `edge`，返回同一面内的下一条半边索引。 |
| `twin` | 公有（`public`） | 沿共享边跨面。 | 输入半边索引 `edge`，返回反向半边索引或 `m_invalid`。 |
| `visit_closed_fan` | 公有（`public`） | 从 `outgoing(p_vertex)` 按序遍历闭合一环。 | `p_visit` 接收出半边编号。默认按 `next(twin(edge))` 前进，`p_reverse=true` 按 `twin(next(next(edge)))` 前进。孤立顶点产生空序列，开口顶点扇触发 `std::invalid_argument`。 |
| `edge_flip_candidate` | 公有（`public`） | 提取翻边前后两面在共享对角线处的绕序。 | `p_edge` 是内部半边。结果为 `EdgeFlipCandidate`，边界半边触发 `std::invalid_argument`。 |
| `flip_edge(const EdgeFlipCandidate &p_candidate)` | 公有（`public`） | 提交同一拓扑生成的候选及其替换面。 | 成功返回 `true`。面槽已改变或替换对角线已占用返回 `false`。 |
| `boundary_loops` | 公有（`public`） | 沿面绕序追踪全部边界环。 | 空参数。返回各环的顶点序列，每个环的起点记录一次。闭合网格返回空序列。 |
| `flip_edge` | 公有（`public`） | 替换内部对角线，更新两侧三角面、对偶关系和顶点入口。 | 输入半边索引 `edge`。成功返回 `true`。边界边或已存在的目标对角线返回 `false`。几何质量和参考域定向由上层算法判定。 |

## 公有编辑接口

| 定义 | 功能 | 输入与结果 |
| --- | --- | --- |
| `HalfEdgeMesh()` | 建立空的拓扑所有者。 | 顶点数与面数均为零。 |
| `void validate() const` | 完成待提交编辑的邻接构建与流形校验。 | 成功后缓存供只读并行共享，重复有向边、绕序冲突或分离的顶点扇产生 `std::invalid_argument`。 |
| `void append_faces(std::span<const Triangle> p_triangles, std::size_t p_vertex_count = 0)` | 追加面批次并保留原面编号。 | `p_triangles` 借用本次追加的面。`p_vertex_count` 指定扩展顶点范围，零表示沿用当前范围。 |
| `void replace_faces(std::span<const Index> p_face_indices, std::span<const Triangle> p_triangles)` | 原地替换相同数量的面槽。 | 两个视图按行对应，其他面编号保持原值。 |
| `void replace_cavity(std::span<const Index> p_removed_faces, std::span<const Triangle> p_triangles)` | 移除面片并添加新的空腔剖分。 | 保留面的相对顺序，新增面位于末尾。 |
| `void remap_vertices(std::span<const Index> p_vertex_indices, std::size_t p_vertex_count)` | 重排顶点编号。 | `p_vertex_indices` 为旧编号到新编号的映射，已移除的孤立点取 `m_invalid`。有效缓存的对偶关系直接复用。 |
| `void reverse_winding()` | 反转整体面绕序。 | 面编号保持原值，对偶编号和顶点入口同步重排。 |
| `void remesh_edges(std::span<const std::array<Index, 3>> p_split_edges, std::span<const Index> p_collapses, std::span<const Index> p_vertex_indices, std::size_t p_vertex_count)` | 批量分裂、收缩独立边并压缩顶点编号。 | 分裂行包含两端点与新增点。收缩表记录原点的保留目标或 `m_invalid`。编号表覆盖扩展顶点范围。 |

编辑方法的返回类型为 `void`，调用方通过同一半边对象读取结果。批次中间的切割片可以暂时带有分离顶点扇，完整拼接后的 `validate()` 建立最终的对偶和顶点入口缓存。面视图的有效期至下一次拓扑编辑、赋值或销毁。

## 私有函数

| 定义 | 功能 |
| --- | --- |
| `void ensure_connectivity() const` | 依据编辑标记刷新对偶与顶点入口缓存，验证边绕序、重复面及顶点扇连通性。只读阶段直接复用已准备的缓存。 |

## 顶点一环遍历

从 `outgoing(vertex_index)` 开始，以 `twin(next(next(half_edge_index)))` 访问同一顶点的下一张关联面。闭合一环以回到起始半边为终点，边界一环以 `m_invalid` 为终点。翻边后，半边编号仍指向同一面内的位置，该位置的端点可能改变。
