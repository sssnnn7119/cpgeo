# 批量行求值

[内核目录](../cpp_kernel.md) · [声明](../../src/include/utils/parallel_rows.h) · [实现](../../src/kernel/utils/parallel_rows.cpp)

批量查询按连续行分块。各任务写入独立的结果区间，输出顺序与查询顺序一致。

## 任务划分

`utils::map_rows(p_count, p_compute)` 预分配 `p_count` 个行结果。回调接收从零开始的行号，返回该行的独立对象。模板参数 `RowsPerWorker` 表示每个线程的最小行数，默认值为 64。分片拟合以整张面片为一行，采用 `for_each_row<1>` 在已有存储中更新控制网和验证记录。令行数为 $N$、线程预算为 $B$、最小行数为 $G$，工作块数为 $W=\min(B,\lfloor N/G\rfloor)$。$W<2$ 时由调用线程依次求值。$W\ge2$ 时按连续区间分块，余数均摊给前面的块，各块行数最多相差一行。

OpenMP 构建采用静态调度并在计算后传播工作线程异常。标准库实现通过 `std::async` 分派其余区间，调用线程计算首块，再通过 `future::get` 汇集结果。空输入返回空数组。

[运行时线程配置](runtime.md)
