<a id="ref-runtime"></a>

# 运行时线程配置

[内核目录](../cpp_kernel.md) · [声明](../../src/cpp/include/runtime.h) · [实现](../../src/cpp/src/runtime.cpp)

进程级线程上限与线程局部预算共同控制一次内核操作的并发度。

## `set_max_threads`

```cpp
void set_max_threads(std::size_t p_max_threads) noexcept;
```

**功能**　设置所有曲面共享的线程上限。每次并行操作在入口读取一次配置，将本次预算分配给子任务。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_max_threads` | 输入 | `std::size_t` | 0 表示运行时默认值，1 表示串行，大于 1 表示单次操作的线程数上限，含调用线程。 |

**返回值**　`void`。

## `get_max_threads`

```cpp
[[nodiscard]] std::size_t get_max_threads() noexcept;
```

**功能**　读取进程内共享的配置值。

**参数**　空参数列表。

**返回值**　`std::size_t`。初始值为 0。

## `thread_budget`

```cpp
[[nodiscard]] std::size_t thread_budget() noexcept;
```

**功能**　计算本次并行操作的线程预算。分片工作线程执行 `run_serially` 的任务期间取 1，其余调用使用库级配置。配置为 0 时，OpenMP 构建采用当前运行时的最大线程数，其他构建采用硬件并发数，硬件并发数返回 0 时取 1。

**参数**　空参数列表。

**返回值**　`std::size_t`。可分配给本次操作的线程数，至少为 1。

## `run_serially`

```cpp
void run_serially(const std::function<void()> &p_task);
```

**功能**　在调用线程上同步执行任务。任务中的内核调用共享一个线程额度。任务返回或抛出异常后恢复本线程先前的预算规则，其他线程各自使用原有预算。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_task` | 输入 | `const std::function<void()> &` | 分片调度器交给当前工作线程执行的任务。 |

**返回值**　`void`。任务抛出的异常传回调用方。
