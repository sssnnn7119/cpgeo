<a id="ref-utils-conjugate-gradient"></a>

# 共轭梯度求解

[内核目录](../cpp_kernel.md) · [声明](../../src/cpp/include/utils/conjugate_gradient.h) · [实现](../../src/cpp/src/utils/conjugate_gradient.cpp)

迭代器从零向量出发，使用 CSR 矩阵与向量的乘积求解对称正定线性方程组。

## 稀疏矩阵迭代

取 $x_0=0$、$r_0=b$、$p_0=r_0$。第 $k$ 步按 CSR 行区间累加 $v_k=Ap_k$，然后依次计算

$$
\alpha_k=\frac{r_k^Tr_k}{p_k^Tv_k},\qquad
x_{k+1}=x_k+\alpha_k p_k,\qquad r_{k+1}=r_k-\alpha_k v_k .
$$

$$
\beta_k=\frac{r_{k+1}^Tr_{k+1}}{r_k^Tr_k},\qquad
p_{k+1}=r_{k+1}+\beta_kp_k .
$$

停止原因与当前解一同返回。矩阵向量积缓冲区在本步后半段暂存候选解，更新完成后交换缓冲区。

<a id="fn-cpgeo-utils-conjugate-gradient"></a>

## `conjugate_gradient`

```cpp
[[nodiscard]] CgResult conjugate_gradient(CsrMatrixView p_matrix, std::span<const double> p_right_hand_side,
                                          const CgOptions &p_options);
```

**功能**　从零初值用共轭梯度法求解 CSR 方程组 Ax=b。

**作用域**　`cpgeo::utils`，命名空间函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_matrix` | 输入 | `CsrMatrixView` | 对称正定系数方阵的 CSR 视图。 |
| `p_right_hand_side` | 输入 | `std::span<const double>` | 右端向量，每个矩阵行对应一个分量。 |
| `p_options` | 输入 | `const CgOptions &` | 绝对残差容限、曲率阈值和迭代上限。 |

**返回值**　`CgResult`。停止原因及最后一个有限迭代解，到达迭代上限或发生数值中断时仍返回该解。
