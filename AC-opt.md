## Overview

优化策略总体保持 BP -> Stage1/2/3 的流程，但逐阶段修改。每一个修改点对应一次 git commit、本文档中的一个小节，以及一组性能指标变化。原始实验结果不进入仓库，但应当能从对应 commit 和下方命令复现。

实验配置如下：

- GPU: NVIDIA A100-PCIE-40GB
- CPU: Intel Xeon 8358
- code: `[[72,12,6]]`
- decoder: `BP-AC (GPU) BP9 K=64`
- physical error rate: `p=0.002`

编译参数：

```shell
nvcc -O3 -std=c++17 --shared -Xcompiler "-fPIC" \
    -o python/libbptac.so cuda/ac_decoder.cu cuda/ac_backend.cu
```

运行参数：

```shell
CUDA_MODULE_LOADING=EAGER BPTAC_DLL_PATH="$PWD/python/libbptac.so" python python/run_bbcode_benchmark_pgfast_release.py \
    --codes 72 --ps 0.002 --decoder-mode ac_only --max-shots 100000 --max-errors 100000 \
    --num-workers 1 --tag baseline_eager_p002_100000 --gpu-stage2-k 64 --clear-resume
```

本轮实验统一设置`CUDA_MODULE_LOADING=EAGER`。原因是默认`nvcc`编译产物包含`sm_52` cubin/PTX，在A100 `sm_80`上会触发PTX JIT。引入CUB后JIT成本显著增大；若使用CUDA lazy loading，首次kernel launch的JIT时间会落入`seconds_bp`对应的CUDA event区间，导致`tBP`被错误拉高。`CUDA_MODULE_LOADING=EAGER`将模块加载/JIT移动到初始化阶段，使BP/Stage1/2/3计时只覆盖实际kernel执行。

测试指标包括：

- **tBP**：BP 平均运行时间，单位为 `us/shot`。
- **t1**：Stage1 平均运行时间，单位为 `us/BP-failed shot`。
- **t2**：Stage2 平均运行时间，单位为 `us/BP-failed shot`。
- **t3**：Stage3 平均运行时间，单位为 `us/BP-failed shot`。
- **fBP**：BP 失败率。
- **fAll**：总逻辑错误率，使用 per-shot logical error rate。

## commit fdd09: Baseline

本次 commit 未涉及解码逻辑优化，仅：

- 调整 `.gitignore`，忽略默认生成的 `python/libbptac.so` 和 `test_results/`。
- 修复 `CUDA_CHECK` 宏定义中的续行错误，使 CUDA 后端可以正常编译。

基线结果如下。运行 `p=0.002`、`100000` shots；`max_errors=100000` 用于避免提前截停。

| metric | value |
|---|---:|
| tBP | 4.759 |
| t1 | 63.610 |
| t2 | 573.443 |
| t3 | 89.162 |
| fBP | 17.467% |
| fAll | 3.540e-3 |
| logical errors | 354 / 100000 |
| mean clusters / BP-failed shot | 17.139 |
| core throughput | 6891.06 shots/s |
| callback throughput | 6160.60 shots/s |

## commit 052fb: BP optimization

### 原理

BP是一种ODE离散演化。其非收敛行为大致可以分为三种情况：

1. 发散。
2. 极限环。
3. 局部过冲震荡。

前两者是由动力系统本身性质决定的，而局部过冲震荡是由显式Euler迭代引入的。这可以通过调整阻尼区分。即，将原来的BP更新行为 $m_{t+1}=F(m_t)$ 修改为阻尼BP：$m_{t+1}=(1 - \lambda) F(m_t) + \lambda m_t$。当 $\lambda$ 趋于1时系统变为ODE： $\frac{m_{t+1}-m_t}{1-\lambda}=F(m)-m$。从而，提高阻尼系数 $\lambda$ 后，局部过冲震荡会被明显改善，而发散和极限环的行为基本不变。

实验过程略。实验结论如下：

- 绝大多数BP非收敛情况对应的是局部过冲震荡。
- 几乎所有局部过冲震荡都具有一个极小的震荡核，即几个/几十个变量的硬判决周期性地flip，剩余的几千/几万个变量始终保持极低的LLR。
- 震荡核的周期通常较短，以2/4为主。也有少量的非2幂周期如22/46等。

综合上述结论，可以得到以下推论：

> BP posterior会概率性低估震荡核中某些列的错误率。

原因是震荡核中的变量的LLR会在极高/极低之间周期性变化，而BP的截断轮数对应的震荡相位是随机的。

### 改动

引入编译时常量参数$T$，默认值为2。含义为：BP输出的posterior不再是最后一轮的信息，而是最后$T$轮posterior的最大值。当$T=1$时退化为原始行为。

*P.S. 用mean代替max也试过了，效果差不多。*

### 效果

该改动理论上不影响BP收敛率，并且可能小幅增加BP的运行时间。本次运行中，显式分支实现没有带来可见的`tBP` overhead。运行命令同上，仅将`--tag`改为`bp_t2_eager_p002_100000`。

| metric | baseline | commit 052fb | change |
|---|---:|---:|---:|
| tBP | 4.759 | 4.570 | -4.0% |
| t1 | 63.610 | 47.392 | -25.5% |
| t2 | 573.443 | 550.359 | -4.0% |
| t3 | 89.162 | 84.603 | -5.1% |
| fBP | 17.467% | 17.623% | +0.156 pp |
| fAll | 3.540e-3 | 2.970e-3 | -16.1% |
| logical errors | 354 / 100000 | 297 / 100000 | -57 |
| mean clusters / BP-failed shot | 17.139 | 12.676 | -26.0% |
| core throughput | 6891.06 shots/s | 7484.21 shots/s | +8.6% |
| callback throughput | 6160.60 shots/s | 6498.49 shots/s | +5.5% |

*P.S. 该优化理论上会降低Stage1的平均Pivot次数，尤其是worst case下的尾部值。但实验本身不输出该指标，因而暂未进行深入分析。*

## commit 8ee8e: Stage1/2 Optimization

### 原理

Stage1的目标是使用尽可能少的列构造syndrome合法的初始解。其pivot选取规则中有两条启发式规则：

- the row must have a non-zero syndrome ($\sigma_i = 1$);
- choose a pair with maximal $p_j$.

规则2合理。因为Stage1/2本身的目标就是要在震荡核上构造搜索空间。规则1乍看是贪心启发式规则，但其背后真正的motivation需要结合Stage2的另一条搜索规则来看：

- is adjacent to a row that has been involved in a pivot operation in stage 1 or stage 2 (either as a pivot row, or by having a pivot row added to it)

下面解释这条规则背后的insight、合理性与冗余性。

#### SuperNode定义

Stage2定义了cluster formation。此处在静态的原始校验矩阵H上在没有pivot参与的情形下定义另一个概念：SuperNode。SuperNode是Tanner图上互不相邻的连通子图。形式化定义如下：

- 给定columns集合，任意两个columns相邻当且仅当**它们的row support相交**，从而定义一个图$G=(V, E)$。每个column是$E$中的一个节点。
- $G$的连通关系诱导了columns的一个划分。每一个连通域包含的columns子集定义为一个SuperNode。

SuperNode和Cluster形式上很接近。虽然并不像SuperNode一样显然，但Cluster也是可以由(Stage1/2)选定的columns集合在静态的H上定义的，即在给定columns的前提下cluster结构与pivot选取完全无关。其形式化定义如下：

- 给定columns集合，任意两个columns相邻当且仅当**存在一个同时包含两者的极小线性相关列集**，从而生成一个图$\hat{G}=(\hat{V}, \hat{E})$。每个column是$\hat{E}$中的一个节点。
- $\hat{G}$的连通关系诱导了columns的一个划分。每一个连通域包含的columns子集定义为一个cluster。

columns集合一致的前提下上述cluster定义与AC中的pivot based cluster formation完全一致。证明略。

#### SuperNode与Cluster的关系

基于SuperNode和Cluster的定义，有以下结论：

> **Statement1**: 给定columns，Cluster是对SuperNode的finer partition.
> **Statement2**: 给定candidate columns(假设其构成的搜索空间包含syndrome合法解，后同)，在其对应的candidate SuperNodes中，Stage1/2的动态columns选取规则会绕过row support与初始syndrome不相交的SuperNodes（后称indep SuperNodes）。对于Stage2，先移除indep SuperNodes再进行posterior降序列选取和在pivot过程中维护affected rows以动态判定列是否属于indep SuperNodes逻辑上完全一致。

证明略。从而，columns启发式搜索规则的主要motivation是绕过indep SuperNodes从而降低非必要的cluster数量，降低Stage3的搜索开销。

#### SuperNode与BP动力系统的关系

> **Statement3**: 每个SuperNode对应BP的一个独立震荡模态。

对于高posterior columns诱导的SuperNodes，其两两之间是通过Tanner图中的稳定低LLR节点耦合的，从而相互作用极弱，可以视作低耦合高内聚的独立子动力系统。从而，BP的全局震荡可以被分解为多个独立震荡模态。总震荡周期等于子系统震荡周期的最小公倍数。

> **Statement4**: indep SuperNode对应的震荡模态无法稳定存在。

此类震荡模态等价于在一个syndrome全0的子系统上进行BP。此类BP极大概率会快速收敛到全0（数学上能构造驻点但我未能构造出吸引子，也无法证明吸引子不存在。实践中快速收敛是唯一观测到的情况）。

综上所述，在optimized BP下，high posterior columns几乎不可能包含indep SuperNodes，从而可以绕过Stage1/2的列筛选规则，仅使用posterior top K构造搜索空间。

### 改动

Stage1暂不修改，仍使用原有规则构造syndrome合法的初始解。

Stage2移除“从affected rows动态筛选候选列”的规则，改为排除Stage1 pivoted columns后，直接使用剩余列的BP posterior top K columns构造搜索空间。实现上是在Stage2 kernel内部使用`cub::BlockRadixSort<float, 256, 9, int>`对posterior做降序排序，得到top K后顺序复用原有的register / eliminate / merge逻辑。

该实现的关键点：

- Stage2 kernel launch从`1024` threads改为`256` threads。
- 每个block排序`256 * 9 = 2304`个候选槽；当前72码`n=2232`可一次覆盖。
- 对`n > 2304`的情况，按chunk排序并在shared memory中合并top K，避免只处理前2304列。
- 使用运行时`K`分配dynamic shared memory作为topK scratch，不新增全局buffer。
- 只跳过Stage1已经选择的pivot列；Stage2内部新增的列按topK列表顺序消费，不再动态重排。

### 效果

运行命令同Overview，仅将`--tag`改为`stage2_topk_eager_var4_p002_100000`。该次运行的logical errors为`291 / 100000`，对应重复运行中的中位数结果。

| metric | commit 052fb | Stage2 topK | change |
|---|---:|---:|---:|
| tBP | 4.570 | 4.569 | -0.0% |
| t1 | 47.392 | 50.136 | +5.8% |
| t2 | 550.359 | 445.302 | -19.1% |
| t3 | 84.603 | 86.572 | +2.3% |
| fBP | 17.623% | 17.532% | -0.091 pp |
| fAll | 2.970e-3 | 2.910e-3 | -2.0% |
| logical errors | 297 / 100000 | 291 / 100000 | -6 |
| mean clusters / BP-failed shot | 12.676 | 14.188 | +11.9% |
| core throughput | 7484.21 shots/s | 8664.39 shots/s | +15.8% |
| callback throughput | 6498.49 shots/s | 7392.78 shots/s | +13.8% |

相对baseline，该改动后的总体变化如下：

| metric | baseline | Stage2 topK | change |
|---|---:|---:|---:|
| tBP | 4.759 | 4.569 | -4.0% |
| t1 | 63.610 | 50.136 | -21.2% |
| t2 | 573.443 | 445.302 | -22.3% |
| t3 | 89.162 | 86.572 | -2.9% |
| fBP | 17.467% | 17.532% | +0.065 pp |
| fAll | 3.540e-3 | 2.910e-3 | -17.8% |
| logical errors | 354 / 100000 | 291 / 100000 | -63 |
| mean clusters / BP-failed shot | 17.139 | 14.188 | -17.2% |
| core throughput | 6891.06 shots/s | 8664.39 shots/s | +25.7% |
| callback throughput | 6160.60 shots/s | 7392.78 shots/s | +20.0% |

此处性能提升不太明显。实际上移除affected rows规则后Stage2的可挖掘并行性会有大幅提升，经过合适的kernel设计应当能够进一步提升性能。
