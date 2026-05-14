// ============================================================================
// 实现 BP 消息传递和 AC 三阶段：初始主元、簇扩展、簇逻辑效应分析。
// ============================================================================

#include "ac_decoder.h"
#include <cub/block/block_radix_sort.cuh>
#include <iostream>
#include <cmath>
#include <math_constants.h>

#ifndef BP_POSTERIOR_WINDOW_T
#define BP_POSTERIOR_WINDOW_T 2
#endif

constexpr int STAGE2_TOPK_BLOCK_THREADS = 256;
constexpr int STAGE2_TOPK_ITEMS_PER_THREAD = 9;
constexpr int STAGE2_TOPK_TILE_ITEMS = STAGE2_TOPK_BLOCK_THREADS * STAGE2_TOPK_ITEMS_PER_THREAD;
using Stage2TopKSort = cub::BlockRadixSort<float, STAGE2_TOPK_BLOCK_THREADS, STAGE2_TOPK_ITEMS_PER_THREAD, int>;

SparseMatrix dense_to_sparse(const std::vector<int>& H_dense, int m, int n) {                                   // 把 dense H 转为 BP 消息传递使用的 Tanner 图邻接表。
    SparseMatrix sp;
    sp.row_ptr.assign(m + 1, 0);
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            if (H_dense[i * n + j] == 1) sp.col_idx.push_back(j);
        }
        sp.row_ptr[i + 1] = sp.col_idx.size();                                                                  // 维护当前 BP-AC 阶段的调度或调试信息。
    }
    sp.col_ptr.assign(n + 1, 0);
    std::vector<std::vector<int>> cols(n);
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            if (H_dense[i * n + j] == 1) cols[j].push_back(i);
        }
    }
    for (int j = 0; j < n; j++) {
        for (int row : cols[j]) sp.row_idx.push_back(row);                                                      // 遍历错误列。
        sp.col_ptr[j + 1] = sp.row_idx.size();                                                                  // 维护当前 BP-AC 阶段的调度或调试信息。
    }
    return sp;
}

__device__ __forceinline__ bool better_stage1_candidate(                                                        // Stage1 主元候选比较：优先选择 BP 后验概率更高的列。
    float p_new, int col_new, int row_new,
    float p_old, int col_old, int row_old)
{
    if (!(p_new == p_new)) return false;
    if (!(p_old == p_old)) return true;
    if (col_new < 0 || row_new < 0) return false;
    if (col_old < 0 || row_old < 0) return true;
    return p_new > p_old;
}

__device__ __forceinline__ bool better_stage2_candidate(                                                        // Stage2 扩簇候选比较：选择更可能参与解释 syndrome 的列。
    float p_new, int col_new,
    float p_old, int col_old)
{
    if (!(p_new == p_new)) return false;
    if (!(p_old == p_old)) return true;
    if (col_new < 0) return false;
    if (col_old < 0) return true;
    return p_new > p_old;
}

__device__ __forceinline__ bool better_stage2_candidate_prefer_grow(                                            // Stage2 扩簇候选比较：选择更可能参与解释 syndrome 的列。
    float p_new, int col_new, int is_grow_new,
    float p_old, int col_old, int is_grow_old)
{
    const float eps = 0.0f;                                                                                     // 保存错误先验概率或由其计算出的稳定值。
    if (!(p_new == p_new)) return false;
    if (!(p_old == p_old)) return true;
    if (col_new < 0) return false;
    if (col_old < 0) return true;
    if (p_new > p_old + eps) return true;
    if (fabsf(p_new - p_old) <= eps && is_grow_new && !is_grow_old) return true;
    return false;
}

__device__ __forceinline__ void warp_reduce_max_stage1(float& val, int& r, int& c) {                            // 把多个线程找到的 Stage1 候选归约成全 block 最优主元。
    for (int offset = 16; offset > 0; offset /= 2) {
        float other_val = __shfl_down_sync(0xFFFFFFFF, val, offset);                                            // 读取同一 warp 中另一个线程的候选值用于归约比较。
        int other_r = __shfl_down_sync(0xFFFFFFFF, r, offset);                                                  // 读取同一 warp 中另一个候选的 syndrome 行。
        int other_c = __shfl_down_sync(0xFFFFFFFF, c, offset);                                                  // 读取同一 warp 中另一个候选的错误列。
        if (better_stage1_candidate(other_val, other_c, other_r, val, c, r)) {                                  // Stage1 主元候选比较：优先选择 BP 后验概率更高的列。
            val = other_val;                                                                                    // 归约时采用更优候选的概率值。
            r = other_r;                                                                                        // 归约时同步采用更优候选的 syndrome 行。
            c = other_c;                                                                                        // 归约时同步采用更优候选的错误列。
        }
    }
}

__device__ __forceinline__ void warp_reduce_max_stage2(float& val, int& c) {                                    // 把多个线程找到的 Stage2 候选归约成全 block 最优扩展列。
    for (int offset = 16; offset > 0; offset /= 2) {
        float other_val = __shfl_down_sync(0xFFFFFFFF, val, offset);                                            // 读取同一 warp 中另一个线程的候选值用于归约比较。
        int other_c = __shfl_down_sync(0xFFFFFFFF, c, offset);                                                  // 读取同一 warp 中另一个候选的错误列。
        if (better_stage2_candidate(other_val, other_c, val, c)) {                                              // Stage2 扩簇候选比较：选择更可能参与解释 syndrome 的列。
            val = other_val;                                                                                    // 归约时采用更优候选的概率值。
            c = other_c;                                                                                        // 归约时同步采用更优候选的错误列。
        }
    }
}

__device__ __forceinline__ void atomicMinFloat(float* addr, float value) {
    float old = *addr, assumed;                                                                                 // 读取原子更新前的概率累积值。
    if(old <= value) return;
    do {
        assumed = old;                                                                                          // 保存 CAS 本轮假定的旧值。
        old = __int_as_float(atomicCAS((unsigned int*)addr,                                                     // old 参与当前 BP-AC 阶段的数据整理。
                                       __float_as_int(assumed),
                                       __float_as_int(fminf(value, assumed))));
    } while (assumed != old);                                                                                   // 维护当前 BP-AC 阶段的调度或调试信息。
}

__device__ __forceinline__ float logaddexpf_stable(float a, float b) {
    if (isinf(a) && a < 0.0f) return b;
    if (isinf(b) && b < 0.0f) return a;
    float m = fmaxf(a, b);                                                                                      // 取两个 log 值的较大者，提升 logaddexp 数值稳定性。
    return m + log1pf(expf(fminf(a, b) - m));
}

__device__ __forceinline__ void warp_reduce_max_stage2_prefer_grow(float& val, int& c, int& is_grow) {          // 把多个线程找到的 Stage2 候选归约成全 block 最优扩展列。
    for (int offset = 16; offset > 0; offset /= 2) {
        float other_val = __shfl_down_sync(0xFFFFFFFF, val, offset);                                            // 读取同一 warp 中另一个线程的候选值用于归约比较。
        int other_c = __shfl_down_sync(0xFFFFFFFF, c, offset);                                                  // 读取同一 warp 中另一个候选的错误列。
        int other_is_grow = __shfl_down_sync(0xFFFFFFFF, is_grow, offset);                                      // other_is_grow 对应 syndrome 行索引或行集合。
        if (better_stage2_candidate_prefer_grow(other_val, other_c, other_is_grow, val, c, is_grow)) {          // Stage2 扩簇候选比较：选择更可能参与解释 syndrome 的列。
            val = other_val;                                                                                    // 归约时采用更优候选的概率值。
            c = other_c;                                                                                        // 归约时同步采用更优候选的错误列。
            is_grow = other_is_grow;                                                                            // is_grow 对应 syndrome 行索引或行集合。
        }
    }
}

__device__ __forceinline__ void atomicLogAddExpFloat(float* addr, float value) {
    float old = *addr;                                                                                          // 读取原子更新前的概率累积值。
    while (true) {
        float assumed = old;                                                                                    // 保存 CAS 本轮假定的旧值。
        float updated = logaddexpf_stable(assumed, value);                                                      // 把新的 log 概率稳定累加到原值上。
        old = __int_as_float(atomicCAS((unsigned int*)addr,                                                     // old 参与当前 BP-AC 阶段的数据整理。
                                       __float_as_int(assumed),
                                       __float_as_int(updated)));
        if (__float_as_int(old) == __float_as_int(assumed)) {
            return;
        }
    }
}

__device__ __forceinline__ float phi_func(float x) {                                                            // BP 校验节点更新中的 phi 变换。
    float ax = fmaxf(fabsf(x), 1e-9f);                                                                          // 限制 BP tanh/phi 计算的输入下界，避免除零。
    return -logf(tanhf(ax / 2.0f));
}



__device__ __forceinline__ void bp_init_convergence_state(                                                      // 初始化 BP 收敛标志和实际迭代次数。
    int tid,
    int max_iters,
    int* __restrict__ actual_iters,                                                                             // 记录 BP 实际使用的迭代轮数。
    int* __restrict__ converged,                                                                                // BP 是否已解释 syndrome。
    int* s_converged)                                                                                           // BP 是否已解释 syndrome。
{
    if (tid == 0) {
        *s_converged = 0;                                                                                       // BP 是否已解释 syndrome。
        *actual_iters = max_iters;                                                                              // 记录 BP 实际使用的迭代轮数。
        *converged = 0;                                                                                         // BP 是否已解释 syndrome。
    }
    __syncthreads();
}

__device__ __forceinline__ void bp_initialize_priors_and_var_messages(                                          // 把错误先验概率转换为 LLR，并初始化 variable-to-check 消息。
    int tid,
    const int* __restrict__ col_ptr,
    const float* __restrict__ epsilon,
    float* __restrict__ var_msgs,
    float* __restrict__ prior_llr_arr,
    const int* __restrict__ csc_to_csr,
    int n)
{
    for (int col = tid; col < n; col += blockDim.x) {                                                           // 遍历错误列。
        float eps = fmaxf(1e-10f, fminf(1.0f - 1e-10f, __ldg(&epsilon[col])));                                  // 保存错误先验概率或由其计算出的稳定值。
        float prior_llr = logf((1.0f - eps) / eps);                                                             // prior_llr 表示 BP 概率或 LLR 权重。
        prior_llr_arr[col] = prior_llr;                                                                         // prior_llr_arr 表示 BP 概率或 LLR 权重。
        int col_start = col_ptr[col];                                                                           // col_start 对应错误列索引或列集合。
        int col_end = col_ptr[col + 1];                                                                         // col_end 对应错误列索引或列集合。
        for (int i = col_start; i < col_end; ++i) {                                                             // 遍历错误列。
            var_msgs[csc_to_csr[i]] = prior_llr;                                                                // 维护当前 BP-AC 阶段的调度或调试信息。
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void bp_check_node_update_phi(                                                       // BP 校验节点更新：把 syndrome 约束传给相邻错误列。
    int tid,
    const int* __restrict__ row_ptr,
    const int* __restrict__ sigma,
    float* __restrict__ var_msgs,
    float* __restrict__ check_msgs,
    const int* __restrict__ csr_to_csc,
    int m)
{
    for (int row = tid; row < m; row += blockDim.x) {                                                           // 遍历校验行。
        int row_start = row_ptr[row];                                                                           // row_start 对应 syndrome 行索引或行集合。
        int row_end = row_ptr[row + 1];                                                                         // row_end 对应 syndrome 行索引或行集合。

        float sum_phi = 0.0f;                                                                                   // 初始化校验节点消息更新中的 phi 累加项。
        int sign_prod = sigma[row];                                                                             // 校验节点消息符号从当前 syndrome 位开始累积。

        for (int j = row_start; j < row_end; ++j) {                                                             // 遍历校验行。
            float v = var_msgs[j];                                                                              // 读取一条变量到校验消息参与 BP 更新。
            sign_prod ^= (v < 0);                                                                               // 把相邻变量消息符号并入校验节点符号。
            sum_phi += phi_func(v);                                                                             // BP 校验节点更新中的 phi 变换。
        }

        for (int j = row_start; j < row_end; ++j) {                                                             // 遍历校验行。
            float v = var_msgs[j];                                                                              // 读取一条变量到校验消息参与 BP 更新。
            float msg_phi = fmaxf(sum_phi - phi_func(v), 1e-9f);                                                // BP 校验节点更新中的 phi 变换。
            float mag_out = phi_func(msg_phi);                                                                  // BP 校验节点更新中的 phi 变换。
            int sign_out = sign_prod ^ (v < 0);                                                                 // 计算当前边输出的校验到变量消息符号。
            check_msgs[csr_to_csc[j]] = sign_out ? -mag_out : mag_out;                                          // 维护当前 BP-AC 阶段的调度或调试信息。
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void bp_variable_node_update_and_hard_decision(                                      // BP 变量节点更新：计算后验概率 p 和硬判决。
    int tid,
    const int* __restrict__ col_ptr,
    float* __restrict__ var_msgs,
    float* __restrict__ check_msgs,
    float* __restrict__ prior_llr_arr,
    float* __restrict__ p,
    int* __restrict__ hard_decision,
    const int* __restrict__ csc_to_csr,
    int iter,
    int posterior_window_start,
    int n)
{
    for (int col = tid; col < n; col += blockDim.x) {                                                           // 遍历错误列。
        float prior_llr = prior_llr_arr[col];                                                                   // prior_llr 表示 BP 概率或 LLR 权重。
        int col_start = col_ptr[col];                                                                           // col_start 对应错误列索引或列集合。
        int col_end = col_ptr[col + 1];                                                                         // col_end 对应错误列索引或列集合。
        float sum_msgs = 0.0f;                                                                                  // 保存 BP 消息传递缓冲区指针。
        for (int i = col_start; i < col_end; ++i) {                                                             // 遍历错误列。
            sum_msgs += check_msgs[i];                                                                          // 保存 BP 消息传递缓冲区指针。
        }
        for (int i = col_start; i < col_end; ++i) {                                                             // 遍历错误列。
            var_msgs[csc_to_csr[i]] = prior_llr + sum_msgs - check_msgs[i];                                     // 维护当前 BP-AC 阶段的调度或调试信息。
        }
        float posterior_llr = prior_llr + sum_msgs;                                                             // posterior_llr 表示 BP 概率或 LLR 权重。
        float posterior = 1.0f / (1.0f + expf(posterior_llr));                                                  // 把后验 LLR 转成错误概率，供 AC pivot 排序使用。
        float posterior_clamped = fmaxf(BP_POSTERIOR_CLAMP, fminf(1.0f - BP_POSTERIOR_CLAMP, posterior));       // p 表示 BP 概率或 LLR 权重。
        if (iter <= posterior_window_start) {
            p[col] = posterior_clamped;
        } else {
            p[col] = fmaxf(p[col], posterior_clamped);
        }
        hard_decision[col] = (posterior >= 0.5f) ? 1 : 0;                                                       // 根据后验概率形成 BP 硬判决错误向量。
    }
    __syncthreads();
}

__device__ __forceinline__ void bp_check_syndrome_consistency(                                                  // 检查硬判决是否满足 H e = syndrome。
    int tid,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const int* __restrict__ sigma,
    const int* __restrict__ hard_decision,
    int* s_mismatch,
    int m)
{
    for (int row = tid; row < m; row += blockDim.x) {                                                           // 遍历校验行。
        int computed_syndrome = 0;                                                                              // computed_syndrome 参与当前 BP-AC 阶段的数据整理。
        int row_start = row_ptr[row];                                                                           // row_start 对应 syndrome 行索引或行集合。
        int row_end = row_ptr[row + 1];                                                                         // row_end 对应 syndrome 行索引或行集合。
        for (int i = row_start; i < row_end; ++i) {                                                             // 遍历校验行。
            if (hard_decision[col_idx[i]]) {
                computed_syndrome ^= 1;                                                                         // computed_syndrome 参与当前 BP-AC 阶段的数据整理。
            }
        }
        if (computed_syndrome != sigma[row]) {
            atomicExch(s_mismatch, 1);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void bp_update_convergence_after_syndrome_check(                                     // 若 syndrome 已匹配，记录 BP 收敛。
    int tid,
    int iter,
    int* __restrict__ actual_iters,                                                                             // 记录 BP 实际使用的迭代轮数。
    int* __restrict__ converged,                                                                                // BP 是否已解释 syndrome。
    int* s_mismatch,
    int* s_converged)                                                                                           // BP 是否已解释 syndrome。
{
    if (tid == 0) {
        if (*s_mismatch == 0) {
            *s_converged = 1;                                                                                   // BP 是否已解释 syndrome。
            *actual_iters = iter + 1;                                                                           // 记录 BP 实际使用的迭代轮数。
            *converged = 1;                                                                                     // BP 是否已解释 syndrome。
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void bp_core_sum_product(                                                            // BP 主循环：消息更新、硬判决、syndrome 检查。
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const int* __restrict__ col_ptr,
    const int* __restrict__ sigma,
    const float* __restrict__ epsilon,
    float* __restrict__ var_msgs,
    float* __restrict__ check_msgs,
    float* __restrict__ prior_llr_arr,
    float* __restrict__ p,
    int* __restrict__ hard_decision,
    const int* __restrict__ csc_to_csr,
    const int* __restrict__ csr_to_csc,
    int m,
    int n,
    int max_iters,
    int* __restrict__ actual_iters,                                                                             // 记录 BP 实际使用的迭代轮数。
    int* __restrict__ converged,                                                                                // BP 是否已解释 syndrome。
    int* s_mismatch,
    int* s_converged)                                                                                           // BP 是否已解释 syndrome。
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    int posterior_window_t = BP_POSTERIOR_WINDOW_T > 0 ? BP_POSTERIOR_WINDOW_T : 1;
    int posterior_window_start = max_iters > posterior_window_t ? max_iters - posterior_window_t : 0;

    bp_init_convergence_state(tid, max_iters, actual_iters, converged, s_converged);                            // 初始化 BP 收敛标志和实际迭代次数。
    bp_initialize_priors_and_var_messages(tid, col_ptr, epsilon, var_msgs, prior_llr_arr, csc_to_csr, n);       // 把错误先验概率转换为 LLR，并初始化 variable-to-check 消息。

    for (int iter = 0; iter < max_iters; ++iter) {                                                              // 遍历校验行。
        if (tid == 0) {
            *s_mismatch = 0;                                                                                    // 维护当前 BP-AC 阶段的调度或调试信息。
        }
        __syncthreads();

        bp_check_node_update_phi(tid, row_ptr, sigma, var_msgs, check_msgs, csr_to_csc, m);                     // BP 校验节点更新：把 syndrome 约束传给相邻错误列。
        bp_variable_node_update_and_hard_decision(tid, col_ptr, var_msgs, check_msgs, prior_llr_arr, p, hard_decision, csc_to_csr, iter, posterior_window_start, n);  // BP 变量节点更新：计算后验概率 p 和硬判决。
        bp_check_syndrome_consistency(tid, row_ptr, col_idx, sigma, hard_decision, s_mismatch, m);              // 检查硬判决是否满足 H e = syndrome。
        bp_update_convergence_after_syndrome_check(tid, iter, actual_iters, converged, s_mismatch, s_converged);  // 若 syndrome 已匹配，记录 BP 收敛。

        if (*s_converged) {                                                                                     // BP 是否已解释 syndrome。
            break;
        }
    }
}

__global__ void bp_megakernel_fused(
    const int* __restrict__ d_row_ptr, const int* __restrict__ d_col_idx,
    const int* __restrict__ d_col_ptr, const int* __restrict__ d_row_idx,
    const int* __restrict__ d_sigma, const float* __restrict__ d_epsilon,
    float* __restrict__ d_var_msgs, float* __restrict__ d_check_msgs,
    float* __restrict__ d_prior_llr, float* __restrict__ d_p,
    int* __restrict__ d_hard_decision, const int* __restrict__ d_csc_to_csr,
    const int* __restrict__ d_csr_to_csc,
    int m, int n, int max_iters, int* __restrict__ d_actual_iters, int* __restrict__ d_converged)               // 记录 BP 实际使用的迭代轮数。
{
    (void)d_row_idx;
    __shared__ int s_mismatch;
    __shared__ int s_converged;                                                                                 // BP 是否已解释 syndrome。

    bp_core_sum_product(                                                                                        // BP 主循环：消息更新、硬判决、syndrome 检查。
        d_row_ptr,
        d_col_idx,
        d_col_ptr,
        d_sigma,
        d_epsilon,
        d_var_msgs,
        d_check_msgs,
        d_prior_llr,
        d_p,
        d_hard_decision,
        d_csc_to_csr,
        d_csr_to_csc,
        m,
        n,
        max_iters,
        d_actual_iters,                                                                                         // 记录 BP 实际使用的迭代轮数。
        d_converged,                                                                                            // BP 是否已解释 syndrome。
        &s_mismatch,
        &s_converged);                                                                                          // BP 是否已解释 syndrome。
}



__global__ void bp_batch_megakernel_fused(                                                                      // 批量 BP kernel；一个 block 解一个 shot。
    const int* __restrict__ d_row_ptr, const int* __restrict__ d_col_idx,
    const int* __restrict__ d_col_ptr, const int* __restrict__ d_row_idx,
    const int* __restrict__ d_sigma_batch, const float* __restrict__ d_epsilon,
    float* __restrict__ d_var_msgs_batch, float* __restrict__ d_check_msgs_batch,
    float* __restrict__ d_prior_llr_batch, float* __restrict__ d_p_batch,
    int* __restrict__ d_hard_decision_batch, const int* __restrict__ d_csc_to_csr,
    const int* __restrict__ d_csr_to_csc,
    int m, int n, int num_edges, int max_iters,
    int* __restrict__ d_actual_iters_batch, int* __restrict__ d_converged_batch)                                // 记录 BP 实际使用的迭代轮数。
{
    (void)d_row_idx;
    int shot = blockIdx.x;                                                                                      // 当前 block 对应的 syndrome shot 编号。

    const int* sigma = d_sigma_batch + shot * m;                                                                // 定位当前 shot 的 syndrome，AC 消元会持续更新它。
    float* var_msgs = d_var_msgs_batch + shot * num_edges;                                                      // 定位当前 shot 的变量到校验 BP 消息缓冲区。
    float* check_msgs = d_check_msgs_batch + shot * num_edges;                                                  // 定位当前 shot 的校验到变量 BP 消息缓冲区。
    float* prior_llr_arr = d_prior_llr_batch + shot * n;                                                        // 定位当前 shot 的先验 LLR 数组，作为 BP 消息更新起点。
    float* p = d_p_batch + shot * n;                                                                            // 定位当前 shot 的 BP 后验错误概率，AC 选 pivot 时按它排序。
    int* hard_decision = d_hard_decision_batch + shot * n;                                                      // 定位当前 shot 的 BP 硬判决错误向量。
    int* actual_iters = d_actual_iters_batch + shot;                                                            // 记录 BP 实际使用的迭代轮数。
    int* converged = d_converged_batch + shot;                                                                  // BP 是否已解释 syndrome。

    __shared__ int s_mismatch;
    __shared__ int s_converged;                                                                                 // BP 是否已解释 syndrome。

    bp_core_sum_product(                                                                                        // BP 主循环：消息更新、硬判决、syndrome 检查。
        d_row_ptr,
        d_col_idx,
        d_col_ptr,
        sigma,
        d_epsilon,
        var_msgs,
        check_msgs,
        prior_llr_arr,
        p,
        hard_decision,
        d_csc_to_csr,
        d_csr_to_csc,
        m,
        n,
        max_iters,
        actual_iters,                                                                                           // 记录 BP 实际使用的迭代轮数。
        converged,                                                                                              // BP 是否已解释 syndrome。
        &s_mismatch,
        &s_converged);                                                                                          // BP 是否已解释 syndrome。
}

__global__ void project_bp_converged_kernel(                                                                    // BP 收敛 shot 直接用 L 投影成 logical 预测。
    const int* __restrict__ d_hard_decision_batch,
    const int* __restrict__ d_L,
    const int* __restrict__ d_converged_batch,                                                                  // BP 是否已解释 syndrome。
    int* __restrict__ d_predictions_batch,
    int batch_size, int n, int k)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;                                                            // 全局线程编号。
    int total = batch_size * k;                                                                                 // 总任务数：shot 数 × logical 数。
    if (idx >= total) return;                                                                                   // 越界线程直接退出。
    int shot = idx / k;                                                                                         // 当前任务对应的 shot。
    int logical = idx - shot * k;                                                                               // 当前任务对应的 logical 下标。

    int effect = 0;                                                                                             // 当前 logical 的二元翻转值。
    if (d_converged_batch[shot]) {                                                                              // 只处理 BP 收敛的 shot。
        const int* hd = d_hard_decision_batch + shot * n;                                                       // 当前 shot 的 BP 硬判决向量。
        const int* L_row = d_L + logical * n;                                                                   // 当前 logical 在 L 中的一行。
        for (int c = 0; c < n; c++) {                                                                           // 遍历错误列。
            if (L_row[c] && hd[c]) effect ^= 1;                                                                 // 该错误列被 BP 选中且会翻转当前 logical。
        }
    }
    d_predictions_batch[idx] = effect;                                                                          // 写出当前 logical 预测。
}



__global__ void compact_failed_shots_kernel(                                                                    // 筛出 BP 未收敛 shot，形成 AC 输入列表。
    const int* __restrict__ d_converged_batch,                                                                  // BP 是否已解释 syndrome。
    int* __restrict__ d_failed_indices,
    int* __restrict__ d_num_failed,
    int batch_size)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;                                                              // 当前线程检查的 shot 编号。
    if (s >= batch_size) return;                                                                                // 越界保护。
    if (d_converged_batch[s] == 0) {                                                                            // 发现一个 BP 失败 shot。
        int pos = atomicAdd(d_num_failed, 1);                                                                   // 为失败 shot 申请列表位置。
        d_failed_indices[pos] = s;                                                                              // 记录失败 shot 编号。
    }
}

__global__ void init_ac_failed_batch_kernel(                                                                    // 初始化 AC 工作区：复制 H/syndrome，清空 pivot 和 cluster 状态。
    const unsigned int* __restrict__ H_master,
    const int* __restrict__ sigma_batch,
    const int* __restrict__ failed_indices,
    unsigned int* __restrict__ H_work_batch,
    int* __restrict__ sigma_work_batch,
    int* __restrict__ pivot_rows_batch,
    int* __restrict__ pivot_cols_batch,
    int* __restrict__ row_pivot_cols_batch,
    int* __restrict__ affected_rows_batch,
    int* __restrict__ cluster_columns_batch,
    int* __restrict__ cluster_id_batch,
    int* __restrict__ row_cluster_association_batch,
    int* __restrict__ next_cluster_id_batch,
    int* __restrict__ num_pivots_batch,
    unsigned int* __restrict__ pivot_cols_packed_batch,
    unsigned int* __restrict__ cluster_cols_packed_batch,
    int m, int n, int pitch, int failed_offset)
{
    int local = blockIdx.x;                                                                                     // AC 小批次内的失败 shot 编号。
    int failed_pos = failed_offset + local;                                                                     // 失败 shot 列表中的位置。
    int shot_local = failed_indices[failed_pos];                                                                // 失败 shot 在 BP batch 中的原编号。
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。

    unsigned int* H_work = H_work_batch + (size_t)local * m * pitch;                                            // 当前失败 shot 的可修改 H 副本。
    int* sigma_work = sigma_work_batch + (size_t)local * m;                                                     // 当前失败 shot 的可修改 syndrome。
    int* pivot_rows = pivot_rows_batch + (size_t)local * m;                                                     // 定位当前失败 shot 的 pivot 行标记数组。
    int* pivot_cols = pivot_cols_batch + (size_t)local * n;                                                     // 定位当前失败 shot 的 pivot 列标记数组。
    int* row_pivot_cols = row_pivot_cols_batch + (size_t)local * m;                                             // 行到 pivot 列的映射，Stage3 使用。
    int* affected_rows = affected_rows_batch + (size_t)local * m;                                               // 受消元影响的行，Stage2 从这里扩展。
    int* cluster_columns = cluster_columns_batch + (size_t)local * n;                                           // 定位当前失败 shot 的 cluster 错误列集合。
    int* cluster_id = cluster_id_batch + (size_t)local * n;                                                     // 每个错误列所属 cluster。
    int* row_cluster_association = row_cluster_association_batch + (size_t)local * m;                           // 每个校验行所属 cluster。
    unsigned int* pivot_cols_packed = pivot_cols_packed_batch + (size_t)local * pitch;                          // 定位 pivot 列位图，用位扫描快速跳过已选列。
    unsigned int* cluster_cols_packed = cluster_cols_packed_batch + (size_t)local * pitch;                      // 定位 cluster 列位图，用位扫描快速收集候选列。

    for (int idx = tid; idx < m * pitch; idx += blockDim.x) {
        H_work[idx] = H_master[idx];                                                                            // 复制原始 H 到 AC 工作矩阵。
    }
    for (int r = tid; r < m; r += blockDim.x) {                                                                 // 遍历校验行。
        sigma_work[r] = sigma_batch[(size_t)shot_local * m + r];                                                // 复制当前失败 shot 的 syndrome。
        pivot_rows[r] = 0;                                                                                      // 初始化为未覆盖校验行，Stage1 选中后才置位。
        row_pivot_cols[r] = -1;                                                                                 // 该行暂未分配 pivot 列。
        affected_rows[r] = 0;                                                                                   // 清空受影响行标记，本轮消元改变的行会重新置位。
        row_cluster_association[r] = -1;                                                                        // 该行暂不属于任何 cluster。
    }
    for (int c = tid; c < n; c += blockDim.x) {                                                                 // 遍历错误列。
        pivot_cols[c] = 0;                                                                                      // 初始化为未选择错误列，后续 pivot 列会从候选集中排除。
        cluster_columns[c] = 0;                                                                                 // 初始化 cluster 列集合，Stage2 扩展时再加入候选列。
        cluster_id[c] = -1;                                                                                     // 该列暂不属于任何 cluster。
    }
    for (int w = tid; w < pitch; w += blockDim.x) {
        pivot_cols_packed[w] = 0;                                                                               // 清空 pivot 位图，表示当前还没有错误列被选为主元。
        cluster_cols_packed[w] = 0;                                                                             // 清空 cluster 位图，表示当前还没有错误列进入 cluster。
    }
    if (tid == 0) {
        next_cluster_id_batch[local] = 0;                                                                       // 下一个可用 cluster 编号从 0 开始。
        num_pivots_batch[local] = 0;                                                                            // 当前失败 shot 已选 pivot 数清零。
    }
}





__device__ __forceinline__ unsigned int ac_tail_mask_for_word(int word_idx, int n, int pitch) {
    if (word_idx == pitch - 1 && (n % 32) != 0) {
        return (1u << (n % 32)) - 1;
    }
    return 0xFFFFFFFFu;
}

__device__ __forceinline__ void stage1_collect_active_rows(                                                     // Stage1 收集仍为 1 且未被 pivot 覆盖的 syndrome 行。
    const int* sigma, const int* pivot_rows, int m,
    int* s_active_rows, int* s_active_count)
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    if (tid == 0) *s_active_count = 0;                                                                          // 清空本轮仍未解释的活跃 syndrome 行计数。
    __syncthreads();

    for (int r = tid; r < m; r += blockDim.x) {                                                                 // 遍历校验行。
        if (sigma[r] == 1 && pivot_rows[r] == 0) {
            int idx = atomicAdd(s_active_count, 1);                                                             // 为一个活跃 syndrome 行申请候选池位置。
            if (idx < AC_MAX_STAGE_ROWS) s_active_rows[idx] = r;                                                // 把仍为 1 且未被 pivot 覆盖的 syndrome 行加入候选池。
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void stage1_choose_best_pivot(                                                       // Stage1 在活跃行邻接的非 pivot 列中选最高后验概率列。
    const unsigned int* H, const unsigned int* pivot_cols_packed, const float* p,
    const int* s_active_rows, int s_active_count,
    int n, int pitch,
    float* warp_best_prob, int* warp_best_r, int* warp_best_c)
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    int warp_id = tid / 32;                                                                                     // 当前线程所在 warp，用来合并局部 pivot 候选。
    int lane_id = tid % 32;                                                                                     // warp 内编号，用来做候选归约。

    float best_prob = -1.0f;                                                                                    // 当前线程扫描到的最佳 BP 后验概率初值。
    int best_r = -1;                                                                                            // 当前线程找到的最佳候选 syndrome 行初值。
    int best_c = -1;                                                                                            // 当前线程找到的最佳候选错误列初值。

    for (int w = tid; w < pitch; w += blockDim.x) {
        unsigned int valid_mask = (~pivot_cols_packed[w]) & ac_tail_mask_for_word(w, n, pitch);                 // 当前 32 列中仍未成为 pivot 且没有越过 n 的候选列位图。
        if (valid_mask != 0) {
            int count = (s_active_count < AC_MAX_STAGE_ROWS) ? s_active_count : AC_MAX_STAGE_ROWS;              // 限制本轮参与选列的活跃行数量，避免超过共享缓冲区。
            for (int i = 0; i < count; i++) {
                int r = s_active_rows[i];                                                                       // 取出一个活跃 syndrome 行，沿它的邻接列寻找 pivot。
                unsigned int bits = H[r * pitch + w] & valid_mask;                                              // 当前活跃行在这一组 32 列中的候选错误列集合。
                while (bits != 0) {
                    int bit = __ffs(bits) - 1;                                                                  // 取出候选位图中的一个错误列位置。
                    int c = w * 32 + bit;                                                                       // 把位图位置换算成 H 矩阵中的错误列编号。
                    float prob_val = __ldg(&p[c]);                                                              // 读取该错误列的 BP 后验概率，作为 pivot 选择权重。
                    if (better_stage1_candidate(prob_val, c, r, best_prob, best_c, best_r)) {                   // Stage1 主元候选比较：优先选择 BP 后验概率更高的列。
                        best_prob = prob_val;                                                                   // 更新当前线程看到的最高后验概率。
                        best_r = r;                                                                             // 同步记录最高概率候选所在的 syndrome 行。
                        best_c = c;                                                                             // 同步记录最高概率候选错误列。
                    }
                    bits &= ~(1u << bit);
                }
            }
        }
    }

    warp_reduce_max_stage1(best_prob, best_r, best_c);                                                          // 把多个线程找到的 Stage1 候选归约成全 block 最优主元。
    if (lane_id == 0) {
        warp_best_prob[warp_id] = best_prob;                                                                    // 保存该 warp 找到的最高后验概率候选。
        warp_best_r[warp_id] = best_r;                                                                          // 保存该 warp 内最优 pivot 所在 syndrome 行。
        warp_best_c[warp_id] = best_c;                                                                          // 保存该 warp 内最优 pivot 错误列。
    }
    __syncthreads();

    if (warp_id == 0) {
        best_prob = (lane_id < (blockDim.x / 32)) ? warp_best_prob[lane_id] : -1.0f;                            // 从各 warp 候选中读取概率，准备最终归约。
        best_r = (lane_id < (blockDim.x / 32)) ? warp_best_r[lane_id] : -1;                                     // 保存该 warp 内最优 pivot 所在 syndrome 行。
        best_c = (lane_id < (blockDim.x / 32)) ? warp_best_c[lane_id] : -1;                                     // 保存该 warp 内最优 pivot 错误列。
        warp_reduce_max_stage1(best_prob, best_r, best_c);                                                      // 把多个线程找到的 Stage1 候选归约成全 block 最优主元。
        if (lane_id == 0) {
            warp_best_prob[0] = best_prob;                                                                      // 保存全 block 最终选出的最高后验概率候选。
            warp_best_r[0] = best_r;                                                                            // 保存该 warp 内最优 pivot 所在 syndrome 行。
            warp_best_c[0] = best_c;                                                                            // 保存该 warp 内最优 pivot 错误列。
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void stage1_collect_update_rows(                                                     // Stage1 找出含 pivot 列的其他行，准备 GF(2) 消元。
    const unsigned int* H, int m, int pitch,
    int global_best_r, int global_best_c,
    int* s_update_list, int* s_update_count)
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    if (tid == 0) *s_update_count = 0;                                                                          // 清空本轮需要被 pivot 行消去的行列表。
    __syncthreads();

    int word_idx = global_best_c >> 5;                                                                          // 定位全局最佳 pivot 列所在的压缩 H word。
    unsigned int bit_mask = 1u << (global_best_c & 31);                                                         // 生成全局最佳 pivot 列在压缩位图中的掩码。
    for (int r = tid; r < m; r += blockDim.x) {                                                                 // 遍历校验行。
        if (r != global_best_r && (H[r * pitch + word_idx] & bit_mask)) {
            int idx = atomicAdd(s_update_count, 1);                                                             // 为一个需要消元的校验行申请更新列表位置。
            if (idx < AC_MAX_STAGE_ROWS) s_update_list[idx] = r;                                                // 记录一个含 pivot 列的校验行，稍后用 pivot 行消去它。
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void stage1_register_new_cluster(                                                    // Stage1 把 pivot 行和 pivot 列登记成一个初始 cluster。
    int global_best_r, int global_best_c,
    int* pivot_rows, int* pivot_cols, int* row_pivot_cols, int* affected_rows,
    int* cluster_columns, int* cluster_id, int* row_cluster_association, int* next_cluster_id,
    unsigned int* pivot_cols_packed, int* pivot_count)
{
    if (threadIdx.x == 0) {
        int word_idx = global_best_c >> 5;                                                                      // 定位全局最佳 pivot 列所在的压缩 H word。
        unsigned int bit_mask = 1u << (global_best_c & 31);                                                     // 生成全局最佳 pivot 列在压缩位图中的掩码。
        pivot_rows[global_best_r] = 1;                                                                          // 把最佳候选所在 syndrome 行标记为已被 pivot 解释。

        row_pivot_cols[global_best_r] = global_best_c;                                                          // 记录该 syndrome 行对应的 pivot 列，Stage3 回代用它恢复修正。
        affected_rows[global_best_r] = 1;                                                                       // 标记本轮被消元改变的校验行，Stage2 会从这些行继续扩展。
        int cid = atomicAdd(next_cluster_id, 1);                                                                // 为新形成的初始 cluster 分配编号。
        row_cluster_association[global_best_r] = cid;                                                           // 记录校验行所属 cluster，供收集局部子矩阵时使用。
        pivot_cols[global_best_c] = 1;                                                                          // pivot 列选择全局最佳列，后续选列和 cluster 扩展都会跳过它。
        cluster_columns[global_best_c] = 1;                                                                     // 把该错误列加入当前 cluster 的候选修正集合。
        cluster_id[global_best_c] = cid;                                                                        // 记录错误列所属 cluster，避免后续重复吸收。
        (*pivot_count)++;
        atomicOr(&pivot_cols_packed[word_idx], bit_mask);
    }
    __syncthreads();
}

__device__ __forceinline__ void stage1_apply_pivot_elimination(                                                 // Stage1 用 pivot 行消去其他行中的 pivot 列，并更新 syndrome。
    unsigned int* H, int* sigma, int* affected_rows,
    int global_best_r, const int* s_update_list, int s_update_count,
    int pitch)
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    int count = (s_update_count < AC_MAX_STAGE_ROWS) ? s_update_count : AC_MAX_STAGE_ROWS;                      // 限制本轮消元行数，超出共享缓冲区的部分不在当前 kernel 内处理。
    for (int w = tid; w < pitch; w += blockDim.x) {
        unsigned int pivot_val = H[global_best_r * pitch + w];                                                  // 读取 pivot 行当前 word 的位图，用来异或消元目标行。
        for (int i = 0; i < count; i++) {
            H[s_update_list[i] * pitch + w] ^= pivot_val;                                                       // 用 pivot 行位图消去目标行中的 pivot 列。
        }
    }
    for (int i = tid; i < count; i += blockDim.x) {
        int r = s_update_list[i];                                                                               // 取出一个需要同步更新 syndrome 的校验行。
        sigma[r] ^= sigma[global_best_r];                                                                       // pivot 行参与消元时，同步异或目标行的 syndrome 值。
        affected_rows[r] = 1;                                                                                   // 标记本轮被消元改变的校验行，Stage2 会从这些行继续扩展。
    }
    __syncthreads();
}

__device__ __forceinline__ void stage1_core_packed(                                                             // AC Stage1 主过程：找到解释非零 syndrome 的初始解。
    unsigned int* H, int* sigma, int* pivot_rows, int* pivot_cols, int* row_pivot_cols, int* affected_rows,
    int* cluster_columns, int* cluster_id, int* row_cluster_association, int* next_cluster_id,
    unsigned int* pivot_cols_packed, const float* p, int m, int n, int pitch, int* d_num_pivots)
{
    __shared__ int pivot_count;
    __shared__ int s_active_rows[AC_MAX_STAGE_ROWS];
    __shared__ int s_active_count;
    __shared__ int s_update_list[AC_MAX_STAGE_ROWS];
    __shared__ int s_update_count;
    __shared__ float warp_best_prob[32];
    __shared__ int warp_best_r[32];
    __shared__ int warp_best_c[32];

    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    if (tid == 0) pivot_count = 0;                                                                              // Stage1 开始前清空本 shot 已选 pivot 计数。
    __syncthreads();

    for (int iter = 0; iter < m; iter++) {                                                                      // 遍历校验行。
        stage1_collect_active_rows(sigma, pivot_rows, m, s_active_rows, &s_active_count);                       // Stage1 收集仍为 1 且未被 pivot 覆盖的 syndrome 行。
        stage1_choose_best_pivot(H, pivot_cols_packed, p, s_active_rows, s_active_count,                        // Stage1 在活跃行邻接的非 pivot 列中选最高后验概率列。
                                 n, pitch, warp_best_prob, warp_best_r, warp_best_c);

        int global_best_r = warp_best_r[0];                                                                     // 保存全局最佳 pivot 所在的 syndrome 行。
        int global_best_c = warp_best_c[0];                                                                     // 保存全局最佳 pivot 错误列。
        if (global_best_r == -1) break;                                                                         // 保存全局最佳 pivot 所在的 syndrome 行。

        stage1_collect_update_rows(H, m, pitch, global_best_r, global_best_c,                                   // Stage1 找出含 pivot 列的其他行，准备 GF(2) 消元。
                                   s_update_list, &s_update_count);
        stage1_register_new_cluster(global_best_r, global_best_c,                                               // Stage1 把 pivot 行和 pivot 列登记成一个初始 cluster。
                                    pivot_rows, pivot_cols, row_pivot_cols, affected_rows,
                                    cluster_columns, cluster_id, row_cluster_association, next_cluster_id,
                                    pivot_cols_packed, &pivot_count);
        stage1_apply_pivot_elimination(H, sigma, affected_rows,                                                 // Stage1 用 pivot 行消去其他行中的 pivot 列，并更新 syndrome。
                                       global_best_r, s_update_list, s_update_count, pitch);
    }

    if (tid == 0) *d_num_pivots = pivot_count;                                                                  // 累计当前失败 shot 已经选出的 pivot 数量。
}

__global__ void stage1_megakernel_packed(
    unsigned int* H, int* sigma, int* pivot_rows, int* pivot_cols, int* row_pivot_cols, int* affected_rows,
    int* cluster_columns, int* cluster_id, int* row_cluster_association, int* next_cluster_id,
    unsigned int* pivot_cols_packed, const float* p, int m, int n, int pitch, int* d_num_pivots)
{
    stage1_core_packed(                                                                                         // AC Stage1 主过程：找到解释非零 syndrome 的初始解。
        H, sigma, pivot_rows, pivot_cols, row_pivot_cols, affected_rows,
        cluster_columns, cluster_id, row_cluster_association, next_cluster_id,
        pivot_cols_packed, p, m, n, pitch, d_num_pivots);
}


__global__ void stage1_batch_megakernel_packed(
    unsigned int* H_batch, int* sigma_batch, int* pivot_rows_batch, int* pivot_cols_batch, int* row_pivot_cols_batch, int* affected_rows_batch,
    int* cluster_columns_batch, int* cluster_id_batch, int* row_cluster_association_batch, int* next_cluster_id_batch,
    unsigned int* pivot_cols_packed_batch, const float* p_all_shots, const int* failed_indices,
    int m, int n, int pitch, int failed_offset, int* num_pivots_batch)
{
    int local = blockIdx.x;                                                                                     // AC 小批次内的失败 shot 编号。
    int failed_pos = failed_offset + local;                                                                     // 失败 shot 列表中的位置。
    int shot_local = failed_indices[failed_pos];                                                                // 失败 shot 在 BP batch 中的原编号。

    unsigned int* H = H_batch + (size_t)local * m * pitch;                                                      // 维护当前 BP-AC 阶段的调度或调试信息。
    int* sigma = sigma_batch + (size_t)local * m;                                                               // sigma 参与当前 BP-AC 阶段的数据整理。
    int* pivot_rows = pivot_rows_batch + (size_t)local * m;                                                     // 定位当前失败 shot 的 pivot 行标记数组。
    int* pivot_cols = pivot_cols_batch + (size_t)local * n;                                                     // 定位当前失败 shot 的 pivot 列标记数组。
    int* row_pivot_cols = row_pivot_cols_batch + (size_t)local * m;                                             // 行到 pivot 列的映射，Stage3 使用。
    int* affected_rows = affected_rows_batch + (size_t)local * m;                                               // 受消元影响的行，Stage2 从这里扩展。
    int* cluster_columns = cluster_columns_batch + (size_t)local * n;                                           // 定位当前失败 shot 的 cluster 错误列集合。
    int* cluster_id = cluster_id_batch + (size_t)local * n;                                                     // 每个错误列所属 cluster。
    int* row_cluster_association = row_cluster_association_batch + (size_t)local * m;                           // 每个校验行所属 cluster。
    int* next_cluster_id = next_cluster_id_batch + local;                                                       // 定位错误列到 cluster 编号的归属表。
    unsigned int* pivot_cols_packed = pivot_cols_packed_batch + (size_t)local * pitch;                          // 定位 pivot 列位图，用位扫描快速跳过已选列。
    const float* p = p_all_shots + (size_t)shot_local * n;                                                      // p 表示 BP 概率或 LLR 权重。
    int* num_pivots = num_pivots_batch + local;                                                                 // 累计当前失败 shot 已经选出的 pivot 数量。

    stage1_core_packed(                                                                                         // AC Stage1 主过程：找到解释非零 syndrome 的初始解。
        H, sigma, pivot_rows, pivot_cols, row_pivot_cols, affected_rows,
        cluster_columns, cluster_id, row_cluster_association, next_cluster_id,
        pivot_cols_packed, p, m, n, pitch, num_pivots);
}





__device__ __forceinline__ void stage2_collect_affected_rows(                                                   // Stage2 收集受消元影响的行，作为向外扩展的边界。
    const int* affected_rows, int m, int* s_affected_list, int* s_affected_count)
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    if (tid == 0) *s_affected_count = 0;                                                                        // 统计 Stage2 中受上一轮消元影响的校验行数量。
    __syncthreads();

    for (int r = tid; r < m; r += blockDim.x) {                                                                 // 遍历校验行。
        if (affected_rows[r]) {
            int idx = atomicAdd(s_affected_count, 1);                                                           // 统计 Stage2 中受上一轮消元影响的校验行数量。
            if (idx < AC_MAX_STAGE_ROWS) s_affected_list[idx] = r;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void stage2_choose_best_relevant_column(                                             // Stage2 选择边界相邻且后验概率最高的非 cluster 列。
    const unsigned int* H, const unsigned int* pivot_cols_packed, const unsigned int* cluster_cols_packed,
    const float* p, const int* row_cluster_association,
    const int* s_affected_list, int s_affected_count,
    int m, int n, int pitch, float* warp_best_prob, int* warp_best_c, int* warp_best_is_grow)
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    int warp_id = tid / 32;                                                                                     // 当前线程所在 warp，用来合并局部 pivot 候选。
    int lane_id = tid % 32;                                                                                     // warp 内编号，用来做候选归约。

    float best_prob = -1.0f;                                                                                    // 当前线程扫描到的最佳 BP 后验概率初值。
    int best_c = -1;                                                                                            // 当前线程找到的最佳候选错误列初值。
    int best_is_grow = 0;                                                                                       // best_is_grow 对应 syndrome 行索引或行集合。

    for (int w = tid; w < pitch; w += blockDim.x) {
        unsigned int valid_mask = (~(pivot_cols_packed[w] | cluster_cols_packed[w])) & ac_tail_mask_for_word(w, n, pitch); // 当前 32 列中仍未成为 pivot 且没有越过 n 的候选列位图。
        if (valid_mask != 0) {
            unsigned int affected_bits = 0;                                                                     // 初始化一列错误对应的 logical 翻转位集合。
            int count = (s_affected_count < AC_MAX_STAGE_ROWS) ? s_affected_count : AC_MAX_STAGE_ROWS;          // 统计 Stage2 中受上一轮消元影响的校验行数量。
            for (int i = 0; i < count; i++) {
                affected_bits |= H[s_affected_list[i] * pitch + w];                                             // 合并受影响行邻接的错误列位图。
            }
            affected_bits &= valid_mask;

            unsigned int outside_bits = 0;                                                                      // 初始化一列错误对应的 logical 翻转位集合。
            for (int r = 0; r < m; r++) {                                                                       // 遍历校验行。
                if (row_cluster_association[r] == -1) {
                    outside_bits |= H[r * pitch + w];                                                           // 合并 cluster 外部行邻接的错误列位图。
                }
            }

            while (affected_bits != 0) {
                int bit = __ffs(affected_bits) - 1;                                                             // 取出候选位图中的一个错误列位置。
                int c = w * 32 + bit;                                                                           // 把位图位置换算成 H 矩阵中的错误列编号。
                unsigned int bit_mask = 1u << bit;                                                              // 生成全局最佳 pivot 列在压缩位图中的掩码。
                int is_grow = ((outside_bits & bit_mask) == 0);                                                 // is_grow 对应 syndrome 行索引或行集合。
                float prob_val = __ldg(&p[c]);                                                                  // 读取该错误列的 BP 后验概率，作为 pivot 选择权重。
                if (better_stage2_candidate_prefer_grow(prob_val, c, is_grow, best_prob, best_c, best_is_grow)) {  // Stage2 扩簇候选比较：选择更可能参与解释 syndrome 的列。
                    best_prob = prob_val;                                                                       // 更新当前线程看到的最高后验概率。
                    best_c = c;                                                                                 // 同步记录最高概率候选错误列。
                    best_is_grow = is_grow;                                                                     // best_is_grow 对应 syndrome 行索引或行集合。
                }
                affected_bits &= ~bit_mask;
            }
        }
    }

    warp_reduce_max_stage2_prefer_grow(best_prob, best_c, best_is_grow);                                        // 把多个线程找到的 Stage2 候选归约成全 block 最优扩展列。
    if (lane_id == 0) {
        warp_best_prob[warp_id] = best_prob;                                                                    // 保存该 warp 找到的最高后验概率候选。
        warp_best_c[warp_id] = best_c;                                                                          // 保存该 warp 内最优 pivot 错误列。
        warp_best_is_grow[warp_id] = best_is_grow;                                                              // warp_best_is_grow 对应 syndrome 行索引或行集合。
    }
    __syncthreads();

    if (warp_id == 0) {
        best_prob = (lane_id < (blockDim.x / 32)) ? warp_best_prob[lane_id] : -1.0f;                            // 从各 warp 候选中读取概率，准备最终归约。
        best_c = (lane_id < (blockDim.x / 32)) ? warp_best_c[lane_id] : -1;                                     // 保存该 warp 内最优 pivot 错误列。
        best_is_grow = (lane_id < (blockDim.x / 32)) ? warp_best_is_grow[lane_id] : 0;                          // best_is_grow 对应 syndrome 行索引或行集合。
        warp_reduce_max_stage2_prefer_grow(best_prob, best_c, best_is_grow);                                    // 把多个线程找到的 Stage2 候选归约成全 block 最优扩展列。
        if (lane_id == 0) warp_best_c[0] = best_c;                                                              // warp 内编号，用来做候选归约。
    }
    __syncthreads();
}

__device__ __forceinline__ void stage2_reset_column_analysis(int* s_outside_r, int* s_update_count, int* s_cluster_present)
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    if (tid == 0) {
        *s_outside_r = 999999;                                                                                  // 维护当前 BP-AC 阶段的调度或调试信息。
        *s_update_count = 0;                                                                                    // 限制本轮实际处理的行列数量，避免超过固定缓冲区容量。
    }
    for (int i = tid; i < AC_MAX_STAGE_ROWS; i += blockDim.x) {
        s_cluster_present[i] = 0;                                                                               // 维护 AC cluster 的编号、规模或归属关系。
    }
    __syncthreads();
}

__device__ __forceinline__ void stage2_mark_column_connectivity(                                                // 分析新列连接到外部行、已有 cluster 或多个 cluster。
    const unsigned int* H, const int* row_cluster_association,
    int global_best_c, int m, int pitch,
    int* s_outside_r, int* s_cluster_present)
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    int word_idx = global_best_c >> 5;                                                                          // 定位全局最佳 pivot 列所在的压缩 H word。
    unsigned int bit_mask = 1u << (global_best_c & 31);                                                         // 生成全局最佳 pivot 列在压缩位图中的掩码。
    for (int r = tid; r < m; r += blockDim.x) {                                                                 // 遍历校验行。
        if (H[r * pitch + word_idx] & bit_mask) {
            int cid = row_cluster_association[r];                                                               // 读取校验行当前关联的 cluster 编号。
            if (cid == -1) atomicMin(s_outside_r, r);
            else s_cluster_present[cid] = 1;                                                                    // 维护 AC cluster 的编号、规模或归属关系。
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void stage2_register_selected_column(                                                // 把 Stage2 选中列加入 C，可能新建 block 或合并 cluster。
    int global_best_c, int s_outside_r,
    int* pivot_rows, int* pivot_cols, int* row_pivot_cols, int* affected_rows,
    int* cluster_columns, int* cluster_id, int* row_cluster_association, int* next_cluster_id,
    unsigned int* pivot_cols_packed, unsigned int* cluster_cols_packed,
    const int* s_cluster_present, int* connected_clusters, int* num_clusters)
{
    if (threadIdx.x == 0) {
        int word_idx = global_best_c >> 5;                                                                      // 定位全局最佳 pivot 列所在的压缩 H word。
        unsigned int bit_mask = 1u << (global_best_c & 31);                                                     // 生成全局最佳 pivot 列在压缩位图中的掩码。
        int out_r = (s_outside_r == 999999) ? -1 : s_outside_r;                                                 // 确定扩展时找到的外部校验行；没有则记为 -1。
        if (out_r != -1) {
            pivot_rows[out_r] = 1;                                                                              // 维护 AC 消元中的 pivot 行状态，表示哪些 syndrome 行已被解释。
            row_pivot_cols[out_r] = global_best_c;                                                              // 维护 AC 消元中的 pivot 列状态，决定哪些错误列已被选作主元。
            pivot_cols[global_best_c] = 1;                                                                      // pivot 列选择全局最佳列，后续选列和 cluster 扩展都会跳过它。
            cluster_columns[global_best_c] = 1;                                                                 // 把该错误列加入当前 cluster 的候选修正集合。
            affected_rows[out_r] = 1;                                                                           // 标记本轮被消元改变的校验行，Stage2 会从这些行继续扩展。
            int new_id = atomicAdd(next_cluster_id, 1);                                                         // 为 Stage2 新产生的 cluster 分配编号。
            cluster_id[global_best_c] = new_id;                                                                 // 记录错误列所属 cluster，避免后续重复吸收。
            row_cluster_association[out_r] = new_id;                                                            // 记录校验行所属 cluster，供收集局部子矩阵时使用。
            *num_clusters = -1;                                                                                 // 维护当前 BP-AC 阶段的调度或调试信息。
            connected_clusters[0] = out_r;                                                                      // 维护 AC cluster 的编号、规模或归属关系。
            atomicOr(&pivot_cols_packed[word_idx], bit_mask);
            atomicOr(&cluster_cols_packed[word_idx], bit_mask);
        } else {
            int count = 0;                                                                                      // count 表示当前阶段实际参与处理的数量。
            for (int i = 0; i < AC_MAX_STAGE_ROWS; i++) {
                if (s_cluster_present[i] && count < 256) connected_clusters[count++] = i;
            }
            *num_clusters = count;                                                                              // 维护当前 BP-AC 阶段的调度或调试信息。


            pivot_cols[global_best_c] = 1;                                                                      // pivot 列选择全局最佳列，后续选列和 cluster 扩展都会跳过它。
            cluster_columns[global_best_c] = 1;                                                                 // 把该错误列加入当前 cluster 的候选修正集合。
            cluster_id[global_best_c] = (count == 0) ? atomicAdd(next_cluster_id, 1) : connected_clusters[0];   // 记录错误列所属 cluster，避免后续重复吸收。
            atomicOr(&pivot_cols_packed[word_idx], bit_mask);
            atomicOr(&cluster_cols_packed[word_idx], bit_mask);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void stage2_collect_update_rows_for_new_pivot(
    const unsigned int* H, int global_best_c, int out_r, int m, int pitch,
    int* s_update_list, int* s_update_count)
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    int word_idx = global_best_c >> 5;                                                                          // 定位全局最佳 pivot 列所在的压缩 H word。
    unsigned int bit_mask = 1u << (global_best_c & 31);                                                         // 生成全局最佳 pivot 列在压缩位图中的掩码。
    for (int r = tid; r < m; r += blockDim.x) {                                                                 // 遍历校验行。
        if (r != out_r && (H[r * pitch + word_idx] & bit_mask)) {
            int idx = atomicAdd(s_update_count, 1);                                                             // 为一个需要消元的校验行申请更新列表位置。
            if (idx < AC_MAX_STAGE_ROWS) s_update_list[idx] = r;                                                // 记录一个含 pivot 列的校验行，稍后用 pivot 行消去它。
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void stage2_apply_new_pivot_elimination(                                             // 新列引入外部行时，将该列作为新 pivot 继续消元。
    unsigned int* H, int* sigma, int* affected_rows,
    int out_r, const int* s_update_list, int s_update_count, int pitch)
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    int count = (s_update_count < AC_MAX_STAGE_ROWS) ? s_update_count : AC_MAX_STAGE_ROWS;                      // 限制本轮消元行数，超出共享缓冲区的部分不在当前 kernel 内处理。
    for (int w = tid; w < pitch; w += blockDim.x) {
        unsigned int out_val = H[out_r * pitch + w];                                                            // 读取外部行位图，用来把 cluster 向外扩展。
        for (int i = 0; i < count; i++) {
            H[s_update_list[i] * pitch + w] ^= out_val;                                                         // 用 pivot 行位图消去目标行中的 pivot 列。
        }
    }
    for (int i = tid; i < count; i += blockDim.x) {
        int r = s_update_list[i];                                                                               // 取出一个需要同步更新 syndrome 的校验行。
        sigma[r] ^= sigma[out_r];                                                                               // sigma 参与当前 BP-AC 阶段的数据整理。
        affected_rows[r] = 1;                                                                                   // 标记本轮被消元改变的校验行，Stage2 会从这些行继续扩展。
    }
    __syncthreads();
}

__device__ __forceinline__ void stage2_merge_connected_clusters(                                                // 新列连通多个 cluster 时，将它们合并。
    int num_clusters, const int* connected_clusters, const int* s_cluster_present,
    int* cluster_id, int* row_cluster_association, int m, int n)
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    if (num_clusters > 1) {
        int main_cluster = connected_clusters[0];                                                               // 维护 AC cluster 的编号、规模或归属关系。
        for (int c = tid; c < n; c += blockDim.x) {                                                             // 遍历错误列。
            if (cluster_id[c] != -1 && s_cluster_present[cluster_id[c]]) {
                cluster_id[c] = main_cluster;                                                                   // 记录错误列所属 cluster，避免后续重复吸收。
            }
        }
        for (int r = tid; r < m; r += blockDim.x) {                                                             // 遍历校验行。
            if (row_cluster_association[r] != -1 && s_cluster_present[row_cluster_association[r]]) {
                row_cluster_association[r] = main_cluster;                                                      // 记录校验行所属 cluster，供收集局部子矩阵时使用。
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void stage2_insert_topk_candidate(
    int col, float prob, int K, int* s_top_cols, float* s_top_probs)
{
    if (col < 0 || !(prob == prob)) return;
    if (K <= 0 || prob <= s_top_probs[K - 1]) return;

    int pos = K - 1;
    while (pos > 0 && prob > s_top_probs[pos - 1]) {
        s_top_probs[pos] = s_top_probs[pos - 1];
        s_top_cols[pos] = s_top_cols[pos - 1];
        pos--;
    }
    s_top_probs[pos] = prob;
    s_top_cols[pos] = col;
}

__device__ __forceinline__ void stage2_collect_topk_columns(
    const unsigned int* pivot_cols_packed, const float* p,
    int n, int pitch, int K,
    int* s_top_cols, float* s_top_probs,
    int* s_chunk_cols, float* s_chunk_probs,
    Stage2TopKSort::TempStorage& sort_storage)
{
    int tid = threadIdx.x;
    for (int i = tid; i < K; i += blockDim.x) {
        s_top_cols[i] = -1;
        s_top_probs[i] = -CUDART_INF_F;
    }
    __syncthreads();
    if (K <= 0) return;
    int chunk_keep = (K < STAGE2_TOPK_TILE_ITEMS) ? K : STAGE2_TOPK_TILE_ITEMS;

    for (int chunk_start = 0; chunk_start < n; chunk_start += STAGE2_TOPK_TILE_ITEMS) {
        float keys[STAGE2_TOPK_ITEMS_PER_THREAD];
        int cols[STAGE2_TOPK_ITEMS_PER_THREAD];

        #pragma unroll
        for (int item = 0; item < STAGE2_TOPK_ITEMS_PER_THREAD; item++) {
            int c = chunk_start + tid * STAGE2_TOPK_ITEMS_PER_THREAD + item;
            if (c < n) {
                int word_idx = c >> 5;
                unsigned int bit_mask = 1u << (c & 31);
                float prob = __ldg(&p[c]);
                if ((pivot_cols_packed[word_idx] & bit_mask) == 0 && prob == prob) {
                    keys[item] = prob;
                    cols[item] = c;
                } else {
                    keys[item] = -CUDART_INF_F;
                    cols[item] = -1;
                }
            } else {
                keys[item] = -CUDART_INF_F;
                cols[item] = -1;
            }
        }

        Stage2TopKSort(sort_storage).SortDescending(keys, cols);
        __syncthreads();

        #pragma unroll
        for (int item = 0; item < STAGE2_TOPK_ITEMS_PER_THREAD; item++) {
            int rank = tid * STAGE2_TOPK_ITEMS_PER_THREAD + item;
            if (rank < chunk_keep) {
                s_chunk_probs[rank] = keys[item];
                s_chunk_cols[rank] = cols[item];
            }
        }
        __syncthreads();

        if (tid == 0) {
            for (int rank = 0; rank < chunk_keep; rank++) {
                stage2_insert_topk_candidate(s_chunk_cols[rank], s_chunk_probs[rank], K, s_top_cols, s_top_probs);
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void stage2_core_packed(                                                             // AC Stage2 主过程：加入 K 个高后验相关列扩展 cluster。
    unsigned int* H, int* sigma, int* pivot_rows, int* pivot_cols, int* row_pivot_cols, int* affected_rows,
    int* cluster_columns, int* cluster_id, int* row_cluster_association, int* next_cluster_id,
    unsigned int* pivot_cols_packed, unsigned int* cluster_cols_packed,
    const float* p, int m, int n, int pitch, int K,
    int* s_top_cols, float* s_top_probs, int* s_chunk_cols, float* s_chunk_probs)
{
    __shared__ typename Stage2TopKSort::TempStorage sort_storage;
    __shared__ int connected_clusters[256];
    __shared__ int num_clusters;
    __shared__ int s_update_list[AC_MAX_STAGE_ROWS];
    __shared__ int s_update_count;
    __shared__ int s_outside_r;
    __shared__ int s_cluster_present[AC_MAX_STAGE_ROWS];

    stage2_collect_topk_columns(pivot_cols_packed, p, n, pitch, K,
                                s_top_cols, s_top_probs, s_chunk_cols, s_chunk_probs,
                                sort_storage);

    for (int iter = 0; iter < K; iter++) {                                                                      // 遍历校验行。
        int global_best_c = s_top_cols[iter];                                                                   // 保存全局最佳 pivot 错误列。
        if (global_best_c == -1) break;                                                                         // 保存全局最佳 pivot 错误列。

        stage2_reset_column_analysis(&s_outside_r, &s_update_count, s_cluster_present);
        stage2_mark_column_connectivity(H, row_cluster_association, global_best_c, m, pitch,                    // 分析新列连接到外部行、已有 cluster 或多个 cluster。
                                         &s_outside_r, s_cluster_present);
        stage2_register_selected_column(global_best_c, s_outside_r,                                             // 把 Stage2 选中列加入 C，可能新建 block 或合并 cluster。
                                        pivot_rows, pivot_cols, row_pivot_cols, affected_rows,
                                        cluster_columns, cluster_id, row_cluster_association, next_cluster_id,
                                        pivot_cols_packed, cluster_cols_packed,
                                        s_cluster_present, connected_clusters, &num_clusters);
        if (num_clusters == -1) {
            int out_r = connected_clusters[0];                                                                  // 选择与当前列相连的第一个外部 cluster。
            stage2_collect_update_rows_for_new_pivot(H, global_best_c, out_r, m, pitch,
                                                     s_update_list, &s_update_count);
            stage2_apply_new_pivot_elimination(H, sigma, affected_rows,                                         // 新列引入外部行时，将该列作为新 pivot 继续消元。
                                               out_r, s_update_list, s_update_count, pitch);
        } else {
            stage2_merge_connected_clusters(num_clusters, connected_clusters, s_cluster_present,                // 新列连通多个 cluster 时，将它们合并。
                                            cluster_id, row_cluster_association, m, n);
        }
    }
}

__global__ void stage2_megakernel_packed(
    unsigned int* H, int* sigma, int* pivot_rows, int* pivot_cols, int* row_pivot_cols, int* affected_rows,
    int* cluster_columns, int* cluster_id, int* row_cluster_association, int* next_cluster_id,
    unsigned int* pivot_cols_packed, unsigned int* cluster_cols_packed,
    const float* p, int m, int n, int pitch, int K)
{
    extern __shared__ unsigned char stage2_topk_smem[];
    int* s_top_cols = reinterpret_cast<int*>(stage2_topk_smem);
    float* s_top_probs = reinterpret_cast<float*>(s_top_cols + K);
    int* s_chunk_cols = reinterpret_cast<int*>(s_top_probs + K);
    float* s_chunk_probs = reinterpret_cast<float*>(s_chunk_cols + K);

    stage2_core_packed(                                                                                         // AC Stage2 主过程：加入 K 个高后验相关列扩展 cluster。
        H, sigma, pivot_rows, pivot_cols, row_pivot_cols, affected_rows,
        cluster_columns, cluster_id, row_cluster_association, next_cluster_id,
        pivot_cols_packed, cluster_cols_packed,
        p, m, n, pitch, K, s_top_cols, s_top_probs, s_chunk_cols, s_chunk_probs);
}

__global__ void stage1_debug_megakernel_packed(
    unsigned int* H, int* sigma, int* pivot_rows, int* pivot_cols, int* row_pivot_cols, int* affected_rows,
    int* cluster_columns, int* cluster_id, int* row_cluster_association, int* next_cluster_id,
    unsigned int* pivot_cols_packed, const float* p, int m, int n, int pitch, int* d_num_pivots,
    int* trace_rows, int* trace_cols, int* trace_count, int trace_capacity)
{
    __shared__ int pivot_count;
    __shared__ int s_active_rows[AC_MAX_STAGE_ROWS];
    __shared__ int s_active_count;
    __shared__ int s_update_list[AC_MAX_STAGE_ROWS];
    __shared__ int s_update_count;
    __shared__ float warp_best_prob[32];
    __shared__ int warp_best_r[32];
    __shared__ int warp_best_c[32];

    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    if (tid == 0) {
        pivot_count = 0;                                                                                        // Stage1 开始前清空本 shot 已选 pivot 计数。
        if (trace_count != nullptr) *trace_count = 0;                                                           // 累计当前 cluster 的消元轨迹长度。
    }
    __syncthreads();

    for (int iter = 0; iter < m; iter++) {                                                                      // 遍历校验行。
        stage1_collect_active_rows(sigma, pivot_rows, m, s_active_rows, &s_active_count);                       // Stage1 收集仍为 1 且未被 pivot 覆盖的 syndrome 行。
        stage1_choose_best_pivot(H, pivot_cols_packed, p, s_active_rows, s_active_count,                        // Stage1 在活跃行邻接的非 pivot 列中选最高后验概率列。
                                 n, pitch, warp_best_prob, warp_best_r, warp_best_c);

        int global_best_r = warp_best_r[0];                                                                     // 保存全局最佳 pivot 所在的 syndrome 行。
        int global_best_c = warp_best_c[0];                                                                     // 保存全局最佳 pivot 错误列。
        if (global_best_r == -1) break;                                                                         // 保存全局最佳 pivot 所在的 syndrome 行。

        if (tid == 0) {
            int pos = pivot_count;                                                                              // 记录新 pivot 在当前局部列表中的位置。
            if (pos < trace_capacity) {
                trace_rows[pos] = global_best_r;                                                                // 调试轨迹：记录本次选择的行。
                trace_cols[pos] = global_best_c;                                                                // 调试轨迹：记录本次选择的列。
            }
            if (trace_count != nullptr) *trace_count = pos + 1;                                                 // 累计当前 cluster 的消元轨迹长度。
        }
        __syncthreads();

        stage1_collect_update_rows(H, m, pitch, global_best_r, global_best_c,                                   // Stage1 找出含 pivot 列的其他行，准备 GF(2) 消元。
                                   s_update_list, &s_update_count);
        stage1_register_new_cluster(global_best_r, global_best_c,                                               // Stage1 把 pivot 行和 pivot 列登记成一个初始 cluster。
                                    pivot_rows, pivot_cols, row_pivot_cols, affected_rows,
                                    cluster_columns, cluster_id, row_cluster_association, next_cluster_id,
                                    pivot_cols_packed, &pivot_count);
        stage1_apply_pivot_elimination(H, sigma, affected_rows,                                                 // Stage1 用 pivot 行消去其他行中的 pivot 列，并更新 syndrome。
                                       global_best_r, s_update_list, s_update_count, pitch);
    }

    if (tid == 0) *d_num_pivots = pivot_count;                                                                  // 累计当前失败 shot 已经选出的 pivot 数量。
}

__global__ void stage2_debug_megakernel_packed(
    unsigned int* H, int* sigma, int* pivot_rows, int* pivot_cols, int* row_pivot_cols, int* affected_rows,
    int* cluster_columns, int* cluster_id, int* row_cluster_association, int* next_cluster_id,
    unsigned int* pivot_cols_packed, unsigned int* cluster_cols_packed,
    const float* p, int m, int n, int pitch, int K,
    int* trace_types, int* trace_rows, int* trace_cols, int* trace_count, int trace_capacity)
{
    extern __shared__ unsigned char stage2_topk_smem[];
    int* s_top_cols = reinterpret_cast<int*>(stage2_topk_smem);
    float* s_top_probs = reinterpret_cast<float*>(s_top_cols + K);
    int* s_chunk_cols = reinterpret_cast<int*>(s_top_probs + K);
    float* s_chunk_probs = reinterpret_cast<float*>(s_chunk_cols + K);

    __shared__ typename Stage2TopKSort::TempStorage sort_storage;
    __shared__ int connected_clusters[256];
    __shared__ int num_clusters;
    __shared__ int s_update_list[AC_MAX_STAGE_ROWS];
    __shared__ int s_update_count;
    __shared__ int s_outside_r;
    __shared__ int s_cluster_present[AC_MAX_STAGE_ROWS];
    __shared__ int selected_count;

    if (threadIdx.x == 0) {
        selected_count = 0;                                                                                     // selected_count 表示当前阶段实际参与处理的数量。
        if (trace_count != nullptr) *trace_count = 0;                                                           // 累计当前 cluster 的消元轨迹长度。
    }
    __syncthreads();

    stage2_collect_topk_columns(pivot_cols_packed, p, n, pitch, K,
                                s_top_cols, s_top_probs, s_chunk_cols, s_chunk_probs,
                                sort_storage);

    for (int iter = 0; iter < K; iter++) {                                                                      // 遍历校验行。
        int global_best_c = s_top_cols[iter];                                                                   // 保存全局最佳 pivot 错误列。
        if (global_best_c == -1) break;                                                                         // 保存全局最佳 pivot 错误列。

        stage2_reset_column_analysis(&s_outside_r, &s_update_count, s_cluster_present);
        stage2_mark_column_connectivity(H, row_cluster_association, global_best_c, m, pitch,                    // 分析新列连接到外部行、已有 cluster 或多个 cluster。
                                         &s_outside_r, s_cluster_present);
        stage2_register_selected_column(global_best_c, s_outside_r,                                             // 把 Stage2 选中列加入 C，可能新建 block 或合并 cluster。
                                        pivot_rows, pivot_cols, row_pivot_cols, affected_rows,
                                        cluster_columns, cluster_id, row_cluster_association, next_cluster_id,
                                        pivot_cols_packed, cluster_cols_packed,
                                        s_cluster_present, connected_clusters, &num_clusters);

        if (threadIdx.x == 0) {
            int pos = selected_count++;                                                                         // 为 Stage3 选中的候选列分配写入位置。
            if (pos < trace_capacity) {
                trace_types[pos] = (num_clusters == -1) ? 1 : 2;                                                // 调试轨迹：记录 Stage2 操作类型。
                trace_rows[pos] = (num_clusters == -1) ? connected_clusters[0] : -1;                            // 调试轨迹：记录本次选择的行。
                trace_cols[pos] = global_best_c;                                                                // 调试轨迹：记录本次选择的列。
            }
            if (trace_count != nullptr) *trace_count = pos + 1;                                                 // 累计当前 cluster 的消元轨迹长度。
        }
        __syncthreads();

        if (num_clusters == -1) {
            int out_r = connected_clusters[0];                                                                  // 选择与当前列相连的第一个外部 cluster。
            stage2_collect_update_rows_for_new_pivot(H, global_best_c, out_r, m, pitch,
                                                     s_update_list, &s_update_count);
            stage2_apply_new_pivot_elimination(H, sigma, affected_rows,                                         // 新列引入外部行时，将该列作为新 pivot 继续消元。
                                               out_r, s_update_list, s_update_count, pitch);
        } else {
            stage2_merge_connected_clusters(num_clusters, connected_clusters, s_cluster_present,                // 新列连通多个 cluster 时，将它们合并。
                                            cluster_id, row_cluster_association, m, n);
        }
    }
}


__global__ void stage2_batch_megakernel_packed(
    unsigned int* H_batch, int* sigma_batch, int* pivot_rows_batch, int* pivot_cols_batch, int* row_pivot_cols_batch, int* affected_rows_batch,
    int* cluster_columns_batch, int* cluster_id_batch, int* row_cluster_association_batch, int* next_cluster_id_batch,
    unsigned int* pivot_cols_packed_batch, unsigned int* cluster_cols_packed_batch,
    const float* p_all_shots, const int* failed_indices,
    int m, int n, int pitch, int failed_offset, int K)
{
    extern __shared__ unsigned char stage2_topk_smem[];
    int* s_top_cols = reinterpret_cast<int*>(stage2_topk_smem);
    float* s_top_probs = reinterpret_cast<float*>(s_top_cols + K);
    int* s_chunk_cols = reinterpret_cast<int*>(s_top_probs + K);
    float* s_chunk_probs = reinterpret_cast<float*>(s_chunk_cols + K);

    int local = blockIdx.x;                                                                                     // AC 小批次内的失败 shot 编号。
    int failed_pos = failed_offset + local;                                                                     // 失败 shot 列表中的位置。
    int shot_local = failed_indices[failed_pos];                                                                // 失败 shot 在 BP batch 中的原编号。

    unsigned int* H = H_batch + (size_t)local * m * pitch;                                                      // 维护当前 BP-AC 阶段的调度或调试信息。
    int* sigma = sigma_batch + (size_t)local * m;                                                               // sigma 参与当前 BP-AC 阶段的数据整理。
    int* pivot_rows = pivot_rows_batch + (size_t)local * m;                                                     // 定位当前失败 shot 的 pivot 行标记数组。
    int* pivot_cols = pivot_cols_batch + (size_t)local * n;                                                     // 定位当前失败 shot 的 pivot 列标记数组。
    int* row_pivot_cols = row_pivot_cols_batch + (size_t)local * m;                                             // 行到 pivot 列的映射，Stage3 使用。
    int* affected_rows = affected_rows_batch + (size_t)local * m;                                               // 受消元影响的行，Stage2 从这里扩展。
    int* cluster_columns = cluster_columns_batch + (size_t)local * n;                                           // 定位当前失败 shot 的 cluster 错误列集合。
    int* cluster_id = cluster_id_batch + (size_t)local * n;                                                     // 每个错误列所属 cluster。
    int* row_cluster_association = row_cluster_association_batch + (size_t)local * m;                           // 每个校验行所属 cluster。
    int* next_cluster_id = next_cluster_id_batch + local;                                                       // 定位错误列到 cluster 编号的归属表。
    unsigned int* pivot_cols_packed = pivot_cols_packed_batch + (size_t)local * pitch;                          // 定位 pivot 列位图，用位扫描快速跳过已选列。
    unsigned int* cluster_cols_packed = cluster_cols_packed_batch + (size_t)local * pitch;                      // 定位 cluster 列位图，用位扫描快速收集候选列。
    const float* p = p_all_shots + (size_t)shot_local * n;                                                      // p 表示 BP 概率或 LLR 权重。

    stage2_core_packed(                                                                                         // AC Stage2 主过程：加入 K 个高后验相关列扩展 cluster。
        H, sigma, pivot_rows, pivot_cols, row_pivot_cols, affected_rows,
        cluster_columns, cluster_id, row_cluster_association, next_cluster_id,
        pivot_cols_packed, cluster_cols_packed,
        p, m, n, pitch, K, s_top_cols, s_top_probs, s_chunk_cols, s_chunk_probs);
}





struct Stage3SharedMemoryView {                                                                                 // Stage3 共享内存布局：局部 C、sigma、pivot、L 和概率桶。
    unsigned int* C_col;
    int* sigma_i;
    int* pivot_cols;
    int* non_pivot_cols;
    float* col_LLRs;
    unsigned int* L_i_partial;
    float* log_sum_0;
    float* log_sum_1;
};

__device__ __forceinline__ Stage3SharedMemoryView stage3_make_shared_view(int* shared_mem, int k) {             // Stage3 共享内存布局：局部 C、sigma、pivot、L 和概率桶。
    Stage3SharedMemoryView smem;                                                                                // Stage3 共享内存布局：局部 C、sigma、pivot、L 和概率桶。
    smem.C_col       = (unsigned int*)shared_mem;                                                               // 维护当前 BP-AC 阶段的调度或调试信息。
    smem.sigma_i     = (int*)(smem.C_col + MAX_CLUSTER_COLS * PITCH_WORDS);                                     // 维护当前 BP-AC 阶段的调度或调试信息。
    smem.pivot_cols  = smem.sigma_i + MAX_CLUSTER_ROWS;                                                         // 维护当前 BP-AC 阶段的调度或调试信息。
    smem.non_pivot_cols = smem.pivot_cols + MAX_CLUSTER_ROWS;                                                   // 维护当前 BP-AC 阶段的调度或调试信息。
    smem.col_LLRs    = (float*)(smem.non_pivot_cols + MAX_CLUSTER_COLS);                                        // 维护当前 BP-AC 阶段的调度或调试信息。
    smem.L_i_partial = (unsigned int*)(smem.col_LLRs + MAX_CLUSTER_COLS);                                       // 维护当前 BP-AC 阶段的调度或调试信息。
    smem.log_sum_0   = (float*)(smem.L_i_partial + MAX_CLUSTER_COLS);                                           // 维护当前 BP-AC 阶段的调度或调试信息。
    smem.log_sum_1   = smem.log_sum_0 + k;                                                                      // 维护当前 BP-AC 阶段的调度或调试信息。
    return smem;
}

__device__ __forceinline__ void stage3_init_cluster_status(int cluster_id, int* cluster_status) {
    if (threadIdx.x == 0 && cluster_status != nullptr) {
        cluster_status[cluster_id] = 0;                                                                         // 维护 AC cluster 的编号、规模或归属关系。
    }
    __syncthreads();
}

__device__ __forceinline__ bool stage3_validate_cluster_limits(                                                 // 检查 cluster 行列数是否超出 Stage3 可处理上限。
    int cluster_id, int row_count, int col_count, int k, int* cluster_status)
{
    if (row_count > MAX_CLUSTER_ROWS || col_count > MAX_CLUSTER_COLS) {
        if (threadIdx.x == 0 && cluster_status != nullptr) {
            cluster_status[cluster_id] = 1;                                                                     // 维护 AC cluster 的编号、规模或归属关系。
        }
        return false;
    }

    if (k > MAX_PACKED_LOGICALS || k > MAX_K) {
        if (threadIdx.x == 0 && cluster_status != nullptr) {
            cluster_status[cluster_id] = 3;                                                                     // 维护 AC cluster 的编号、规模或归属关系。
        }
        return false;
    }
    return true;
}

__device__ __forceinline__ void stage3_load_cluster_matrix_and_llrs(                                            // 加载当前 cluster 的局部矩阵 C 和列 LLR。
    const unsigned int* H, const float* epsilon,
    const int* rows, const int* cols,
    Stage3SharedMemoryView smem,                                                                                // Stage3 共享内存布局：局部 C、sigma、pivot、L 和概率桶。
    int row_count, int col_count, int pitch)
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    for (int c = tid; c < col_count; c += blockDim.x) {                                                         // 遍历错误列。
        int c_global = cols[c];                                                                                 // c_global 参与当前 BP-AC 阶段的数据整理。
        int word_idx = c_global >> 5;                                                                           // word_idx 参与当前 BP-AC 阶段的数据整理。
        unsigned int bit_mask = 1u << (c_global & 31);                                                          // 生成全局最佳 pivot 列在压缩位图中的掩码。
        for (int w = 0; w < PITCH_WORDS; w++) {
            smem.C_col[c * PITCH_WORDS + w] = 0;                                                                // 维护当前 BP-AC 阶段的调度或调试信息。
        }
        for (int r = 0; r < row_count; r++) {                                                                   // 遍历校验行。
            if (H[rows[r] * pitch + word_idx] & bit_mask) {
                smem.C_col[c * PITCH_WORDS + (r >> 5)] |= (1u << (r & 31));                                     // 维护当前 BP-AC 阶段的调度或调试信息。
            }
        }
        float eps = fmaxf(1e-10f, fminf(1.0f - 1e-10f, __ldg(&epsilon[c_global])));                             // 保存错误先验概率或由其计算出的稳定值。
        smem.col_LLRs[c] = logf((1.0f - eps) / eps);                                                            // 维护当前 BP-AC 阶段的调度或调试信息。
    }
}

__device__ __forceinline__ void stage3_init_sigma_pivots_and_log_sums(
    const int* sigma, const int* rows,
    Stage3SharedMemoryView smem,                                                                                // Stage3 共享内存布局：局部 C、sigma、pivot、L 和概率桶。
    int row_count, int k)
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    for (int r = tid; r < row_count; r += blockDim.x) {                                                         // 遍历校验行。
        smem.sigma_i[r] = sigma[rows[r]];                                                                       // 维护当前 BP-AC 阶段的调度或调试信息。
        smem.pivot_cols[r] = -1;                                                                                // 维护当前 BP-AC 阶段的调度或调试信息。
    }
    for (int l = tid; l < k; l += blockDim.x) {                                                                 // 遍历 logical。
        smem.log_sum_0[l] = -CUDART_INF_F;                                                                      // 维护当前 BP-AC 阶段的调度或调试信息。
        smem.log_sum_1[l] = -CUDART_INF_F;                                                                      // 维护当前 BP-AC 阶段的调度或调试信息。
    }
}

__device__ __forceinline__ void stage3_load_logical_bits(
    const int* L, const int* cols,
    Stage3SharedMemoryView smem,                                                                                // Stage3 共享内存布局：局部 C、sigma、pivot、L 和概率桶。
    int col_count, int n, int k)
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    for (int c = tid; c < col_count; c += blockDim.x) {                                                         // 遍历错误列。
        unsigned int l_bits = 0;                                                                                // 初始化一列错误对应的 logical 翻转位集合。
        for (int l_idx = 0; l_idx < k; l_idx++) {                                                               // 遍历 logical。
            if (L[l_idx * n + cols[c]]) {
                l_bits |= (1u << l_idx);                                                                        // l_bits 参与当前 BP-AC 阶段的数据整理。
            }
        }
        smem.L_i_partial[c] = l_bits;                                                                           // 维护当前 BP-AC 阶段的调度或调试信息。
    }
}

__device__ __forceinline__ void stage3_assign_recorded_pivots(                                                  // 使用 Stage1/2 记录的 row_pivot_cols 恢复局部 pivot 基。
    const int* row_pivot_cols, const int* rows, const int* cols,
    Stage3SharedMemoryView smem,                                                                                // Stage3 共享内存布局：局部 C、sigma、pivot、L 和概率桶。
    int row_count, int col_count)
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    for (int r = tid; r < row_count; r += blockDim.x) {                                                         // 遍历校验行。
        int global_pivot_col = row_pivot_cols[rows[r]];                                                         // 维护 AC 消元中的 pivot 列状态，决定哪些错误列已被选作主元。
        smem.pivot_cols[r] = -1;                                                                                // 维护当前 BP-AC 阶段的调度或调试信息。
        if (global_pivot_col < 0) {
            continue;
        }
        for (int c = 0; c < col_count; c++) {                                                                   // 遍历错误列。
            if (cols[c] == global_pivot_col) {
                smem.pivot_cols[r] = c;                                                                         // 维护当前 BP-AC 阶段的调度或调试信息。
                break;
            }
        }
    }
}

__device__ __forceinline__ bool stage3_check_reduced_form(                                                      // 确认局部 C 的 pivot 列已经是单位阵形态。
    Stage3SharedMemoryView smem,                                                                                // Stage3 共享内存布局：局部 C、sigma、pivot、L 和概率桶。
    int row_count,
    unsigned int* is_reduced)
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    if (tid == 0) {
        *is_reduced = 1;                                                                                        // 维护当前 BP-AC 阶段的调度或调试信息。
    }
    __syncthreads();

    for (int r = tid; r < row_count; r += blockDim.x) {                                                         // 遍历校验行。
        int pivot_col = smem.pivot_cols[r];                                                                     // 维护 AC 消元中的 pivot 列状态，决定哪些错误列已被选作主元。
        if (pivot_col < 0) {
            atomicAnd(is_reduced, 0);
            continue;
        }
        int w_target = r >> 5;                                                                                  // w_target 参与当前 BP-AC 阶段的数据整理。
        unsigned int bit_target = 1u << (r & 31);                                                               // bit_target 参与当前 BP-AC 阶段的数据整理。
        for (int w = 0; w < PITCH_WORDS; w++) {
            unsigned int expected = (w == w_target) ? bit_target : 0;                                           // 给出调试检查期望的单位阵取值。
            if (smem.C_col[pivot_col * PITCH_WORDS + w] != expected) {
                atomicAnd(is_reduced, 0);
                break;
            }
        }
    }
    __syncthreads();
    return (*is_reduced != 0);                                                                                  // 处理当前阶段的边界条件或异常状态。
}

__device__ __forceinline__ bool stage3_check_unambiguous(                                                       // 判断 cluster 的 logical effect 是否由局部 syndrome 唯一决定。
    Stage3SharedMemoryView smem,                                                                                // Stage3 共享内存布局：局部 C、sigma、pivot、L 和概率桶。
    int row_count, int col_count, int k,
    unsigned int* is_unambiguous)
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    if (tid == 0) {
        *is_unambiguous = 1;                                                                                    // 维护当前 BP-AC 阶段的调度或调试信息。
    }
    __syncthreads();

    for (int l_idx = tid; l_idx < k; l_idx += blockDim.x) {                                                     // 遍历 logical。
        if (!(*is_unambiguous)) {
            break;
        }
        unsigned int R_packed[PITCH_WORDS] = {0};                                                               // R_packed 参与当前 BP-AC 阶段的数据整理。
        for (int r = 0; r < row_count; r++) {                                                                   // 遍历校验行。
            if (smem.pivot_cols[r] >= 0 && ((smem.L_i_partial[smem.pivot_cols[r]] >> l_idx) & 1)) {
                R_packed[r >> 5] |= (1u << (r & 31));                                                           // R_packed 参与当前 BP-AC 阶段的数据整理。
            }
        }

        bool local_unambiguous = true;                                                                          // local_unambiguous 参与当前 BP-AC 阶段的数据整理。
        for (int c = 0; c < col_count; c++) {                                                                   // 遍历错误列。
            bool is_pivot_col = false;                                                                          // 维护 AC 消元中的 pivot 列状态，决定哪些错误列已被选作主元。
            for (int r = 0; r < row_count; r++) {                                                               // 遍历校验行。
                if (smem.pivot_cols[r] == c) {
                    is_pivot_col = true;                                                                        // 维护 AC 消元中的 pivot 列状态，决定哪些错误列已被选作主元。
                    break;
                }
            }
            if (is_pivot_col) {
                continue;
            }

            int expected_logical = 0;                                                                           // 初始化候选修正造成的 logical 翻转位。
            for (int w = 0; w < PITCH_WORDS; w++) {
                expected_logical ^= __popc(R_packed[w] & smem.C_col[c * PITCH_WORDS + w]);                      // 保存 logical observable 翻转位或其累积结果。
            }
            expected_logical &= 1;

            if (expected_logical != ((smem.L_i_partial[c] >> l_idx) & 1)) {
                local_unambiguous = false;                                                                      // local_unambiguous 参与当前 BP-AC 阶段的数据整理。
                break;
            }
        }
        if (!local_unambiguous) {
            atomicAnd(is_unambiguous, 0);
        }
    }
    __syncthreads();
    return (*is_unambiguous != 0);                                                                              // 处理当前阶段的边界条件或异常状态。
}

__device__ __forceinline__ void stage3_write_unambiguous_effects(                                               // 无歧义 cluster：直接由 syndrome 线性得到 logical effect。
    Stage3SharedMemoryView smem,                                                                                // Stage3 共享内存布局：局部 C、sigma、pivot、L 和概率桶。
    int row_count, int k,
    int cluster_id, int* cluster_logical_effects)
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    for (int l_idx = tid; l_idx < k; l_idx += blockDim.x) {                                                     // 遍历 logical。
        int lambda_i = 0;                                                                                       // lambda_i 参与当前 BP-AC 阶段的数据整理。
        for (int r = 0; r < row_count; r++) {                                                                   // 遍历校验行。
            if (smem.pivot_cols[r] >= 0 && ((smem.L_i_partial[smem.pivot_cols[r]] >> l_idx) & 1)) {
                lambda_i ^= smem.sigma_i[r];                                                                    // lambda_i 参与当前 BP-AC 阶段的数据整理。
            }
        }
        cluster_logical_effects[cluster_id * k + l_idx] = lambda_i;                                             // 写出当前 cluster 的 logical effect。
    }
}

__device__ __forceinline__ void stage3_prepare_ambiguous_search(                                                // 有歧义 cluster：整理非 pivot 列并准备低权重搜索。
    Stage3SharedMemoryView smem,                                                                                // Stage3 共享内存布局：局部 C、sigma、pivot、L 和概率桶。
    int row_count, int col_count,
    int* num_non_pivots,
    unsigned int* s_sigma_bits)
{
    if (threadIdx.x == 0) {
        *num_non_pivots = 0;                                                                                    // 维护当前 BP-AC 阶段的调度或调试信息。
        for (int c = 0; c < col_count; c++) {                                                                   // 遍历错误列。
            bool is_pivot = false;                                                                              // 默认当前局部列不是 pivot 列。
            for (int r = 0; r < row_count; r++) {                                                               // 遍历校验行。
                if (smem.pivot_cols[r] == c) {
                    is_pivot = true;                                                                            // 确认当前局部列已被选为 pivot。
                    break;
                }
            }
            if (!is_pivot) {
                smem.non_pivot_cols[(*num_non_pivots)++] = c;                                                   // 维护当前 BP-AC 阶段的调度或调试信息。
            }
        }
        for (int w = 0; w < PITCH_WORDS; w++) {
            s_sigma_bits[w] = 0;                                                                                // s_sigma_bits 参与当前 BP-AC 阶段的数据整理。
        }
        for (int r = 0; r < row_count; r++) {                                                                   // 遍历校验行。
            if (smem.sigma_i[r]) {
                s_sigma_bits[r >> 5] |= (1u << (r & 31));                                                       // s_sigma_bits 参与当前 BP-AC 阶段的数据整理。
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void stage3_accumulate_weight0_candidate(                                            // ambiguous 搜索：不选非 pivot 列的候选。
    Stage3SharedMemoryView smem,                                                                                // Stage3 共享内存布局：局部 C、sigma、pivot、L 和概率桶。
    int row_count, int k)
{
    if (threadIdx.x == 0) {
        float base_cost = 0.0f;                                                                                 // 初始化候选修正代价，后面累加所选错误列的 LLR。
        for (int i = 0; i < row_count; i++) {                                                                   // 遍历校验行。
            if (smem.pivot_cols[i] >= 0 && smem.sigma_i[i] == 1) {
                base_cost += smem.col_LLRs[smem.pivot_cols[i]];                                                 // base_cost 参与当前 BP-AC 阶段的数据整理。
            }
        }
        float base_log_weight = -base_cost;                                                                     // 初始化候选修正的对数权重，用来比较局部解优劣。
        if (!isfinite(base_log_weight)) base_log_weight = -CUDART_INF_F;

        for (int l_idx = 0; l_idx < k; l_idx++) {                                                               // 遍历 logical。
            int lambda = 0;                                                                                     // lambda 参与当前 BP-AC 阶段的数据整理。
            for (int i = 0; i < row_count; i++) {                                                               // 遍历校验行。
                if (smem.pivot_cols[i] >= 0 && smem.sigma_i[i] == 1) {
                    lambda ^= (smem.L_i_partial[smem.pivot_cols[i]] >> l_idx) & 1;                              // lambda 参与当前 BP-AC 阶段的数据整理。
                }
            }
            if (lambda == 0) {
                atomicLogAddExpFloat(&smem.log_sum_0[l_idx], base_log_weight);
            } else {
                atomicLogAddExpFloat(&smem.log_sum_1[l_idx], base_log_weight);
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void stage3_accumulate_weight1_candidates(                                           // ambiguous 搜索：选择一个非 pivot 列的候选。
    Stage3SharedMemoryView smem,                                                                                // Stage3 共享内存布局：局部 C、sigma、pivot、L 和概率桶。
    int row_count, int k,
    int num_non_pivots,
    const unsigned int* s_sigma_bits)
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    for (int np_idx = tid; np_idx < num_non_pivots; np_idx += blockDim.x) {
        int g_col = smem.non_pivot_cols[np_idx];                                                                // g_col 对应错误列索引或列集合。
        unsigned int f_bits[PITCH_WORDS];
        for (int w = 0; w < PITCH_WORDS; w++) {
            f_bits[w] = s_sigma_bits[w] ^ smem.C_col[g_col * PITCH_WORDS + w];                                  // f_bits 参与当前 BP-AC 阶段的数据整理。
        }

        float cost = smem.col_LLRs[g_col];                                                                      // cost 参与当前 BP-AC 阶段的数据整理。
        for (int r = 0; r < row_count; r++) {                                                                   // 遍历校验行。
            if (smem.pivot_cols[r] >= 0) {
                int bit = (f_bits[r >> 5] >> (r & 31)) & 1;                                                     // bit 参与当前 BP-AC 阶段的数据整理。
                if (bit) {
                    cost += smem.col_LLRs[smem.pivot_cols[r]];                                                  // cost 参与当前 BP-AC 阶段的数据整理。
                }
            }
        }
        float log_weight = -cost;                                                                               // 初始化候选修正的对数权重，用来比较局部解优劣。
        if (!isfinite(log_weight)) log_weight = -CUDART_INF_F;

        for (int l_idx = 0; l_idx < k; l_idx++) {                                                               // 遍历 logical。
            int lambda = (smem.L_i_partial[g_col] >> l_idx) & 1;                                                // lambda 参与当前 BP-AC 阶段的数据整理。
            for (int r = 0; r < row_count; r++) {                                                               // 遍历校验行。
                if (smem.pivot_cols[r] >= 0 && ((f_bits[r >> 5] >> (r & 31)) & 1)) {
                    lambda ^= (smem.L_i_partial[smem.pivot_cols[r]] >> l_idx) & 1;                              // lambda 参与当前 BP-AC 阶段的数据整理。
                }
            }
            if (lambda == 0) {
                atomicLogAddExpFloat(&smem.log_sum_0[l_idx], log_weight);
            } else {
                atomicLogAddExpFloat(&smem.log_sum_1[l_idx], log_weight);
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void stage3_accumulate_weight2_candidates(                                           // ambiguous 搜索：选择两个非 pivot 列的候选。
    Stage3SharedMemoryView smem,                                                                                // Stage3 共享内存布局：局部 C、sigma、pivot、L 和概率桶。
    int row_count, int k,
    int num_non_pivots,
    const unsigned int* s_sigma_bits)
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    int total_pairs = num_non_pivots * (num_non_pivots - 1) / 2;                                                // total_pairs 参与当前 BP-AC 阶段的数据整理。
    for (int pair_idx = tid; pair_idx < total_pairs; pair_idx += blockDim.x) {
        int col1_idx = 0, col2_idx = 0, temp = pair_idx;                                                        // col1_idx 对应错误列索引或列集合。
        for (col1_idx = 0; col1_idx < num_non_pivots - 1; col1_idx++) {                                         // 遍历错误列。
            int pairs_in_row = num_non_pivots - col1_idx - 1;                                                   // pairs_in_row 对应 syndrome 行索引或行集合。
            if (temp < pairs_in_row) {
                col2_idx = col1_idx + 1 + temp;                                                                 // col2_idx 对应错误列索引或列集合。
                break;
            }
            temp -= pairs_in_row;                                                                               // temp 参与当前 BP-AC 阶段的数据整理。
        }

        int g_col1 = smem.non_pivot_cols[col1_idx];                                                             // g_col1 对应错误列索引或列集合。
        int g_col2 = smem.non_pivot_cols[col2_idx];                                                             // g_col2 对应错误列索引或列集合。
        unsigned int f_bits[PITCH_WORDS];
        for (int w = 0; w < PITCH_WORDS; w++) {
            f_bits[w] = s_sigma_bits[w] ^ smem.C_col[g_col1 * PITCH_WORDS + w] ^ smem.C_col[g_col2 * PITCH_WORDS + w]; // f_bits 参与当前 BP-AC 阶段的数据整理。
        }

        float cost = smem.col_LLRs[g_col1] + smem.col_LLRs[g_col2];                                             // cost 参与当前 BP-AC 阶段的数据整理。
        for (int r = 0; r < row_count; r++) {                                                                   // 遍历校验行。
            if (smem.pivot_cols[r] >= 0) {
                int bit = (f_bits[r >> 5] >> (r & 31)) & 1;                                                     // bit 参与当前 BP-AC 阶段的数据整理。
                if (bit) {
                    cost += smem.col_LLRs[smem.pivot_cols[r]];                                                  // cost 参与当前 BP-AC 阶段的数据整理。
                }
            }
        }
        float log_weight = -cost;                                                                               // 初始化候选修正的对数权重，用来比较局部解优劣。
        if (!isfinite(log_weight)) log_weight = -CUDART_INF_F;

        for (int l_idx = 0; l_idx < k; l_idx++) {                                                               // 遍历 logical。
            int lambda = ((smem.L_i_partial[g_col1] ^ smem.L_i_partial[g_col2]) >> l_idx) & 1;                  // lambda 参与当前 BP-AC 阶段的数据整理。
            for (int r = 0; r < row_count; r++) {                                                               // 遍历校验行。
                if (smem.pivot_cols[r] >= 0 && ((f_bits[r >> 5] >> (r & 31)) & 1)) {
                    lambda ^= (smem.L_i_partial[smem.pivot_cols[r]] >> l_idx) & 1;                              // lambda 参与当前 BP-AC 阶段的数据整理。
                }
            }
            if (lambda == 0) {
                atomicLogAddExpFloat(&smem.log_sum_0[l_idx], log_weight);
            } else {
                atomicLogAddExpFloat(&smem.log_sum_1[l_idx], log_weight);
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void stage3_write_ambiguous_effects(                                                 // 比较 logical=0/1 的累计概率，输出更可能的 effect。
    Stage3SharedMemoryView smem,                                                                                // Stage3 共享内存布局：局部 C、sigma、pivot、L 和概率桶。
    int cluster_id, int k,
    int* cluster_logical_effects)
{
    int tid = threadIdx.x;                                                                                      // block 内线程编号，用来分摊初始化工作。
    for (int l = tid; l < k; l += blockDim.x) {                                                                 // 遍历 logical。
        cluster_logical_effects[cluster_id * k + l] = (smem.log_sum_1[l] > smem.log_sum_0[l]) ? 1 : 0;          // 写出当前 cluster 的 logical effect。
    }
}

__device__ __forceinline__ void stage3_cluster_core(                                                            // AC Stage3 单 cluster 主过程。
    const unsigned int* H, const int* sigma, const int* row_pivot_cols, const int* L, const float* epsilon,
    const int* rows, const int* cols,
    int row_count, int col_count,
    int n, int k, int pitch,
    int cluster_id,
    int* cluster_logical_effects,
    int* cluster_status,
    int* shared_mem)
{
    Stage3SharedMemoryView smem = stage3_make_shared_view(shared_mem, k);                                       // Stage3 共享内存布局：局部 C、sigma、pivot、L 和概率桶。

    stage3_load_cluster_matrix_and_llrs(H, epsilon, rows, cols, smem, row_count, col_count, pitch);             // 加载当前 cluster 的局部矩阵 C 和列 LLR。
    stage3_init_sigma_pivots_and_log_sums(sigma, rows, smem, row_count, k);
    stage3_load_logical_bits(L, cols, smem, col_count, n, k);
    __syncthreads();

    stage3_assign_recorded_pivots(row_pivot_cols, rows, cols, smem, row_count, col_count);                      // 使用 Stage1/2 记录的 row_pivot_cols 恢复局部 pivot 基。
    __syncthreads();

    __shared__ unsigned int is_reduced;
    if (!stage3_check_reduced_form(smem, row_count, &is_reduced)) {                                             // 确认局部 C 的 pivot 列已经是单位阵形态。
        if (threadIdx.x == 0 && cluster_status != nullptr) {
            cluster_status[cluster_id] = 2;                                                                     // 维护 AC cluster 的编号、规模或归属关系。
        }
        return;
    }
    __shared__ unsigned int is_unambiguous;
    if (stage3_check_unambiguous(smem, row_count, col_count, k, &is_unambiguous)) {                             // 判断 cluster 的 logical effect 是否由局部 syndrome 唯一决定。
        stage3_write_unambiguous_effects(smem, row_count, k, cluster_id, cluster_logical_effects);              // 无歧义 cluster：直接由 syndrome 线性得到 logical effect。
        return;
    }

    __shared__ int num_non_pivots;
    __shared__ unsigned int s_sigma_bits[PITCH_WORDS];
    stage3_prepare_ambiguous_search(smem, row_count, col_count, &num_non_pivots, s_sigma_bits);                 // 有歧义 cluster：整理非 pivot 列并准备低权重搜索。
    __syncthreads();
    stage3_accumulate_weight0_candidate(smem, row_count, k);                                                    // ambiguous 搜索：不选非 pivot 列的候选。
    stage3_accumulate_weight1_candidates(smem, row_count, k, num_non_pivots, s_sigma_bits);                     // ambiguous 搜索：选择一个非 pivot 列的候选。
    stage3_accumulate_weight2_candidates(smem, row_count, k, num_non_pivots, s_sigma_bits);                     // ambiguous 搜索：选择两个非 pivot 列的候选。
    stage3_write_ambiguous_effects(smem, cluster_id, k, cluster_logical_effects);                               // 比较 logical=0/1 的累计概率，输出更可能的 effect。
}

__global__ void stage3_analyze_clusters_kernel(
    const unsigned int* H, const int* sigma, const int* row_pivot_cols, const int* L, const float* epsilon,
    const int* cluster_rows, const int* cluster_cols,
    const int* cluster_row_offsets, const int* cluster_col_offsets,
    const int* cluster_row_counts, const int* cluster_col_counts,
    int m, int n, int k, int pitch, int num_clusters, int* cluster_logical_effects, int* cluster_status)
{
    int cluster_id = blockIdx.x;                                                                                // 定位错误列到 cluster 编号的归属表。
    if (cluster_id >= num_clusters) return;

    int row_start = cluster_row_offsets[cluster_id];                                                            // row_start 对应 syndrome 行索引或行集合。
    int col_start = cluster_col_offsets[cluster_id];                                                            // col_start 对应错误列索引或列集合。
    int row_count = cluster_row_counts[cluster_id];                                                             // row_count 表示当前阶段实际参与处理的数量。
    int col_count = cluster_col_counts[cluster_id];                                                             // col_count 表示当前阶段实际参与处理的数量。

    stage3_init_cluster_status(cluster_id, cluster_status);
    if (!stage3_validate_cluster_limits(cluster_id, row_count, col_count, k, cluster_status)) {                 // 检查 cluster 行列数是否超出 Stage3 可处理上限。
        return;
    }

    const int* rows = &cluster_rows[row_start];                                                                 // rows 对应 syndrome 行索引或行集合。
    const int* cols = &cluster_cols[col_start];                                                                 // cols 对应错误列索引或列集合。

    extern __shared__ int shared_mem[];
    stage3_cluster_core(                                                                                        // AC Stage3 单 cluster 主过程。
        H, sigma, row_pivot_cols, L, epsilon,
        rows, cols,
        row_count, col_count,
        n, k, pitch,
        cluster_id,
        cluster_logical_effects,
        cluster_status,
        shared_mem);
}


__global__ void stage3_analyze_clusters_flat_kernel(
    const unsigned int* H_batch, const int* sigma_batch, const int* row_pivot_cols_batch, const int* L, const float* epsilon,
    const int* cluster_rows, const int* cluster_cols,
    const int* cluster_row_offsets, const int* cluster_col_offsets,
    const int* cluster_row_counts, const int* cluster_col_counts,
    const int* cluster_to_local,
    int m, int n, int k, int pitch, int total_clusters,
    int* cluster_logical_effects, int* cluster_status)
{
    int cluster_id = blockIdx.x;                                                                                // 定位错误列到 cluster 编号的归属表。
    if (cluster_id >= total_clusters) return;

    int local_failed = cluster_to_local[cluster_id];                                                            // 保存 BP 失败样本列表或容量。
    const unsigned int* H = H_batch + (size_t)local_failed * m * pitch;                                         // 维护当前 BP-AC 阶段的调度或调试信息。
    const int* sigma = sigma_batch + (size_t)local_failed * m;                                                  // sigma 参与当前 BP-AC 阶段的数据整理。
    const int* row_pivot_cols = row_pivot_cols_batch + (size_t)local_failed * m;                                // 行到 pivot 列的映射，Stage3 使用。

    int row_start = cluster_row_offsets[cluster_id];                                                            // row_start 对应 syndrome 行索引或行集合。
    int col_start = cluster_col_offsets[cluster_id];                                                            // col_start 对应错误列索引或列集合。
    int row_count = cluster_row_counts[cluster_id];                                                             // row_count 表示当前阶段实际参与处理的数量。
    int col_count = cluster_col_counts[cluster_id];                                                             // col_count 表示当前阶段实际参与处理的数量。

    stage3_init_cluster_status(cluster_id, cluster_status);
    if (!stage3_validate_cluster_limits(cluster_id, row_count, col_count, k, cluster_status)) {                 // 检查 cluster 行列数是否超出 Stage3 可处理上限。
        return;
    }

    const int* rows = &cluster_rows[row_start];                                                                 // rows 对应 syndrome 行索引或行集合。
    const int* cols = &cluster_cols[col_start];                                                                 // cols 对应错误列索引或列集合。

    extern __shared__ int shared_mem[];
    stage3_cluster_core(                                                                                        // AC Stage3 单 cluster 主过程。
        H, sigma, row_pivot_cols, L, epsilon,
        rows, cols,
        row_count, col_count,
        n, k, pitch,
        cluster_id,
        cluster_logical_effects,
        cluster_status,
        shared_mem);
}

__global__ void stage3_merge_cluster_effects_by_local_kernel(                                                   // 把 cluster logical effect 异或合并成 shot 预测。
    const int* cluster_logical_effects, const int* cluster_to_local,
    int total_clusters, int cur_failed, int k, int* final_effects_batch)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;                                                            // 全局线程编号。
    int total = total_clusters * k;                                                                             // total 参与当前 BP-AC 阶段的数据整理。
    if (idx >= total) return;                                                                                   // 越界线程直接退出。

    int cluster_id = idx / k;                                                                                   // 定位错误列到 cluster 编号的归属表。
    int logical_idx = idx - cluster_id * k;                                                                     // 保存 logical observable 翻转位或其累积结果。
    int local_failed = cluster_to_local[cluster_id];                                                            // 保存 BP 失败样本列表或容量。
    if (local_failed < 0 || local_failed >= cur_failed) return;

    int v = cluster_logical_effects[cluster_id * k + logical_idx] & 1;                                          // 写出当前 cluster 的 logical effect。
    if (v) {
        atomicXor(reinterpret_cast<unsigned int*>(&final_effects_batch[local_failed * k + logical_idx]), 1u);   // 写出当前失败 shot 的合并 logical effect。
    }
}

__global__ void stage3_merge_cluster_effects_kernel(const int* cluster_logical_effects, int num_clusters, int k, int* final_logical_effects) {  // 把 cluster logical effect 异或合并成 shot 预测。
    int logical_idx = threadIdx.x + blockIdx.x * blockDim.x;                                                    // 保存 logical observable 翻转位或其累积结果。
    if (logical_idx >= k) return;
    int total_effect = 0;                                                                                       // 初始化当前 logical 的翻转奇偶值。
    for (int cluster = 0; cluster < num_clusters; cluster++) {                                                  // 遍历校验行。
        total_effect ^= cluster_logical_effects[cluster * k + logical_idx];                                     // 写出当前 cluster 的 logical effect。
    }
    final_logical_effects[logical_idx] = total_effect;                                                          // 保存 logical observable 翻转位或其累积结果。
}

void collect_cluster_info(                                                                                      // 从 row/column cluster 标号整理出 Stage3 需要的紧凑列表。
    const int* d_cluster_id, const int* d_row_cluster_association, int m, int n, int num_clusters,
    std::vector<int>& cluster_rows, std::vector<int>& cluster_cols, std::vector<int>& cluster_row_offsets,
    std::vector<int>& cluster_col_offsets, std::vector<int>& cluster_row_counts, std::vector<int>& cluster_col_counts,
    CUDAMemoryManager& mem_manager)
{
    std::vector<int> cluster_id_host(n);
    std::vector<int> row_cluster_host(m);
    mem_manager.copy_to_host((int*)d_cluster_id, cluster_id_host);
    mem_manager.copy_to_host((int*)d_row_cluster_association, row_cluster_host);
    cudaDeviceSynchronize();

    std::vector<std::vector<int>> rows_per_cluster(num_clusters);
    std::vector<std::vector<int>> cols_per_cluster(num_clusters);
    for (int row = 0; row < m; row++) {                                                                         // 遍历校验行。
        int cid = row_cluster_host[row];                                                                        // cid 参与当前 BP-AC 阶段的数据整理。
        if (cid >= 0 && cid < num_clusters) rows_per_cluster[cid].push_back(row);
    }
    for (int col = 0; col < n; col++) {                                                                         // 遍历错误列。
        int cid = cluster_id_host[col];                                                                         // cid 参与当前 BP-AC 阶段的数据整理。
        if (cid >= 0 && cid < num_clusters) cols_per_cluster[cid].push_back(col);
    }

    std::vector<int> valid_cluster_indices;
    for (int old_id = 0; old_id < num_clusters; old_id++) {                                                     // 遍历 cluster。
        if (!rows_per_cluster[old_id].empty() || !cols_per_cluster[old_id].empty()) {
            valid_cluster_indices.push_back(old_id);
        }
    }

    int actual_num_clusters = valid_cluster_indices.size();                                                     // 维护 AC cluster 的编号、规模或归属关系。
    cluster_row_offsets.resize(actual_num_clusters + 1);
    cluster_col_offsets.resize(actual_num_clusters + 1);
    cluster_row_counts.resize(actual_num_clusters);
    cluster_col_counts.resize(actual_num_clusters);

    int total_rows = 0, total_cols = 0;                                                                         // total_rows 对应 syndrome 行索引或行集合。
    for (int new_id = 0; new_id < actual_num_clusters; new_id++) {                                              // 遍历 cluster。
        int old_id = valid_cluster_indices[new_id];                                                             // old_id 参与当前 BP-AC 阶段的数据整理。
        cluster_row_offsets[new_id] = total_rows;                                                               // 维护 cluster 的校验行集合，决定 Stage3 局部方程组的行。
        cluster_col_offsets[new_id] = total_cols;                                                               // 维护 cluster 的错误列集合，Stage3 只在这些列上求局部修正。
        cluster_row_counts[new_id] = rows_per_cluster[old_id].size();                                           // 维护 cluster 的校验行集合，决定 Stage3 局部方程组的行。
        cluster_col_counts[new_id] = cols_per_cluster[old_id].size();                                           // 维护 cluster 的错误列集合，Stage3 只在这些列上求局部修正。
        total_rows += cluster_row_counts[new_id];                                                               // total_rows 对应 syndrome 行索引或行集合。
        total_cols += cluster_col_counts[new_id];                                                               // total_cols 对应错误列索引或列集合。
    }
    cluster_row_offsets[actual_num_clusters] = total_rows;                                                      // 维护 cluster 的校验行集合，决定 Stage3 局部方程组的行。
    cluster_col_offsets[actual_num_clusters] = total_cols;                                                      // 维护 cluster 的错误列集合，Stage3 只在这些列上求局部修正。

    cluster_rows.resize(total_rows);
    cluster_cols.resize(total_cols);
    int row_idx = 0, col_idx = 0;                                                                               // row_idx 对应 syndrome 行索引或行集合。
    for (int new_id = 0; new_id < actual_num_clusters; new_id++) {                                              // 遍历 cluster。
        int old_id = valid_cluster_indices[new_id];                                                             // old_id 参与当前 BP-AC 阶段的数据整理。
        for (int row : rows_per_cluster[old_id]) cluster_rows[row_idx++] = row;                                 // 遍历校验行。
        for (int col : cols_per_cluster[old_id]) cluster_cols[col_idx++] = col;                                 // 遍历错误列。
    }
}
