// ============================================================================
// 声明 BP-AC 解码器常量、结构和 GPU 核函数接口。
// ============================================================================

#ifndef AC_DECODER_H
#define AC_DECODER_H

#include <vector>
#include <cuda_runtime.h>
#include <chrono>
#include <stdexcept>
#include <stdint.h>
#include <string>



#define MAX_CLUSTER_ROWS 256                                                                                    // Stage3 单簇最大校验行数；超过后 shared memory 无法容纳。
#define MAX_CLUSTER_COLS 768                                                                                    // Stage3 单簇最大错误列数；限制局部搜索规模。
#define PITCH_WORDS 8                                                                                           // 每行打包矩阵使用的 32 位字数量。
#define MAX_K 80                                                                                                // 逻辑观测量累计概率数组的容量上限。
#define MAX_PACKED_LOGICALS 32                                                                                  // logical effect 当前打包在一个 32 位整数中。
#define AC_MAX_STAGE_ROWS 3072
#define BP_POSTERIOR_CLAMP 1e-12f



struct SparseMatrix {                                                                                           // H 的稀疏表示；CSR 用于校验节点，CSC 用于错误节点。
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<int> col_ptr;
    std::vector<int> row_idx;
};

class CUDAMemoryManager {                                                                                       // 构造期常驻 GPU 数据的内存池。
private:


    void* pool_ptr = nullptr;                                                                                   // GPU 内存池起始地址，集中保存 BP/AC 解码用到的临时数组。
    size_t current_offset = 0;                                                                                  // 内存池当前写入位置，下一块解码工作区从这里继续分配。
    size_t total_capacity;

public:


    CUDAMemoryManager(size_t pool_size_mb = 128) {
        total_capacity = pool_size_mb * 1024 * 1024;                                                            // 内存池总容量上限，用来判断临时解码数组是否会超出显存池。
        if (cudaMalloc(&pool_ptr, total_capacity) != cudaSuccess) {
            throw std::runtime_error("Arena cudaMalloc failed.");
        }
    }

    ~CUDAMemoryManager() {
        if (pool_ptr) cudaFree(pool_ptr);
    }


    void reset_offset() { current_offset = 0; }                                                                 // 重置内存池分配位置，新一轮解码可复用前面的临时显存。

    template<typename T>
    T* allocate(size_t count) {
        size_t bytes = count * sizeof(T);                                                                       // 本次数组申请的字节数，随后会按对齐边界补齐。
        size_t remainder = bytes % 256;                                                                         // 字节数未对齐的余量，用来计算需要补齐多少空间。
        if (remainder != 0) bytes += (256 - remainder);                                                         // 把内存池申请大小补齐到 256 字节边界。
        if (current_offset + bytes > total_capacity) {
            throw std::runtime_error("Arena Memory Exhausted!");
        }
        void* ptr = (char*)pool_ptr + current_offset;                                                           // 当前分配出的工作区地址，交给对应的 GPU 解码数组使用。
        current_offset += bytes;                                                                                // 内存池当前写入位置，下一块解码工作区从这里继续分配。
        return static_cast<T*>(ptr);
    }


    template<typename T>
    T* allocate_and_copy(const std::vector<T>& host_data) {
        T* device_ptr = allocate<T>(host_data.size());                                                          // 矩阵或向量复制到 GPU 后的地址。
        cudaMemcpy(device_ptr, host_data.data(), host_data.size() * sizeof(T), cudaMemcpyHostToDevice);
        return device_ptr;
    }


    template<typename T>
    void copy_to_host(T* device_ptr, std::vector<T>& host_data) {
        cudaMemcpy(host_data.data(), device_ptr, host_data.size() * sizeof(T), cudaMemcpyDeviceToHost);
    }
};


SparseMatrix dense_to_sparse(const std::vector<int>& H_dense, int m, int n);                                    // 把 dense H 转为 BP 消息传递使用的 Tanner 图邻接表。


__global__ void bp_megakernel_fused(
    const int* __restrict__ d_row_ptr, const int* __restrict__ d_col_idx,
    const int* __restrict__ d_col_ptr, const int* __restrict__ d_row_idx,
    const int* __restrict__ d_sigma, const float* __restrict__ d_epsilon,
    float* __restrict__ d_var_msgs, float* __restrict__ d_check_msgs,
    float* __restrict__ d_prior_llr, float* __restrict__ d_p,
    int* __restrict__ d_hard_decision, const int* __restrict__ d_csc_to_csr,
    const int* __restrict__ d_csr_to_csc,
    int m, int n, int max_iters, int* __restrict__ d_actual_iters, int* __restrict__ d_converged);              // 记录 BP 实际使用的迭代轮数。



__global__ void bp_batch_megakernel_fused(                                                                      // 批量 BP kernel；一个 block 解一个 shot。
    const int* __restrict__ d_row_ptr, const int* __restrict__ d_col_idx,
    const int* __restrict__ d_col_ptr, const int* __restrict__ d_row_idx,
    const int* __restrict__ d_sigma_batch, const float* __restrict__ d_epsilon,
    float* __restrict__ d_var_msgs_batch, float* __restrict__ d_check_msgs_batch,
    float* __restrict__ d_prior_llr_batch, float* __restrict__ d_p_batch,
    int* __restrict__ d_hard_decision_batch, const int* __restrict__ d_csc_to_csr,
    const int* __restrict__ d_csr_to_csc,
    int m, int n, int num_edges, int max_iters,
    int* __restrict__ d_actual_iters_batch, int* __restrict__ d_converged_batch);                               // 记录 BP 实际使用的迭代轮数。


__global__ void project_bp_converged_kernel(                                                                    // BP 收敛 shot 直接用 L 投影成 logical 预测。
    const int* __restrict__ d_hard_decision_batch,
    const int* __restrict__ d_L,
    const int* __restrict__ d_converged_batch,                                                                  // BP 是否已解释 syndrome。
    int* __restrict__ d_predictions_batch,
    int batch_size, int n, int k);



__global__ void compact_failed_shots_kernel(                                                                    // 筛出 BP 未收敛 shot，形成 AC 输入列表。
    const int* __restrict__ d_converged_batch,                                                                  // BP 是否已解释 syndrome。
    int* __restrict__ d_failed_indices,
    int* __restrict__ d_num_failed,
    int batch_size);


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
    int m, int n, int pitch, int failed_offset);


__global__ void stage1_batch_megakernel_packed(
    unsigned int* H_batch, int* sigma_batch, int* pivot_rows_batch, int* pivot_cols_batch, int* row_pivot_cols_batch, int* affected_rows_batch,
    int* cluster_columns_batch, int* cluster_id_batch, int* row_cluster_association_batch, int* next_cluster_id_batch,
    unsigned int* pivot_cols_packed_batch, const float* p_all_shots, const int* failed_indices,
    int m, int n, int pitch, int failed_offset, int* num_pivots_batch);


__global__ void stage2_batch_megakernel_packed(
    unsigned int* H_batch, int* sigma_batch, int* pivot_rows_batch, int* pivot_cols_batch, int* row_pivot_cols_batch, int* affected_rows_batch,
    int* cluster_columns_batch, int* cluster_id_batch, int* row_cluster_association_batch, int* next_cluster_id_batch,
    unsigned int* pivot_cols_packed_batch, unsigned int* cluster_cols_packed_batch,
    const float* p_all_shots, const int* failed_indices,
    int m, int n, int pitch, int failed_offset, int K);


__global__ void stage1_megakernel_packed(
    unsigned int* H, int* sigma, int* pivot_rows, int* pivot_cols, int* row_pivot_cols, int* affected_rows,
    int* cluster_columns, int* cluster_id, int* row_cluster_association, int* next_cluster_id,
    unsigned int* pivot_cols_packed, const float* p, int m, int n, int pitch, int* d_num_pivots);


__global__ void stage2_megakernel_packed(
    unsigned int* H, int* sigma, int* pivot_rows, int* pivot_cols, int* row_pivot_cols, int* affected_rows,
    int* cluster_columns, int* cluster_id, int* row_cluster_association, int* next_cluster_id,
    unsigned int* pivot_cols_packed, unsigned int* cluster_cols_packed,
    const float* p, int m, int n, int pitch, int K);


__global__ void stage1_debug_megakernel_packed(
    unsigned int* H, int* sigma, int* pivot_rows, int* pivot_cols, int* row_pivot_cols, int* affected_rows,
    int* cluster_columns, int* cluster_id, int* row_cluster_association, int* next_cluster_id,
    unsigned int* pivot_cols_packed, const float* p, int m, int n, int pitch, int* d_num_pivots,
    int* trace_rows, int* trace_cols, int* trace_count, int trace_capacity);


__global__ void stage2_debug_megakernel_packed(
    unsigned int* H, int* sigma, int* pivot_rows, int* pivot_cols, int* row_pivot_cols, int* affected_rows,
    int* cluster_columns, int* cluster_id, int* row_cluster_association, int* next_cluster_id,
    unsigned int* pivot_cols_packed, unsigned int* cluster_cols_packed,
    const float* p, int m, int n, int pitch, int K,
    int* trace_types, int* trace_rows, int* trace_cols, int* trace_count, int trace_capacity);



__global__ void stage3_analyze_clusters_kernel(
    const unsigned int* H, const int* sigma, const int* row_pivot_cols, const int* L, const float* epsilon,
    const int* cluster_rows, const int* cluster_cols,
    const int* cluster_row_offsets, const int* cluster_col_offsets,
    const int* cluster_row_counts, const int* cluster_col_counts,
    int m, int n, int k, int pitch, int num_clusters, int* cluster_logical_effects, int* cluster_status);




__global__ void stage3_analyze_clusters_flat_kernel(
    const unsigned int* H_batch, const int* sigma_batch, const int* row_pivot_cols_batch, const int* L, const float* epsilon,
    const int* cluster_rows, const int* cluster_cols,
    const int* cluster_row_offsets, const int* cluster_col_offsets,
    const int* cluster_row_counts, const int* cluster_col_counts,
    const int* cluster_to_local,
    int m, int n, int k, int pitch, int total_clusters,
    int* cluster_logical_effects, int* cluster_status);


__global__ void stage3_merge_cluster_effects_kernel(                                                            // 把 cluster logical effect 异或合并成 shot 预测。
    const int* cluster_logical_effects, int num_clusters, int k, int* final_logical_effects);


__global__ void stage3_merge_cluster_effects_by_local_kernel(                                                   // 把 cluster logical effect 异或合并成 shot 预测。
    const int* cluster_logical_effects, const int* cluster_to_local,
    int total_clusters, int cur_failed, int k, int* final_effects_batch);



void collect_cluster_info(                                                                                      // 从 row/column cluster 标号整理出 Stage3 需要的紧凑列表。
    const int* d_cluster_id, const int* d_row_cluster_association, int m, int n, int num_clusters,
    std::vector<int>& cluster_rows, std::vector<int>& cluster_cols, std::vector<int>& cluster_row_offsets,
    std::vector<int>& cluster_col_offsets, std::vector<int>& cluster_row_counts, std::vector<int>& cluster_col_counts,
    CUDAMemoryManager& mem_manager);

#endif
