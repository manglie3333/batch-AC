// ============================================================================
// 声明主机侧后端，保存矩阵、缓存和解码统计。
// ============================================================================

#ifndef AC_BACKEND_CUH
#define AC_BACKEND_CUH

#include "ac_decoder.h"
#include <vector>
#include <string>
#include <stdint.h>



struct ACDecodeStats {                                                                                          // 记录一次解码中 BP、AC、Stage3 和 cluster 的统计信息。

    double seconds_bp = 0.0;                                                                                    // 统计 BP 消息传递阶段耗时。
    double seconds_bp_projection = 0.0;                                                                         // 统计 BP 收敛样本投影到 logical observable 的耗时。
    double seconds_compact = 0.0;                                                                               // 统计筛选 BP 失败 shot 的耗时。
    double seconds_ac_init = 0.0;                                                                               // 统计 AC 工作矩阵、syndrome 和状态数组初始化耗时。
    double seconds_stage1_batch = 0.0;                                                                          // 统计 Stage1 选择 pivot 并执行消元的耗时。
    double seconds_stage2_batch = 0.0;                                                                          // 统计 Stage2 从受影响行扩展 cluster 的耗时。
    double seconds_cluster_collect = 0.0;                                                                       // 统计整理 cluster 行列集合的耗时。
    double seconds_stage3 = 0.0;                                                                                // 统计 Stage3 局部方程求解和回代修正耗时。
    double seconds_zero_cluster_fallback = 0.0;                                                                 // 统计没有形成 cluster 时的兜底处理耗时。


    long long num_ac_microbatches = 0;                                                                          // 记录 AC 阶段被拆成多少个小批次执行。
    long long total_clusters = 0;                                                                               // 累计所有 BP 失败 shot 形成的 cluster 数。
    long long total_cluster_rows = 0;                                                                           // 累计 Stage3 小矩阵涉及的校验行数量。
    long long total_cluster_cols = 0;                                                                           // 累计 Stage3 小矩阵涉及的错误列数量。
    long long num_zero_cluster_failed_shots = 0;                                                                // 记录 BP 失败但没有可用 cluster 的 shot 数。
    long long num_stage3_too_large = 0;                                                                         // 记录 cluster 超出 Stage3 固定缓冲区容量的次数。
    long long num_stage3_not_reduced = 0;                                                                       // 记录 Stage3 消元后仍未完全解释 syndrome 的次数。
    long long num_stage3_k_limit = 0;                                                                           // 记录 Stage3 候选列数超过限制的次数。
    long long num_stage3_other_status = 0;                                                                      // 记录 Stage3 返回其他异常状态的次数。


    int max_clusters_per_failed_shot = 0;                                                                       // 记录单个失败 shot 里最多形成多少个 cluster。
    int max_cluster_rows = 0;                                                                                   // 记录最大 cluster 包含的校验行数。
    int max_cluster_cols = 0;                                                                                   // 记录最大 cluster 包含的错误列数。


    long long num_stage3_flat_launches = 0;                                                                     // 记录 Stage3 扁平化 kernel 的启动次数。
    int max_flat_clusters_per_stage3_launch = 0;                                                                // 记录单次 Stage3 启动中最多处理的 cluster 数。

    long long resolved_stage2_K = 0;                                                                            // 记录实际采用的 Stage2 扩展列数 K。
};

class ACCudaBackend {                                                                                           // 主机侧 BP-AC 后端，管理矩阵、缓存和批量解码入口。
private:

    int m, n, k, pitch;
    int bp_iterations, stage2_K;

    int num_edges;

    std::vector<int> host_L;
    std::vector<float> host_epsilon;


    CUDAMemoryManager* mem_manager;


    unsigned int* d_H_packed_MASTER;
    float* d_epsilon;
    int* d_L;


    int* d_sp_row_ptr;
    int* d_sp_col_idx;
    int* d_sp_col_ptr;
    int* d_sp_row_idx;
    int* d_csc_to_csr;
    int* d_csr_to_csc;


    unsigned int* d_H_packed;
    int* d_sigma;
    float* d_p;
    float* d_var_msgs;
    float* d_check_msgs;
    int* d_hard_decision;
    float* d_prior_llr;
    int* d_converged;                                                                                           // BP 是否已解释 syndrome。
    int* d_actual_iters;                                                                                        // 记录 BP 实际使用的迭代轮数。


    int* d_pivot_rows;

    int* d_pivot_cols;

    int* d_row_pivot_cols;
    int* d_affected_rows;
    int* d_cluster_columns;
    int* d_cluster_id;
    int* d_row_cluster_association;
    int* d_next_cluster_id;
    int* d_num_pivots;
    unsigned int* d_pivot_cols_packed;
    unsigned int* d_cluster_cols_packed;
    int* d_final_effects;

    int* d_c_rows;
    int* d_c_cols;
    int* d_c_row_off;
    int* d_c_col_off;
    int* d_c_row_cnt;
    int* d_c_col_cnt;
    int* d_cluster_effs;
    int* d_cluster_status;


    int stage3_flat_cluster_capacity = 0;                                                                       // Stage3 扁平队列可容纳的 cluster 数。
    int stage3_flat_row_capacity = 0;                                                                           // Stage3 扁平行缓冲区容量。
    int stage3_flat_col_capacity = 0;                                                                           // Stage3 扁平列缓冲区容量。
    int stage3_flat_failed_capacity = 0;                                                                        // 确定 Stage3 扁平化缓冲区要覆盖的失败 shot 容量。
    int* d_flat_c_rows = nullptr;                                                                               // d_flat_c_rows 对应 syndrome 行索引或行集合。
    int* d_flat_c_cols = nullptr;                                                                               // d_flat_c_cols 对应错误列索引或列集合。
    int* d_flat_c_row_off = nullptr;                                                                            // d_flat_c_row_off 对应 syndrome 行索引或行集合。
    int* d_flat_c_col_off = nullptr;                                                                            // d_flat_c_col_off 对应错误列索引或列集合。
    int* d_flat_c_row_cnt = nullptr;                                                                            // d_flat_c_row_cnt 对应 syndrome 行索引或行集合。
    int* d_flat_c_col_cnt = nullptr;                                                                            // d_flat_c_col_cnt 对应错误列索引或列集合。
    int* d_flat_cluster_to_local = nullptr;                                                                     // 维护 AC cluster 的编号、规模或归属关系。
    int* d_flat_cluster_effs = nullptr;                                                                         // 维护 AC cluster 的编号、规模或归属关系。
    int* d_flat_cluster_status = nullptr;                                                                       // 维护 AC cluster 的编号、规模或归属关系。
    int* d_flat_final_effects_batch = nullptr;                                                                  // 保存 Stage3 合并后的 logical 翻转结果。


    int batch_capacity = 0;                                                                                     // 记录当前 BP batch 工作区可容纳的 shot 数。
    int* d_sigma_batch = nullptr;                                                                               // d_sigma_batch 参与当前 BP-AC 阶段的数据整理。
    float* d_p_batch = nullptr;                                                                                 // d_p_batch 参与当前 BP-AC 阶段的数据整理。
    float* d_var_msgs_batch = nullptr;                                                                          // 保存 BP 消息传递缓冲区指针。
    float* d_check_msgs_batch = nullptr;                                                                        // 保存 BP 消息传递缓冲区指针。
    float* d_prior_llr_batch = nullptr;                                                                         // d_prior_llr_batch 表示 BP 概率或 LLR 权重。
    int* d_hard_decision_batch = nullptr;                                                                       // d_hard_decision_batch 参与当前 BP-AC 阶段的数据整理。
    int* d_converged_batch = nullptr;                                                                           // BP 是否已解释 syndrome。
    int* d_actual_iters_batch = nullptr;                                                                        // 记录 BP 实际使用的迭代轮数。
    int* d_predictions_batch = nullptr;                                                                         // 保存 logical observable 预测输出缓冲区。
    int* d_failed_indices = nullptr;                                                                            // 保存 BP 失败样本列表或容量。
    int* d_num_failed = nullptr;                                                                                // 记录 BP 失败 shot 数量，决定 AC 阶段需要处理多少样本。


    int ac_batch_capacity = 0;                                                                                  // 记录当前 BP batch 工作区可容纳的 shot 数。
    unsigned int* d_ac_H_packed_batch = nullptr;                                                                // 维护当前 BP-AC 阶段的调度或调试信息。
    int* d_ac_sigma_batch = nullptr;                                                                            // d_ac_sigma_batch 参与当前 BP-AC 阶段的数据整理。
    int* d_ac_pivot_rows_batch = nullptr;                                                                       // 维护 AC 消元中的 pivot 行状态，表示哪些 syndrome 行已被解释。

    int* d_ac_pivot_cols_batch = nullptr;                                                                       // 维护 AC 消元中的 pivot 列状态，决定哪些错误列已被选作主元。

    int* d_ac_row_pivot_cols_batch = nullptr;                                                                   // 维护 AC 消元中的 pivot 列状态，决定哪些错误列已被选作主元。
    int* d_ac_affected_rows_batch = nullptr;                                                                    // d_ac_affected_rows_batch 对应 syndrome 行索引或行集合。
    int* d_ac_cluster_columns_batch = nullptr;                                                                  // 维护 cluster 的错误列集合，Stage3 只在这些列上求局部修正。
    int* d_ac_cluster_id_batch = nullptr;                                                                       // 维护 AC cluster 的编号、规模或归属关系。
    int* d_ac_row_cluster_association_batch = nullptr;                                                          // 维护 cluster 的校验行集合，决定 Stage3 局部方程组的行。
    int* d_ac_next_cluster_id_batch = nullptr;                                                                  // 维护 AC cluster 的编号、规模或归属关系。
    int* d_ac_num_pivots_batch = nullptr;                                                                       // 累计当前失败 shot 已经选出的 pivot 数量。
    unsigned int* d_ac_pivot_cols_packed_batch = nullptr;                                                       // 维护 AC 消元中的 pivot 列状态，决定哪些错误列已被选作主元。
    unsigned int* d_ac_cluster_cols_packed_batch = nullptr;                                                     // 保存当前 cluster 关联的错误列集合。


    void ensure_batch_capacity(int requested_capacity);                                                         // 按当前 batch size 扩容 BP 缓冲区。
    void ensure_ac_batch_capacity(int requested_capacity);                                                      // 按失败 shot 小批次扩容 AC 缓冲区。
    void ensure_stage3_flat_capacity(int cluster_capacity, int row_capacity, int col_capacity, int failed_capacity);  // 按 cluster 总行列数扩容 Stage3 扁平缓存。

    ACDecodeStats last_stats;

public:

    ACCudaBackend(int m, int n, int k, int bp_iterations, int stage2_K,
                  const int* H_dense, const int* L_dense, const float* epsilon);

    ~ACCudaBackend();



    void decode_batch(int num_shots, const int* flat_syndromes, int* flat_predictions, int* bp_status);
    std::string decode_one_debug_json(const int* syndrome, int bp_top_count, int stage3_top_count);             // 单 shot 调试接口：导出 BP 后验、Stage1/2 轨迹和 Stage3 候选。
    const ACDecodeStats& get_last_stats() const { return last_stats; }
};

#endif
