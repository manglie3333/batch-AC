// ============================================================================
// 实现批量调度：BP 先解码，失败样本进入 AC，最后合并逻辑预测。
// ============================================================================

#include "ac_backend.cuh"
#include <iostream>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>

#ifdef _WIN32
#define AC_API __declspec(dllexport)
#else
#define AC_API __attribute__((visibility("default")))
#endif

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" + std::to_string(__LINE__) + \
                                 " - " + cudaGetErrorString(err__)); \
    } \
} while (0)

template <typename T>
static void free_device_buffer_noexcept(T*& ptr) noexcept {
    if (ptr) {
        cudaFree(ptr);
        ptr = nullptr;                                                                                          // 当前分配出的工作区地址，交给对应的 GPU 解码数组使用。
    }
}

template <typename T>
static void release_device_buffer(T*& ptr) {
    if (ptr) {
        CUDA_CHECK(cudaFree(ptr));
        ptr = nullptr;                                                                                          // 当前分配出的工作区地址，交给对应的 GPU 解码数组使用。
    }
}

ACCudaBackend::ACCudaBackend(int m, int n, int k, int bp_iterations, int stage2_K,                              // 构造后端：上传 H、L、epsilon，并准备 BP/AC 常驻数据。
                             const int* H_dense, const int* L_dense, const float* epsilon)
    : m(m), n(n), k(k), bp_iterations(bp_iterations), stage2_K(stage2_K)
{
    if (k > MAX_PACKED_LOGICALS || k > MAX_K) {
        throw std::runtime_error("Current GPU Stage3 packs logical effects in a 32-bit word; k must be <= 32."); // 当前实现把 logical effect 打包到 32 位，observable 数超过 32 时直接拒绝。
    }
    if (m > AC_MAX_STAGE_ROWS) {
        throw std::runtime_error("Current Stage1/2 shared-memory implementation supports at most AC_MAX_STAGE_ROWS detector rows.");
    }
    pitch = (n + 31) / 32;                                                                                      // H 位压缩后每行需要的 32-bit word 数。
    mem_manager = new CUDAMemoryManager(128);                                                                   // 创建统一 GPU 内存池，后续矩阵和工作区都从这里申请。

    std::vector<int> H_vec(H_dense, H_dense + (m * n));
    std::vector<int> L_vec(L_dense, L_dense + (k * n));
    std::vector<float> eps_vec(epsilon, epsilon + n);

    host_L = L_vec;                                                                                             // 在主机侧保留 L 矩阵，调试和 fallback 投影会读取它。
    host_epsilon = eps_vec;                                                                                     // 在主机侧保留错误先验概率，调试候选排序会读取它。

    SparseMatrix sp = dense_to_sparse(H_vec, m, n);                                                             // 把 dense H 转为 BP 消息传递使用的 Tanner 图邻接表。
    num_edges = sp.row_ptr[m];                                                                                  // Tanner 图边数，决定 BP 消息数组长度。

    std::vector<int> csc_to_csr_host(num_edges);
    std::vector<int> current_row_head = sp.row_ptr;                                                             // 记录每个校验行当前写入到 CSR 边表的位置。
    for (int c = 0; c < n; c++) {                                                                               // 遍历错误列。
        for (int i = sp.col_ptr[c]; i < sp.col_ptr[c + 1]; i++) {                                               // 遍历错误列。
            csc_to_csr_host[i] = current_row_head[sp.row_idx[i]]++;                                             // 建立 CSC 边到 CSR 边的映射，使 BP 两种消息布局可以互相定位。
        }
    }

    std::vector<int> csr_to_csc_host(num_edges);
    for (int i = 0; i < num_edges; i++) {
        csr_to_csc_host[csc_to_csr_host[i]] = i;                                                                // 建立 CSC 边到 CSR 边的映射，使 BP 两种消息布局可以互相定位。
    }

    std::vector<unsigned int> H_packed_host(m * pitch, 0);
    for (int r = 0; r < m; r++) {                                                                               // 遍历校验行。
        for (int c = 0; c < n; c++) {                                                                           // 遍历错误列。
            if (H_dense[r * n + c]) {
                H_packed_host[r * pitch + (c / 32)] |= (1u << (c % 32));                                        // 把 dense H 的 1 写入压缩位图，AC 阶段按位扫描候选列。
            }
        }
    }

    d_H_packed_MASTER = mem_manager->allocate_and_copy<unsigned int>(H_packed_host);                            // 把压缩后的原始 H 上传到 GPU，初始化每个失败 shot 的工作矩阵。
    d_epsilon = mem_manager->allocate_and_copy<float>(eps_vec);                                                 // 把错误先验概率上传到 GPU，供 BP 初始化 LLR。
    d_L = mem_manager->allocate_and_copy<int>(L_vec);                                                           // 把 logical 矩阵 L 上传到 GPU，用于 logical observable 投影。

    d_sp_row_ptr = mem_manager->allocate_and_copy<int>(sp.row_ptr);                                             // GPU 侧 CSR 行指针，BP 按校验行遍历邻接错误列。
    d_sp_col_idx = mem_manager->allocate_and_copy<int>(sp.col_idx);                                             // GPU 侧 CSR 列索引，BP 从校验行找到相连错误列。
    d_sp_col_ptr = mem_manager->allocate_and_copy<int>(sp.col_ptr);                                             // GPU 侧 CSC 列指针，BP 按错误列遍历相连校验行。
    d_sp_row_idx = mem_manager->allocate_and_copy<int>(sp.row_idx);                                             // GPU 侧 CSC 行索引，BP 从错误列找到相连校验行。
    d_csc_to_csr = mem_manager->allocate_and_copy<int>(csc_to_csr_host);                                        // 把 CSC 到 CSR 的边映射上传到 GPU，供 BP 消息更新索引转换。
    d_csr_to_csc = mem_manager->allocate_and_copy<int>(csr_to_csc_host);                                        // 把 CSR 到 CSC 的边映射上传到 GPU，供 BP 消息更新索引转换。

    d_H_packed = mem_manager->allocate<unsigned int>(m * pitch);                                                // 为单 shot 调试分配可消元 H 工作矩阵。
    d_sigma = mem_manager->allocate<int>(m);                                                                    // 为单 shot 调试分配 syndrome 工作向量。
    d_p = mem_manager->allocate<float>(n);                                                                      // 为单 shot 调试分配 BP 后验概率数组。
    d_var_msgs = mem_manager->allocate<float>(num_edges);                                                       // 定位当前 shot 的变量到校验 BP 消息缓冲区。
    d_check_msgs = mem_manager->allocate<float>(num_edges);                                                     // 定位当前 shot 的校验到变量 BP 消息缓冲区。
    d_hard_decision = mem_manager->allocate<int>(n);                                                            // 定位当前 shot 的 BP 硬判决错误向量。
    d_prior_llr = mem_manager->allocate<float>(n);                                                              // 为单 shot 调试分配先验 LLR 数组。
    d_converged = mem_manager->allocate<int>(1);                                                                // BP 是否已解释 syndrome。
    d_actual_iters = mem_manager->allocate<int>(1);                                                             // 记录 BP 实际使用的迭代轮数。

    d_pivot_rows = mem_manager->allocate<int>(m);                                                               // 维护 AC 消元中的 pivot 行状态，表示哪些 syndrome 行已被解释。
    d_pivot_cols = mem_manager->allocate<int>(n);                                                               // 维护 AC 消元中的 pivot 列状态，决定哪些错误列已被选作主元。
    d_row_pivot_cols = mem_manager->allocate<int>(m);                                                           // 定位行到 pivot 列的映射，Stage3 回代会读取它。
    d_affected_rows = mem_manager->allocate<int>(m);                                                            // 定位受消元影响的校验行标记，Stage2 从这些行扩展。
    d_cluster_columns = mem_manager->allocate<int>(n);                                                          // 定位当前失败 shot 的 cluster 错误列集合。
    d_cluster_id = mem_manager->allocate<int>(n);                                                               // 定位错误列到 cluster 编号的归属表。
    d_row_cluster_association = mem_manager->allocate<int>(m);                                                  // 定位校验行到 cluster 编号的归属表。
    d_next_cluster_id = mem_manager->allocate<int>(1);                                                          // 定位错误列到 cluster 编号的归属表。
    d_num_pivots = mem_manager->allocate<int>(1);                                                               // 累计当前失败 shot 已经选出的 pivot 数量。
    d_pivot_cols_packed = mem_manager->allocate<unsigned int>(pitch);                                           // 定位 pivot 列位图，用位扫描快速跳过已选列。
    d_cluster_cols_packed = mem_manager->allocate<unsigned int>(pitch);                                         // 定位 cluster 列位图，用位扫描快速收集候选列。
    d_final_effects = mem_manager->allocate<int>(k);                                                            // 为单 shot 调试保存最终 logical 翻转结果。

    d_c_rows = mem_manager->allocate<int>(m);                                                                   // Stage3 收集到的 cluster 校验行列表。
    d_c_cols = mem_manager->allocate<int>(n);                                                                   // Stage3 收集到的 cluster 错误列列表。
    d_c_row_off = mem_manager->allocate<int>(n + 1);                                                            // 每个 cluster 在行列表中的起始偏移。
    d_c_col_off = mem_manager->allocate<int>(n + 1);                                                            // 每个 cluster 在列列表中的起始偏移。
    d_c_row_cnt = mem_manager->allocate<int>(n);                                                                // 每个 cluster 包含的校验行数量。
    d_c_col_cnt = mem_manager->allocate<int>(n);                                                                // 每个 cluster 包含的错误列数量。
    d_cluster_effs = mem_manager->allocate<int>(n * k);                                                         // 维护 AC cluster 的编号、规模或归属关系。
    d_cluster_status = mem_manager->allocate<int>(n);                                                           // 维护 AC cluster 的编号、规模或归属关系。
}

ACCudaBackend::~ACCudaBackend() {
    free_device_buffer_noexcept(d_sigma_batch);
    free_device_buffer_noexcept(d_p_batch);
    free_device_buffer_noexcept(d_var_msgs_batch);
    free_device_buffer_noexcept(d_check_msgs_batch);
    free_device_buffer_noexcept(d_prior_llr_batch);
    free_device_buffer_noexcept(d_hard_decision_batch);
    free_device_buffer_noexcept(d_converged_batch);                                                             // BP 是否已解释 syndrome。
    free_device_buffer_noexcept(d_actual_iters_batch);                                                          // 记录 BP 实际使用的迭代轮数。
    free_device_buffer_noexcept(d_predictions_batch);
    free_device_buffer_noexcept(d_failed_indices);
    free_device_buffer_noexcept(d_num_failed);

    free_device_buffer_noexcept(d_ac_H_packed_batch);
    free_device_buffer_noexcept(d_ac_sigma_batch);
    free_device_buffer_noexcept(d_ac_pivot_rows_batch);
    free_device_buffer_noexcept(d_ac_pivot_cols_batch);
    free_device_buffer_noexcept(d_ac_row_pivot_cols_batch);
    free_device_buffer_noexcept(d_ac_affected_rows_batch);
    free_device_buffer_noexcept(d_ac_cluster_columns_batch);
    free_device_buffer_noexcept(d_ac_cluster_id_batch);
    free_device_buffer_noexcept(d_ac_row_cluster_association_batch);
    free_device_buffer_noexcept(d_ac_next_cluster_id_batch);
    free_device_buffer_noexcept(d_ac_num_pivots_batch);
    free_device_buffer_noexcept(d_ac_pivot_cols_packed_batch);
    free_device_buffer_noexcept(d_ac_cluster_cols_packed_batch);

    free_device_buffer_noexcept(d_flat_c_rows);
    free_device_buffer_noexcept(d_flat_c_cols);
    free_device_buffer_noexcept(d_flat_c_row_off);
    free_device_buffer_noexcept(d_flat_c_col_off);
    free_device_buffer_noexcept(d_flat_c_row_cnt);
    free_device_buffer_noexcept(d_flat_c_col_cnt);
    free_device_buffer_noexcept(d_flat_cluster_to_local);
    free_device_buffer_noexcept(d_flat_cluster_effs);
    free_device_buffer_noexcept(d_flat_cluster_status);
    free_device_buffer_noexcept(d_flat_final_effects_batch);
    delete mem_manager;
}

static int get_env_int_or_default(const char* name, int default_value) {
    const char* value = std::getenv(name);                                                                      // 读取环境变量中的批大小或阶段参数配置。
    if (value == nullptr || value[0] == '\0') return default_value;
    int parsed = std::atoi(value);                                                                              // 把环境变量解析成整数配置值。
    return parsed > 0 ? parsed : default_value;
}

static double elapsed_seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

static void create_cuda_event_pair(cudaEvent_t* start, cudaEvent_t* stop) {
    CUDA_CHECK(cudaEventCreate(start));
    CUDA_CHECK(cudaEventCreate(stop));
}

static double cuda_event_elapsed_seconds(cudaEvent_t start, cudaEvent_t stop) {
    float ms = 0.0f;                                                                                            // 保存 CUDA event 测得的阶段耗时毫秒数。
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    return static_cast<double>(ms) / 1000.0;
}

static void destroy_cuda_event_pair(cudaEvent_t start, cudaEvent_t stop) {
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}

static size_t stage2_topk_shared_bytes(int K) {
    return (size_t)std::max(0, K) * (2 * sizeof(int) + 2 * sizeof(float));
}

void ACCudaBackend::ensure_batch_capacity(int requested_capacity) {                                             // 按当前 batch size 扩容 BP 缓冲区。
    if (requested_capacity <= batch_capacity) return;

    release_device_buffer(d_sigma_batch);
    release_device_buffer(d_p_batch);
    release_device_buffer(d_var_msgs_batch);
    release_device_buffer(d_check_msgs_batch);
    release_device_buffer(d_prior_llr_batch);
    release_device_buffer(d_hard_decision_batch);
    release_device_buffer(d_converged_batch);                                                                   // BP 是否已解释 syndrome。
    release_device_buffer(d_actual_iters_batch);                                                                // 记录 BP 实际使用的迭代轮数。
    release_device_buffer(d_predictions_batch);
    release_device_buffer(d_failed_indices);
    release_device_buffer(d_num_failed);

    batch_capacity = requested_capacity;                                                                        // 记录当前 BP batch 工作区可容纳的 shot 数。
    CUDA_CHECK(cudaMalloc(&d_sigma_batch,           sizeof(int)   * (size_t)batch_capacity * m));
    CUDA_CHECK(cudaMalloc(&d_p_batch,               sizeof(float) * (size_t)batch_capacity * n));
    CUDA_CHECK(cudaMalloc(&d_var_msgs_batch,        sizeof(float) * (size_t)batch_capacity * num_edges));
    CUDA_CHECK(cudaMalloc(&d_check_msgs_batch,      sizeof(float) * (size_t)batch_capacity * num_edges));
    CUDA_CHECK(cudaMalloc(&d_prior_llr_batch,       sizeof(float) * (size_t)batch_capacity * n));
    CUDA_CHECK(cudaMalloc(&d_hard_decision_batch,   sizeof(int)   * (size_t)batch_capacity * n));
    CUDA_CHECK(cudaMalloc(&d_converged_batch,       sizeof(int)   * (size_t)batch_capacity));                   // BP 是否已解释 syndrome。
    CUDA_CHECK(cudaMalloc(&d_actual_iters_batch,    sizeof(int)   * (size_t)batch_capacity));                   // 记录 BP 实际使用的迭代轮数。
    CUDA_CHECK(cudaMalloc(&d_predictions_batch,     sizeof(int)   * (size_t)batch_capacity * k));
    CUDA_CHECK(cudaMalloc(&d_failed_indices,        sizeof(int)   * (size_t)batch_capacity));
    CUDA_CHECK(cudaMalloc(&d_num_failed,            sizeof(int)));
}

void ACCudaBackend::ensure_ac_batch_capacity(int requested_capacity) {                                          // 按失败 shot 小批次扩容 AC 缓冲区。
    if (requested_capacity <= ac_batch_capacity) return;

    release_device_buffer(d_ac_H_packed_batch);
    release_device_buffer(d_ac_sigma_batch);
    release_device_buffer(d_ac_pivot_rows_batch);
    release_device_buffer(d_ac_pivot_cols_batch);
    release_device_buffer(d_ac_row_pivot_cols_batch);
    release_device_buffer(d_ac_affected_rows_batch);
    release_device_buffer(d_ac_cluster_columns_batch);
    release_device_buffer(d_ac_cluster_id_batch);
    release_device_buffer(d_ac_row_cluster_association_batch);
    release_device_buffer(d_ac_next_cluster_id_batch);
    release_device_buffer(d_ac_num_pivots_batch);
    release_device_buffer(d_ac_pivot_cols_packed_batch);
    release_device_buffer(d_ac_cluster_cols_packed_batch);

    ac_batch_capacity = requested_capacity;                                                                     // 记录当前 BP batch 工作区可容纳的 shot 数。
    CUDA_CHECK(cudaMalloc(&d_ac_H_packed_batch, sizeof(unsigned int) * (size_t)ac_batch_capacity * m * pitch));
    CUDA_CHECK(cudaMalloc(&d_ac_sigma_batch, sizeof(int) * (size_t)ac_batch_capacity * m));
    CUDA_CHECK(cudaMalloc(&d_ac_pivot_rows_batch, sizeof(int) * (size_t)ac_batch_capacity * m));
    CUDA_CHECK(cudaMalloc(&d_ac_pivot_cols_batch, sizeof(int) * (size_t)ac_batch_capacity * n));
    CUDA_CHECK(cudaMalloc(&d_ac_row_pivot_cols_batch, sizeof(int) * (size_t)ac_batch_capacity * m));
    CUDA_CHECK(cudaMalloc(&d_ac_affected_rows_batch, sizeof(int) * (size_t)ac_batch_capacity * m));
    CUDA_CHECK(cudaMalloc(&d_ac_cluster_columns_batch, sizeof(int) * (size_t)ac_batch_capacity * n));
    CUDA_CHECK(cudaMalloc(&d_ac_cluster_id_batch, sizeof(int) * (size_t)ac_batch_capacity * n));
    CUDA_CHECK(cudaMalloc(&d_ac_row_cluster_association_batch, sizeof(int) * (size_t)ac_batch_capacity * m));
    CUDA_CHECK(cudaMalloc(&d_ac_next_cluster_id_batch, sizeof(int) * (size_t)ac_batch_capacity));
    CUDA_CHECK(cudaMalloc(&d_ac_num_pivots_batch, sizeof(int) * (size_t)ac_batch_capacity));
    CUDA_CHECK(cudaMalloc(&d_ac_pivot_cols_packed_batch, sizeof(unsigned int) * (size_t)ac_batch_capacity * pitch));
    CUDA_CHECK(cudaMalloc(&d_ac_cluster_cols_packed_batch, sizeof(unsigned int) * (size_t)ac_batch_capacity * pitch));
}


void ACCudaBackend::ensure_stage3_flat_capacity(int cluster_capacity, int row_capacity, int col_capacity, int failed_capacity) {  // 按 cluster 总行列数扩容 Stage3 扁平缓存。
    cluster_capacity = std::max(1, cluster_capacity);                                                           // 维护 AC cluster 的编号、规模或归属关系。
    row_capacity = std::max(1, row_capacity);                                                                   // row_capacity 对应 syndrome 行索引或行集合。
    col_capacity = std::max(1, col_capacity);                                                                   // col_capacity 对应错误列索引或列集合。
    failed_capacity = std::max(1, failed_capacity);                                                             // 确定 Stage3 扁平化缓冲区要覆盖的失败 shot 容量。

    bool need_realloc =                                                                                         // 判断 Stage3 扁平化缓冲区是否需要按更大失败样本数重新申请。
        cluster_capacity > stage3_flat_cluster_capacity ||
        row_capacity > stage3_flat_row_capacity ||
        col_capacity > stage3_flat_col_capacity ||
        failed_capacity > stage3_flat_failed_capacity;
    if (!need_realloc) return;

    release_device_buffer(d_flat_c_rows);
    release_device_buffer(d_flat_c_cols);
    release_device_buffer(d_flat_c_row_off);
    release_device_buffer(d_flat_c_col_off);
    release_device_buffer(d_flat_c_row_cnt);
    release_device_buffer(d_flat_c_col_cnt);
    release_device_buffer(d_flat_cluster_to_local);
    release_device_buffer(d_flat_cluster_effs);
    release_device_buffer(d_flat_cluster_status);
    release_device_buffer(d_flat_final_effects_batch);

    stage3_flat_cluster_capacity = std::max(cluster_capacity, stage3_flat_cluster_capacity * 2);                // Stage3 扁平队列可容纳的 cluster 数。
    stage3_flat_row_capacity = std::max(row_capacity, stage3_flat_row_capacity * 2);                            // Stage3 扁平行缓冲区容量。
    stage3_flat_col_capacity = std::max(col_capacity, stage3_flat_col_capacity * 2);                            // Stage3 扁平列缓冲区容量。
    stage3_flat_failed_capacity = std::max(failed_capacity, stage3_flat_failed_capacity * 2);                   // 确定 Stage3 扁平化缓冲区要覆盖的失败 shot 容量。

    CUDA_CHECK(cudaMalloc(&d_flat_c_rows, sizeof(int) * (size_t)stage3_flat_row_capacity));
    CUDA_CHECK(cudaMalloc(&d_flat_c_cols, sizeof(int) * (size_t)stage3_flat_col_capacity));
    CUDA_CHECK(cudaMalloc(&d_flat_c_row_off, sizeof(int) * (size_t)(stage3_flat_cluster_capacity + 1)));
    CUDA_CHECK(cudaMalloc(&d_flat_c_col_off, sizeof(int) * (size_t)(stage3_flat_cluster_capacity + 1)));
    CUDA_CHECK(cudaMalloc(&d_flat_c_row_cnt, sizeof(int) * (size_t)stage3_flat_cluster_capacity));
    CUDA_CHECK(cudaMalloc(&d_flat_c_col_cnt, sizeof(int) * (size_t)stage3_flat_cluster_capacity));
    CUDA_CHECK(cudaMalloc(&d_flat_cluster_to_local, sizeof(int) * (size_t)stage3_flat_cluster_capacity));
    CUDA_CHECK(cudaMalloc(&d_flat_cluster_effs, sizeof(int) * (size_t)stage3_flat_cluster_capacity * k));
    CUDA_CHECK(cudaMalloc(&d_flat_cluster_status, sizeof(int) * (size_t)stage3_flat_cluster_capacity));
    CUDA_CHECK(cudaMalloc(&d_flat_final_effects_batch, sizeof(int) * (size_t)stage3_flat_failed_capacity * k));
}

struct Stage3DebugCandidate {
    int cluster = -1;                                                                                           // 维护 AC cluster 的编号、规模或归属关系。
    int weight = 0;                                                                                             // 初始化候选修正的错误列重量。
    double log_weight = -std::numeric_limits<double>::infinity();                                               // 初始化候选修正的对数权重，用来比较局部解优劣。
    unsigned int logical_bits = 0;                                                                              // 初始化候选错误列对应的 logical 翻转位。
    std::vector<int> columns;
};

static double debug_llr(float eps_in) {
    double eps = std::max(1e-10, std::min(1.0 - 1e-10, static_cast<double>(eps_in)));                           // 夹紧错误率，避免计算 LLR 时出现无穷大。
    return std::log((1.0 - eps) / eps);
}

static bool debug_packed_h_bit(const std::vector<unsigned int>& h_packed, int pitch, int row, int col) {
    return (h_packed[(size_t)row * pitch + (col >> 5)] & (1u << (col & 31))) != 0;                              // 从压缩 H 中读取指定行列是否为 1。
}

static unsigned int debug_logical_bits_for_col(const std::vector<int>& host_L, int n, int k, int col) {
    unsigned int bits = 0;                                                                                      // 初始化一列错误对应的 logical 翻转位集合。
    for (int l = 0; l < k; l++) {                                                                               // 遍历 logical。
        if (host_L[(size_t)l * n + col]) bits |= (1u << l);
    }
    return bits;
}

static bool debug_candidate_less(const Stage3DebugCandidate& a, const Stage3DebugCandidate& b) {
    if (a.log_weight != b.log_weight) return a.log_weight > b.log_weight;
    if (a.cluster != b.cluster) return a.cluster < b.cluster;
    if (a.weight != b.weight) return a.weight < b.weight;
    if (a.columns != b.columns) return a.columns < b.columns;
    return a.logical_bits < b.logical_bits;
}

static bool debug_posterior_col_less(float p_a, int col_a, float p_b, int col_b) {
    const float eps = 1e-6f;                                                                                    // 保存错误先验概率或由其计算出的稳定值。
    bool finite_a = std::isfinite(p_a);                                                                         // 判断第一个候选概率是否为有限值，保证排序稳定。
    bool finite_b = std::isfinite(p_b);                                                                         // 判断第二个候选概率是否为有限值，保证排序稳定。
    if (finite_a != finite_b) return finite_a;
    if (!finite_a && !finite_b) return col_a < col_b;
    if (p_a > p_b + eps) return true;
    if (p_a < p_b - eps) return false;
    return col_a < col_b;
}

static void append_json_int_array(std::ostringstream& oss, const std::vector<int>& values) {
    oss << "[";
    for (size_t i = 0; i < values.size(); i++) {
        if (i) oss << ",";
        oss << values[i];
    }
    oss << "]";
}

static void append_json_float_array(std::ostringstream& oss, const std::vector<float>& values) {
    oss << "[";
    for (size_t i = 0; i < values.size(); i++) {
        if (i) oss << ",";
        float v = values[i];                                                                                    // 取出一个候选权重，参与 top-k 排序或统计。
        if (!std::isfinite(v)) v = 0.0f;
        oss << std::setprecision(12) << v;
    }
    oss << "]";
}

static std::vector<Stage3DebugCandidate> collect_stage3_debug_candidates(
    const std::vector<unsigned int>& h_packed,
    const std::vector<int>& sigma,
    const std::vector<int>& row_pivot_cols_global,
    const std::vector<int>& host_L,
    const std::vector<float>& epsilon,
    const std::vector<int>& cluster_rows,
    const std::vector<int>& cluster_cols,
    const std::vector<int>& cluster_row_offsets,
    const std::vector<int>& cluster_col_offsets,
    const std::vector<int>& cluster_row_counts,
    const std::vector<int>& cluster_col_counts,
    int n,
    int k,
    int pitch,
    int top_count)
{
    std::vector<Stage3DebugCandidate> out;
    if (top_count <= 0) return out;

    int num_clusters = (int)cluster_row_counts.size();                                                          // 维护 AC cluster 的编号、规模或归属关系。
    for (int cid = 0; cid < num_clusters; cid++) {                                                              // 遍历 cluster。
        int row_count = cluster_row_counts[cid];                                                                // row_count 表示当前阶段实际参与处理的数量。
        int col_count = cluster_col_counts[cid];                                                                // col_count 表示当前阶段实际参与处理的数量。
        if (row_count <= 0 || col_count <= 0 || row_count > MAX_CLUSTER_ROWS || col_count > MAX_CLUSTER_COLS) {
            continue;
        }

        const int row_start = cluster_row_offsets[cid];                                                         // row_start 对应 syndrome 行索引或行集合。
        const int col_start = cluster_col_offsets[cid];                                                         // col_start 对应错误列索引或列集合。
        std::vector<int> rows(cluster_rows.begin() + row_start, cluster_rows.begin() + row_start + row_count);
        std::vector<int> cols(cluster_cols.begin() + col_start, cluster_cols.begin() + col_start + col_count);
        std::vector<int> pivot_cols(row_count, -1);
        std::vector<unsigned int> logical_bits(col_count, 0);
        std::vector<double> col_llr(col_count, 0.0);

        for (int c = 0; c < col_count; c++) {                                                                   // 遍历错误列。
            logical_bits[c] = debug_logical_bits_for_col(host_L, n, k, cols[c]);                                // 记录该错误列会翻转哪些 logical observable。
            col_llr[c] = debug_llr(epsilon[cols[c]]);                                                           // col_llr 对应错误列索引或列集合。
        }

        for (int r = 0; r < row_count; r++) {                                                                   // 遍历校验行。
            int global_pivot_col = row_pivot_cols_global[rows[r]];                                              // 维护 AC 消元中的 pivot 列状态，决定哪些错误列已被选作主元。
            for (int c = 0; c < col_count; c++) {                                                               // 遍历错误列。
                if (cols[c] == global_pivot_col) {
                    pivot_cols[r] = c;                                                                          // 维护 AC 消元中的 pivot 列状态，决定哪些错误列已被选作主元。
                    break;
                }
            }
            if (pivot_cols[r] < 0) continue;
            for (int rr = 0; rr < row_count; rr++) {                                                            // 遍历校验行。
                bool bit = debug_packed_h_bit(h_packed, pitch, rows[rr], cols[pivot_cols[r]]);                  // 检查局部 H 中某个候选主元位置是否满足单位阵结构。
                bool expected = (rr == r);                                                                      // 给出调试检查期望的单位阵取值。
                if (bit != expected) {
                    pivot_cols[r] = -1;                                                                         // 维护 AC 消元中的 pivot 列状态，决定哪些错误列已被选作主元。
                    break;
                }
            }
        }
        if (std::any_of(pivot_cols.begin(), pivot_cols.end(), [](int v) { return v < 0; })) {
            continue;
        }

        std::vector<int> non_pivots;
        for (int c = 0; c < col_count; c++) {                                                                   // 遍历错误列。
            bool is_pivot = false;                                                                              // 默认当前局部列不是 pivot 列。
            for (int r = 0; r < row_count; r++) {                                                               // 遍历校验行。
                if (pivot_cols[r] == c) {
                    is_pivot = true;                                                                            // 确认当前局部列已被选为 pivot。
                    break;
                }
            }
            if (!is_pivot) non_pivots.push_back(c);
        }

        auto add_candidate = [&](const std::vector<int>& local_non_pivot_cols) {
            std::vector<int> f(row_count, 0);
            for (int r = 0; r < row_count; r++) f[r] = sigma[rows[r]] & 1;                                      // 遍历校验行。

            double cost = 0.0;                                                                                  // 初始化候选修正代价，后面累加所选错误列的 LLR。
            unsigned int logical = 0;                                                                           // 初始化候选修正造成的 logical 翻转位。
            Stage3DebugCandidate cand;
            cand.cluster = cid;                                                                                 // 记录该调试候选来自哪个 cluster。
            cand.weight = (int)local_non_pivot_cols.size();                                                     // 记录该候选使用的非 pivot 错误列数量。
            for (int local_col : local_non_pivot_cols) {                                                        // 遍历错误列。
                cand.columns.push_back(cols[local_col]);
                cost += col_llr[local_col];                                                                     // 把当前错误列的 LLR 加入候选修正代价。
                logical ^= logical_bits[local_col];                                                             // 合并当前错误列对 logical observable 的翻转影响。
                for (int r = 0; r < row_count; r++) {                                                           // 遍历校验行。
                    if (debug_packed_h_bit(h_packed, pitch, rows[r], cols[local_col])) {
                        f[r] ^= 1;                                                                              // 更新局部右端项，表示当前候选列已解释一部分 syndrome。
                    }
                }
            }

            for (int r = 0; r < row_count; r++) {                                                               // 遍历校验行。
                if (f[r]) {
                    int pc = pivot_cols[r];                                                                     // 取出当前局部行对应的 pivot 列。
                    cost += col_llr[pc];                                                                        // 把当前错误列的 LLR 加入候选修正代价。
                    logical ^= logical_bits[pc];                                                                // 合并当前错误列对 logical observable 的翻转影响。
                }
            }
            cand.logical_bits = logical;                                                                        // 保存该候选修正最终造成的 logical 翻转位。
            cand.log_weight = -cost;                                                                            // 初始化候选修正的对数权重，用来比较局部解优劣。
            if (!std::isfinite(cand.log_weight)) cand.log_weight = -std::numeric_limits<double>::infinity();
            out.push_back(cand);
        };

        add_candidate({});
        for (int c : non_pivots) {
            add_candidate({c});
        }
        for (size_t i = 0; i < non_pivots.size(); i++) {
            for (size_t j = i + 1; j < non_pivots.size(); j++) {
                add_candidate({non_pivots[i], non_pivots[j]});
            }
        }
    }

    std::sort(out.begin(), out.end(), debug_candidate_less);
    if ((int)out.size() > top_count) out.resize(top_count);
    return out;
}

std::string ACCudaBackend::decode_one_debug_json(const int* syndrome, int bp_top_count, int stage3_top_count) {  // 单 shot 调试接口：导出 BP 后验、Stage1/2 轨迹和 Stage3 候选。
    if (syndrome == nullptr) {
        throw std::runtime_error("decode_one_debug_json received null syndrome pointer.");                      // 单 shot 调试接口：导出 BP 后验、Stage1/2 轨迹和 Stage3 候选。
    }
    bp_top_count = std::max(0, std::min(bp_top_count, n));                                                      // bp_top_count 表示当前阶段实际参与处理的数量。
    stage3_top_count = std::max(0, stage3_top_count);                                                           // stage3_top_count 表示当前阶段实际参与处理的数量。

    CUDA_CHECK(cudaMemcpy(d_sigma, syndrome, sizeof(int) * (size_t)m, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_H_packed, d_H_packed_MASTER, sizeof(unsigned int) * (size_t)m * pitch, cudaMemcpyDeviceToDevice));

    bp_megakernel_fused<<<1, 1024>>>(
        d_sp_row_ptr, d_sp_col_idx, d_sp_col_ptr, d_sp_row_idx,
        d_sigma, d_epsilon, d_var_msgs, d_check_msgs, d_prior_llr, d_p,
        d_hard_decision, d_csc_to_csr, d_csr_to_csc,
        m, n, bp_iterations, d_actual_iters, d_converged);                                                      // 记录 BP 实际使用的迭代轮数。
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    int h_converged = 0;                                                                                        // BP 是否已解释 syndrome。
    int h_actual_iters = 0;                                                                                     // 记录 BP 实际使用的迭代轮数。
    std::vector<int> h_hard(n, 0);
    std::vector<float> h_p(n, 0.0f);
    CUDA_CHECK(cudaMemcpy(&h_converged, d_converged, sizeof(int), cudaMemcpyDeviceToHost));                     // BP 是否已解释 syndrome。
    CUDA_CHECK(cudaMemcpy(&h_actual_iters, d_actual_iters, sizeof(int), cudaMemcpyDeviceToHost));               // 记录 BP 实际使用的迭代轮数。
    CUDA_CHECK(cudaMemcpy(h_hard.data(), d_hard_decision, sizeof(int) * (size_t)n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_p.data(), d_p, sizeof(float) * (size_t)n, cudaMemcpyDeviceToHost));

    std::vector<int> final_effects(k, 0);
    std::vector<int> bp_top_cols(n);
    for (int c = 0; c < n; c++) bp_top_cols[c] = c;                                                             // 遍历错误列。
    std::sort(bp_top_cols.begin(), bp_top_cols.end(), [&](int a, int b) {
        return debug_posterior_col_less(h_p[a], a, h_p[b], b);
    });
    if ((int)bp_top_cols.size() > bp_top_count) bp_top_cols.resize(bp_top_count);

    std::vector<int> stage1_rows;
    std::vector<int> stage1_cols;
    std::vector<int> stage2_types;
    std::vector<int> stage2_rows;
    std::vector<int> stage2_cols;
    std::vector<int> h_cluster_id(n, -1);
    std::vector<int> h_row_pivot_cols(m, -1);
    std::vector<int> cluster_rows;
    std::vector<int> cluster_cols;
    std::vector<int> cluster_row_offsets;
    std::vector<int> cluster_col_offsets;
    std::vector<int> cluster_row_counts;
    std::vector<int> cluster_col_counts;
    std::vector<int> cluster_effects;
    std::vector<int> cluster_status;
    std::vector<Stage3DebugCandidate> stage3_candidates;

    if (h_converged) {                                                                                          // BP 是否已解释 syndrome。
        for (int l = 0; l < k; l++) {                                                                           // 遍历 logical。
            int effect = 0;                                                                                     // 当前 logical 的二元翻转值。
            for (int c = 0; c < n; c++) {                                                                       // 遍历错误列。
                if (host_L[(size_t)l * n + c] && h_hard[c]) effect ^= 1;
            }
            final_effects[l] = effect;                                                                          // 写入第 l 个 logical observable 的最终翻转预测。
        }
    } else {
        CUDA_CHECK(cudaMemset(d_pivot_rows, 0, sizeof(int) * (size_t)m));
        CUDA_CHECK(cudaMemset(d_pivot_cols, 0, sizeof(int) * (size_t)n));
        CUDA_CHECK(cudaMemset(d_row_pivot_cols, 0xFF, sizeof(int) * (size_t)m));
        CUDA_CHECK(cudaMemset(d_affected_rows, 0, sizeof(int) * (size_t)m));
        CUDA_CHECK(cudaMemset(d_cluster_columns, 0, sizeof(int) * (size_t)n));
        CUDA_CHECK(cudaMemset(d_cluster_id, 0xFF, sizeof(int) * (size_t)n));
        CUDA_CHECK(cudaMemset(d_row_cluster_association, 0xFF, sizeof(int) * (size_t)m));
        CUDA_CHECK(cudaMemset(d_pivot_cols_packed, 0, sizeof(unsigned int) * (size_t)pitch));
        CUDA_CHECK(cudaMemset(d_cluster_cols_packed, 0, sizeof(unsigned int) * (size_t)pitch));
        int zero = 0;                                                                                           // 准备一个清零值，用来重置 GPU 侧计数器或状态。
        CUDA_CHECK(cudaMemcpy(d_next_cluster_id, &zero, sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_num_pivots, &zero, sizeof(int), cudaMemcpyHostToDevice));

        int* d_s1_rows = nullptr;                                                                               // d_s1_rows 对应 syndrome 行索引或行集合。
        int* d_s1_cols = nullptr;                                                                               // d_s1_cols 对应错误列索引或列集合。
        int* d_s1_count = nullptr;                                                                              // d_s1_count 表示当前阶段实际参与处理的数量。
        int* d_s2_types = nullptr;                                                                              // Stage2 调试输出的扩展类型数组初始为空。
        int* d_s2_rows = nullptr;                                                                               // d_s2_rows 对应 syndrome 行索引或行集合。
        int* d_s2_cols = nullptr;                                                                               // d_s2_cols 对应错误列索引或列集合。
        int* d_s2_count = nullptr;                                                                              // d_s2_count 表示当前阶段实际参与处理的数量。
        CUDA_CHECK(cudaMalloc(&d_s1_rows, sizeof(int) * (size_t)m));
        CUDA_CHECK(cudaMalloc(&d_s1_cols, sizeof(int) * (size_t)m));
        CUDA_CHECK(cudaMalloc(&d_s1_count, sizeof(int)));
        int stage2_capacity = std::max(1, std::min(stage2_K, n));                                               // Stage2 最多保留的扩展候选列数。
        CUDA_CHECK(cudaMalloc(&d_s2_types, sizeof(int) * (size_t)stage2_capacity));
        CUDA_CHECK(cudaMalloc(&d_s2_rows, sizeof(int) * (size_t)stage2_capacity));
        CUDA_CHECK(cudaMalloc(&d_s2_cols, sizeof(int) * (size_t)stage2_capacity));
        CUDA_CHECK(cudaMalloc(&d_s2_count, sizeof(int)));

        stage1_debug_megakernel_packed<<<1, 1024>>>(
            d_H_packed, d_sigma, d_pivot_rows, d_pivot_cols, d_row_pivot_cols, d_affected_rows,
            d_cluster_columns, d_cluster_id, d_row_cluster_association, d_next_cluster_id,
            d_pivot_cols_packed, d_p, m, n, pitch, d_num_pivots,
            d_s1_rows, d_s1_cols, d_s1_count, m);
        CUDA_CHECK(cudaGetLastError());

        int K_val = std::min(stage2_K, n);                                                                      // 本轮 Stage2 实际使用的候选列上限 K。
        size_t stage2_shared_bytes = stage2_topk_shared_bytes(K_val);
        stage2_debug_megakernel_packed<<<1, 256, stage2_shared_bytes>>>(
            d_H_packed, d_sigma, d_pivot_rows, d_pivot_cols, d_row_pivot_cols, d_affected_rows,
            d_cluster_columns, d_cluster_id, d_row_cluster_association, d_next_cluster_id,
            d_pivot_cols_packed, d_cluster_cols_packed, d_p, m, n, pitch, K_val,
            d_s2_types, d_s2_rows, d_s2_cols, d_s2_count, stage2_capacity);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        int s1_count = 0;                                                                                       // s1_count 表示当前阶段实际参与处理的数量。
        int s2_count = 0;                                                                                       // s2_count 表示当前阶段实际参与处理的数量。
        CUDA_CHECK(cudaMemcpy(&s1_count, d_s1_count, sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&s2_count, d_s2_count, sizeof(int), cudaMemcpyDeviceToHost));
        s1_count = std::max(0, std::min(s1_count, m));                                                          // s1_count 表示当前阶段实际参与处理的数量。
        s2_count = std::max(0, std::min(s2_count, stage2_capacity));                                            // s2_count 表示当前阶段实际参与处理的数量。
        stage1_rows.resize(s1_count);
        stage1_cols.resize(s1_count);
        stage2_types.resize(s2_count);
        stage2_rows.resize(s2_count);
        stage2_cols.resize(s2_count);
        if (s1_count > 0) {
            CUDA_CHECK(cudaMemcpy(stage1_rows.data(), d_s1_rows, sizeof(int) * (size_t)s1_count, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(stage1_cols.data(), d_s1_cols, sizeof(int) * (size_t)s1_count, cudaMemcpyDeviceToHost));
        }
        if (s2_count > 0) {
            CUDA_CHECK(cudaMemcpy(stage2_types.data(), d_s2_types, sizeof(int) * (size_t)s2_count, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(stage2_rows.data(), d_s2_rows, sizeof(int) * (size_t)s2_count, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(stage2_cols.data(), d_s2_cols, sizeof(int) * (size_t)s2_count, cudaMemcpyDeviceToHost));
        }
        cudaFree(d_s1_rows);
        cudaFree(d_s1_cols);
        cudaFree(d_s1_count);
        cudaFree(d_s2_types);
        cudaFree(d_s2_rows);
        cudaFree(d_s2_cols);
        cudaFree(d_s2_count);

        int raw_num_clusters = 0;                                                                               // 维护 AC cluster 的编号、规模或归属关系。
        CUDA_CHECK(cudaMemcpy(&raw_num_clusters, d_next_cluster_id, sizeof(int), cudaMemcpyDeviceToHost));      // 取回当前失败 shot 的原始 cluster 数。
        CUDA_CHECK(cudaMemcpy(h_cluster_id.data(), d_cluster_id, sizeof(int) * (size_t)n, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_row_pivot_cols.data(), d_row_pivot_cols, sizeof(int) * (size_t)m, cudaMemcpyDeviceToHost));
        collect_cluster_info(d_cluster_id, d_row_cluster_association, m, n, raw_num_clusters,                   // 从 row/column cluster 标号整理出 Stage3 需要的紧凑列表。
                             cluster_rows, cluster_cols, cluster_row_offsets, cluster_col_offsets,
                             cluster_row_counts, cluster_col_counts, *mem_manager);

        int actual_num_clusters = (int)cluster_row_counts.size();                                               // 维护 AC cluster 的编号、规模或归属关系。
        if (actual_num_clusters > 0) {
            CUDA_CHECK(cudaMemcpy(d_c_rows, cluster_rows.data(), sizeof(int) * cluster_rows.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_c_cols, cluster_cols.data(), sizeof(int) * cluster_cols.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_c_row_off, cluster_row_offsets.data(), sizeof(int) * cluster_row_offsets.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_c_col_off, cluster_col_offsets.data(), sizeof(int) * cluster_col_offsets.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_c_row_cnt, cluster_row_counts.data(), sizeof(int) * cluster_row_counts.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_c_col_cnt, cluster_col_counts.data(), sizeof(int) * cluster_col_counts.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_cluster_effs, 0, sizeof(int) * (size_t)actual_num_clusters * k));
            CUDA_CHECK(cudaMemset(d_cluster_status, 0, sizeof(int) * (size_t)actual_num_clusters));

            size_t shared_mem_size =                                                                            // 计算 Stage3 kernel 需要的共享内存大小。
                (MAX_CLUSTER_COLS * PITCH_WORDS * sizeof(unsigned int)) +
                (MAX_CLUSTER_ROWS * sizeof(int)) * 2 +
                (MAX_CLUSTER_COLS * sizeof(int)) +
                (MAX_CLUSTER_COLS * sizeof(float)) +
                (MAX_CLUSTER_COLS * sizeof(unsigned int)) +
                (MAX_K * sizeof(float)) * 2;

            stage3_analyze_clusters_kernel<<<actual_num_clusters, 64, shared_mem_size>>>(
                d_H_packed, d_sigma, d_row_pivot_cols, d_L, d_epsilon,
                d_c_rows, d_c_cols, d_c_row_off, d_c_col_off,
                d_c_row_cnt, d_c_col_cnt,
                m, n, k, pitch, actual_num_clusters, d_cluster_effs, d_cluster_status);
            CUDA_CHECK(cudaGetLastError());

            stage3_merge_cluster_effects_kernel<<<1, 256>>>(d_cluster_effs, actual_num_clusters, k, d_final_effects);  // 把 cluster logical effect 异或合并成 shot 预测。
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(final_effects.data(), d_final_effects, sizeof(int) * (size_t)k, cudaMemcpyDeviceToHost));
            cluster_effects.resize((size_t)actual_num_clusters * k);
            cluster_status.resize(actual_num_clusters);
            CUDA_CHECK(cudaMemcpy(cluster_effects.data(), d_cluster_effs, sizeof(int) * (size_t)actual_num_clusters * k, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cluster_status.data(), d_cluster_status, sizeof(int) * (size_t)actual_num_clusters, cudaMemcpyDeviceToHost));

            std::vector<unsigned int> h_packed((size_t)m * pitch);
            std::vector<int> h_sigma(m);
            CUDA_CHECK(cudaMemcpy(h_packed.data(), d_H_packed, sizeof(unsigned int) * (size_t)m * pitch, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_sigma.data(), d_sigma, sizeof(int) * (size_t)m, cudaMemcpyDeviceToHost));
            stage3_candidates = collect_stage3_debug_candidates(                                                // 收集 Stage3 调试候选，便于输出局部求解轨迹。
                h_packed, h_sigma, h_row_pivot_cols, host_L, host_epsilon,
                cluster_rows, cluster_cols, cluster_row_offsets, cluster_col_offsets,
                cluster_row_counts, cluster_col_counts, n, k, pitch, stage3_top_count);
        } else {
            for (int l = 0; l < k; l++) {                                                                       // 遍历 logical。
                float w = 0.0f;                                                                                 // 初始化当前 logical 的投票权重或翻转累积量。
                for (int c = 0; c < n; c++) {                                                                   // 遍历错误列。
                    if (host_L[(size_t)l * n + c] == 1) w += (2.0f * h_p[c] - 1.0f);
                }
                final_effects[l] = (w > 0.0f) ? 1 : 0;                                                          // 写入第 l 个 logical observable 的最终翻转预测。
            }
        }
    }

    std::ostringstream oss;
    oss << "{";
    oss << "\"m\":" << m << ",\"n\":" << n << ",\"k\":" << k;
    oss << ",\"bp_converged\":" << h_converged;                                                                 // BP 是否已解释 syndrome。
    oss << ",\"bp_actual_iters\":" << h_actual_iters;                                                           // 记录 BP 实际使用的迭代轮数。
    oss << ",\"bp_hard_decision\":";
    append_json_int_array(oss, h_hard);
    oss << ",\"bp_posterior_top_columns\":[";
    for (size_t i = 0; i < bp_top_cols.size(); i++) {                                                           // 遍历错误列。
        if (i) oss << ",";
        int c = bp_top_cols[i];                                                                                 // 取出一个 BP 后验概率最高的错误列用于调试展示。
        oss << "{\"col\":" << c << ",\"p\":" << std::setprecision(12) << h_p[c] << "}";
    }
    oss << "]";
    oss << ",\"bp_posterior\":";
    append_json_float_array(oss, h_p);
    oss << ",\"stage1_pivots\":[";
    for (size_t i = 0; i < stage1_rows.size(); i++) {                                                           // 遍历校验行。
        if (i) oss << ",";
        oss << "{\"row\":" << stage1_rows[i] << ",\"col\":" << stage1_cols[i] << "}";
    }
    oss << "]";
    oss << ",\"stage2_added_columns\":[";
    for (size_t i = 0; i < stage2_cols.size(); i++) {                                                           // 遍历错误列。
        if (i) oss << ",";
        oss << "{\"type\":" << stage2_types[i] << ",\"row\":" << stage2_rows[i] << ",\"col\":" << stage2_cols[i] << "}";
    }
    oss << "]";
    oss << ",\"cluster_id_per_column\":";
    append_json_int_array(oss, h_cluster_id);
    oss << ",\"row_pivot_col_per_row\":";
    append_json_int_array(oss, h_row_pivot_cols);
    oss << ",\"cluster_counts\":[";
    for (size_t i = 0; i < cluster_row_counts.size(); i++) {                                                    // 遍历校验行。
        if (i) oss << ",";
        oss << "{\"rows\":" << cluster_row_counts[i] << ",\"cols\":" << cluster_col_counts[i] << "}";
    }
    oss << "]";
    oss << ",\"cluster_status\":";
    append_json_int_array(oss, cluster_status);
    oss << ",\"cluster_logical_effects\":";
    append_json_int_array(oss, cluster_effects);
    oss << ",\"stage3_candidate_top\":[";
    for (size_t i = 0; i < stage3_candidates.size(); i++) {
        if (i) oss << ",";
        const Stage3DebugCandidate& cand = stage3_candidates[i];                                                // 取出一个 Stage3 调试候选写入 JSON。
        oss << "{\"cluster\":" << cand.cluster
            << ",\"weight\":" << cand.weight
            << ",\"log_weight\":" << std::setprecision(12) << cand.log_weight
            << ",\"logical_bits\":" << cand.logical_bits
            << ",\"columns\":";
        append_json_int_array(oss, cand.columns);
        oss << "}";
    }
    oss << "]";
    oss << ",\"final_logical_effect\":";
    append_json_int_array(oss, final_effects);
    oss << "}";
    return oss.str();
}

void ACCudaBackend::decode_batch(int num_shots, const int* flat_syndromes, int* flat_predictions, int* bp_status) {  // 批量解码主入口：BP 收敛直接输出，失败则进入 AC。
    if (num_shots <= 0) return;
    last_stats = ACDecodeStats{};                                                                               // 保存阶段耗时或规模统计，供 Python benchmark 读取。

    const int configured_bp_batch = get_env_int_or_default("AC_BP_BATCH_SIZE", 64);                             // 读取 BP batch 大小配置。
    const int bp_batch_size = std::max(1, std::min(configured_bp_batch, num_shots));                            // 确定本次实际使用的 BP batch 大小。
    const int configured_ac_batch = get_env_int_or_default("AC_FAILED_MICROBATCH_SIZE", 64);                    // 读取 AC 失败样本小批次大小配置。
    const int ac_microbatch_size = std::max(1, configured_ac_batch);                                            // 确定 AC 阶段每个小批次处理多少失败 shot。

    ensure_batch_capacity(bp_batch_size);                                                                       // 按当前 batch size 扩容 BP 缓冲区。
    ensure_ac_batch_capacity(ac_microbatch_size);                                                               // 按失败 shot 小批次扩容 AC 缓冲区。

    std::vector<int> h_converged(bp_batch_size);                                                                // BP 是否已解释 syndrome。
    std::vector<int> h_predictions((size_t)bp_batch_size * k);
    std::vector<int> h_failed_indices(bp_batch_size);

    for (int base = 0; base < num_shots; base += bp_batch_size) {
        int cur_batch = std::min(bp_batch_size, num_shots - base);                                              // 计算当前循环实际要送入 BP 的 shot 数。

        CUDA_CHECK(cudaMemcpy(d_sigma_batch, flat_syndromes + (size_t)base * m,
                              sizeof(int) * (size_t)cur_batch * m, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_predictions_batch, 0, sizeof(int) * (size_t)cur_batch * k));

        cudaEvent_t ev_bp_start, ev_bp_end, ev_project_end, ev_compact_end;
        create_cuda_event_pair(&ev_bp_start, &ev_bp_end);
        create_cuda_event_pair(&ev_project_end, &ev_compact_end);

        CUDA_CHECK(cudaEventRecord(ev_bp_start));
        bp_batch_megakernel_fused<<<cur_batch, 1024>>>(                                                         // 批量 BP kernel；一个 block 解一个 shot。
            d_sp_row_ptr, d_sp_col_idx, d_sp_col_ptr, d_sp_row_idx,
            d_sigma_batch, d_epsilon,
            d_var_msgs_batch, d_check_msgs_batch, d_prior_llr_batch, d_p_batch,
            d_hard_decision_batch, d_csc_to_csr, d_csr_to_csc,
            m, n, num_edges, bp_iterations, d_actual_iters_batch, d_converged_batch);                           // 记录 BP 实际使用的迭代轮数。
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_bp_end));

        int project_threads = 256;                                                                              // 设置 logical 投影 kernel 的线程数。
        int project_blocks = (cur_batch * k + project_threads - 1) / project_threads;                           // 根据当前 batch 和 logical 数计算投影 kernel 网格大小。
        project_bp_converged_kernel<<<project_blocks, project_threads>>>(                                       // BP 收敛 shot 直接用 L 投影成 logical 预测。
            d_hard_decision_batch, d_L, d_converged_batch, d_predictions_batch,                                 // BP 是否已解释 syndrome。
            cur_batch, n, k);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_project_end));

        CUDA_CHECK(cudaMemset(d_num_failed, 0, sizeof(int)));
        int compact_threads = 256;                                                                              // 设置筛选 BP 失败 shot kernel 的线程数。
        int compact_blocks = (cur_batch + compact_threads - 1) / compact_threads;                               // 根据当前 batch 计算失败 shot 筛选 kernel 网格大小。
        compact_failed_shots_kernel<<<compact_blocks, compact_threads>>>(                                       // 筛出 BP 未收敛 shot，形成 AC 输入列表。
            d_converged_batch, d_failed_indices, d_num_failed, cur_batch);                                      // BP 是否已解释 syndrome。
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_compact_end));

        int h_num_failed = 0;                                                                                   // 记录 BP 失败 shot 数量，决定 AC 阶段需要处理多少样本。
        CUDA_CHECK(cudaMemcpy(&h_num_failed, d_num_failed, sizeof(int), cudaMemcpyDeviceToHost));               // 取回 BP 失败 shot 数量。
        last_stats.seconds_bp += cuda_event_elapsed_seconds(ev_bp_start, ev_bp_end);                            // 维护当前 BP-AC 阶段的调度或调试信息。
        last_stats.seconds_bp_projection += cuda_event_elapsed_seconds(ev_bp_end, ev_project_end);              // 维护当前 BP-AC 阶段的调度或调试信息。
        last_stats.seconds_compact += cuda_event_elapsed_seconds(ev_project_end, ev_compact_end);               // 维护当前 BP-AC 阶段的调度或调试信息。
        destroy_cuda_event_pair(ev_bp_start, ev_bp_end);
        destroy_cuda_event_pair(ev_project_end, ev_compact_end);
        if (h_num_failed < 0 || h_num_failed > cur_batch) {
            throw std::runtime_error("Invalid number of BP-failed shots after compaction.");
        }

        CUDA_CHECK(cudaMemcpy(h_converged.data(), d_converged_batch,                                            // 取回 BP 收敛状态数组。
                              sizeof(int) * cur_batch, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_predictions.data(), d_predictions_batch,                                        // 取回 BP 直接投影结果。
                              sizeof(int) * (size_t)cur_batch * k, cudaMemcpyDeviceToHost));
        if (h_num_failed > 0) {
            CUDA_CHECK(cudaMemcpy(h_failed_indices.data(), d_failed_indices,                                    // 取回 BP 失败 shot 编号。
                                  sizeof(int) * h_num_failed, cudaMemcpyDeviceToHost));
        }

        for (int local = 0; local < cur_batch; local++) {
            int shot = base + local;                                                                            // 换算当前小批次 shot 在整批输入中的全局编号。
            bp_status[shot] = h_converged[local];                                                               // BP 是否已解释 syndrome。
            std::copy(h_predictions.begin() + (size_t)local * k,
                      h_predictions.begin() + (size_t)(local + 1) * k,
                      flat_predictions + (size_t)shot * k);
        }

        int K_val = std::min(stage2_K, n);                                                                      // 本轮 Stage2 实际使用的候选列上限 K。
        last_stats.resolved_stage2_K = K_val;                                                                   // 维护当前 BP-AC 阶段的调度或调试信息。
        for (int failed_offset = 0; failed_offset < h_num_failed; failed_offset += ac_microbatch_size) {
            int cur_failed = std::min(ac_microbatch_size, h_num_failed - failed_offset);                        // 记录 BP 失败 shot 数量，决定 AC 阶段需要处理多少样本。
            last_stats.num_ac_microbatches += 1;                                                                // 维护当前 BP-AC 阶段的调度或调试信息。

            cudaEvent_t ev_ac_start, ev_ac_init_end, ev_stage1_end, ev_stage2_end;
            create_cuda_event_pair(&ev_ac_start, &ev_ac_init_end);
            create_cuda_event_pair(&ev_stage1_end, &ev_stage2_end);

            CUDA_CHECK(cudaEventRecord(ev_ac_start));
            init_ac_failed_batch_kernel<<<cur_failed, 256>>>(                                                   // 初始化 AC 工作区：复制 H/syndrome，清空 pivot 和 cluster 状态。
                d_H_packed_MASTER, d_sigma_batch, d_failed_indices,
                d_ac_H_packed_batch, d_ac_sigma_batch,
                d_ac_pivot_rows_batch, d_ac_pivot_cols_batch, d_ac_row_pivot_cols_batch, d_ac_affected_rows_batch,
                d_ac_cluster_columns_batch, d_ac_cluster_id_batch, d_ac_row_cluster_association_batch,
                d_ac_next_cluster_id_batch, d_ac_num_pivots_batch,
                d_ac_pivot_cols_packed_batch, d_ac_cluster_cols_packed_batch,
                m, n, pitch, failed_offset);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(ev_ac_init_end));

            stage1_batch_megakernel_packed<<<cur_failed, 1024>>>(                                               // 运行 AC Stage1。
                d_ac_H_packed_batch, d_ac_sigma_batch,
                d_ac_pivot_rows_batch, d_ac_pivot_cols_batch, d_ac_row_pivot_cols_batch, d_ac_affected_rows_batch,
                d_ac_cluster_columns_batch, d_ac_cluster_id_batch, d_ac_row_cluster_association_batch,
                d_ac_next_cluster_id_batch, d_ac_pivot_cols_packed_batch,
                d_p_batch, d_failed_indices, m, n, pitch, failed_offset, d_ac_num_pivots_batch);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(ev_stage1_end));

            size_t stage2_shared_bytes = stage2_topk_shared_bytes(K_val);
            stage2_batch_megakernel_packed<<<cur_failed, 256, stage2_shared_bytes>>>(                           // 运行 AC Stage2。
                d_ac_H_packed_batch, d_ac_sigma_batch,
                d_ac_pivot_rows_batch, d_ac_pivot_cols_batch, d_ac_row_pivot_cols_batch, d_ac_affected_rows_batch,
                d_ac_cluster_columns_batch, d_ac_cluster_id_batch, d_ac_row_cluster_association_batch,
                d_ac_next_cluster_id_batch, d_ac_pivot_cols_packed_batch, d_ac_cluster_cols_packed_batch,
                d_p_batch, d_failed_indices, m, n, pitch, failed_offset, K_val);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(ev_stage2_end));
            CUDA_CHECK(cudaEventSynchronize(ev_stage2_end));
            last_stats.seconds_ac_init += cuda_event_elapsed_seconds(ev_ac_start, ev_ac_init_end);              // 维护当前 BP-AC 阶段的调度或调试信息。
            last_stats.seconds_stage1_batch += cuda_event_elapsed_seconds(ev_ac_init_end, ev_stage1_end);       // 维护当前 BP-AC 阶段的调度或调试信息。
            last_stats.seconds_stage2_batch += cuda_event_elapsed_seconds(ev_stage1_end, ev_stage2_end);        // 维护当前 BP-AC 阶段的调度或调试信息。
            destroy_cuda_event_pair(ev_ac_start, ev_ac_init_end);
            destroy_cuda_event_pair(ev_stage1_end, ev_stage2_end);

            std::vector<int> flat_rows;
            std::vector<int> flat_cols;
            std::vector<int> flat_row_off;
            std::vector<int> flat_col_off;
            std::vector<int> flat_row_cnt;
            std::vector<int> flat_col_cnt;
            std::vector<int> flat_cluster_to_local;
            std::vector<char> local_has_clusters(cur_failed, 0);

            flat_row_off.reserve(1024);
            flat_col_off.reserve(1024);
            flat_row_cnt.reserve(1024);
            flat_col_cnt.reserve(1024);
            flat_cluster_to_local.reserve(1024);
            flat_row_off.push_back(0);
            flat_col_off.push_back(0);

            for (int local_failed = 0; local_failed < cur_failed; local_failed++) {
                int shot_local = h_failed_indices[failed_offset + local_failed];                                // 失败 shot 在 BP batch 中的原编号。
                int shot = base + shot_local;                                                                   // 换算当前小批次 shot 在整批输入中的全局编号。
                int* current_prediction_ptr = flat_predictions + (size_t)shot * k;                              // 定位当前 shot 的 logical 预测写入位置。

                int* cluster_id_work = d_ac_cluster_id_batch + (size_t)local_failed * n;                        // 维护 AC cluster 的编号、规模或归属关系。
                int* row_cluster_work = d_ac_row_cluster_association_batch + (size_t)local_failed * m;          // 维护 cluster 的校验行集合，决定 Stage3 局部方程组的行。

                int raw_num_clusters = 0;                                                                       // 维护 AC cluster 的编号、规模或归属关系。
                CUDA_CHECK(cudaMemcpy(&raw_num_clusters, d_ac_next_cluster_id_batch + local_failed,             // 取回当前失败 shot 的原始 cluster 数。
                                      sizeof(int), cudaMemcpyDeviceToHost));

                std::vector<int> c_rows, c_cols, c_row_off, c_col_off, c_row_cnt, c_col_cnt;
                auto collect_t0 = std::chrono::steady_clock::now();                                             // collect_t0 对应错误列索引或列集合。
                collect_cluster_info(cluster_id_work, row_cluster_work, m, n, raw_num_clusters,                 // 从 row/column cluster 标号整理出 Stage3 需要的紧凑列表。
                                     c_rows, c_cols, c_row_off, c_col_off, c_row_cnt, c_col_cnt, *mem_manager);
                last_stats.seconds_cluster_collect += elapsed_seconds_since(collect_t0);                        // 维护当前 BP-AC 阶段的调度或调试信息。

                int actual_num_clusters = (int)c_row_cnt.size();                                                // 维护 AC cluster 的编号、规模或归属关系。
                last_stats.total_clusters += actual_num_clusters;                                               // 维护当前 BP-AC 阶段的调度或调试信息。
                last_stats.max_clusters_per_failed_shot = std::max(last_stats.max_clusters_per_failed_shot, actual_num_clusters); // 维护当前 BP-AC 阶段的调度或调试信息。
                for (int ci = 0; ci < actual_num_clusters; ci++) {                                              // 遍历 cluster。
                    int rc = c_row_cnt[ci];                                                                     // 读取当前 cluster 的校验行数量。
                    int cc = c_col_cnt[ci];                                                                     // 读取当前 cluster 的错误列数量。
                    last_stats.total_cluster_rows += rc;                                                        // 保存当前 cluster 关联的 syndrome 行集合。
                    last_stats.total_cluster_cols += cc;                                                        // 保存当前 cluster 关联的错误列集合。
                    last_stats.max_cluster_rows = std::max(last_stats.max_cluster_rows, rc);                    // 保存当前 cluster 关联的 syndrome 行集合。
                    last_stats.max_cluster_cols = std::max(last_stats.max_cluster_cols, cc);                    // 保存当前 cluster 关联的错误列集合。
                }

                if (actual_num_clusters > 0) {
                    local_has_clusters[local_failed] = 1;                                                       // 维护 AC cluster 的编号、规模或归属关系。
                    for (int ci = 0; ci < actual_num_clusters; ci++) {                                          // 遍历 cluster。
                        int row_begin = c_row_off[ci];                                                          // row_begin 对应 syndrome 行索引或行集合。
                        int row_end = c_row_off[ci + 1];                                                        // row_end 对应 syndrome 行索引或行集合。
                        int col_begin = c_col_off[ci];                                                          // col_begin 对应错误列索引或列集合。
                        int col_end = c_col_off[ci + 1];                                                        // col_end 对应错误列索引或列集合。

                        flat_row_cnt.push_back(c_row_cnt[ci]);
                        flat_col_cnt.push_back(c_col_cnt[ci]);
                        flat_cluster_to_local.push_back(local_failed);
                        flat_rows.insert(flat_rows.end(), c_rows.begin() + row_begin, c_rows.begin() + row_end);
                        flat_cols.insert(flat_cols.end(), c_cols.begin() + col_begin, c_cols.begin() + col_end);
                        flat_row_off.push_back((int)flat_rows.size());
                        flat_col_off.push_back((int)flat_cols.size());
                    }
                } else {
                    last_stats.num_zero_cluster_failed_shots += 1;                                              // 维护当前 BP-AC 阶段的调度或调试信息。
                    auto zero_fallback_t0 = std::chrono::steady_clock::now();                                   // 记录 zero-cluster fallback 阶段起始时间。
                    std::vector<float> post_h(n);
                    CUDA_CHECK(cudaMemcpy(post_h.data(), d_p_batch + (size_t)shot_local * n,
                                          n * sizeof(float), cudaMemcpyDeviceToHost));
                    for (int l = 0; l < k; l++) {                                                               // 遍历 logical。
                        float w = 0.0f;                                                                         // 初始化当前 logical 的投票权重或翻转累积量。
                        for (int c = 0; c < n; c++) {                                                           // 遍历错误列。
                            if (host_L[l * n + c] == 1) w += (2.0f * post_h[c] - 1.0f);
                        }
                        current_prediction_ptr[l] = (w > 0.0f) ? 1 : 0;                                         // 保存 logical observable 预测输出缓冲区。
                    }
                    last_stats.seconds_zero_cluster_fallback += elapsed_seconds_since(zero_fallback_t0);        // 维护当前 BP-AC 阶段的调度或调试信息。
                }
            }

            int total_flat_clusters = (int)flat_cluster_to_local.size();                                        // 维护 AC cluster 的编号、规模或归属关系。
            if (total_flat_clusters > 0) {
                last_stats.num_stage3_flat_launches += 1;                                                       // 维护当前 BP-AC 阶段的调度或调试信息。
                last_stats.max_flat_clusters_per_stage3_launch = std::max(last_stats.max_flat_clusters_per_stage3_launch, total_flat_clusters); // 维护当前 BP-AC 阶段的调度或调试信息。
                ensure_stage3_flat_capacity(total_flat_clusters, (int)flat_rows.size(), (int)flat_cols.size(), cur_failed);  // 按 cluster 总行列数扩容 Stage3 扁平缓存。

                auto stage3_t0 = std::chrono::steady_clock::now();                                              // 记录 Stage3 批量求解阶段起始时间。
                CUDA_CHECK(cudaMemcpyAsync(d_flat_c_rows, flat_rows.data(), flat_rows.size() * sizeof(int), cudaMemcpyHostToDevice));  // 上传 Stage3 cluster 行列表。
                CUDA_CHECK(cudaMemcpyAsync(d_flat_c_cols, flat_cols.data(), flat_cols.size() * sizeof(int), cudaMemcpyHostToDevice));  // 上传 Stage3 cluster 列列表。
                CUDA_CHECK(cudaMemcpyAsync(d_flat_c_row_off, flat_row_off.data(), flat_row_off.size() * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpyAsync(d_flat_c_col_off, flat_col_off.data(), flat_col_off.size() * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpyAsync(d_flat_c_row_cnt, flat_row_cnt.data(), flat_row_cnt.size() * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpyAsync(d_flat_c_col_cnt, flat_col_cnt.data(), flat_col_cnt.size() * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpyAsync(d_flat_cluster_to_local, flat_cluster_to_local.data(), flat_cluster_to_local.size() * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemsetAsync(d_flat_cluster_effs, 0, (size_t)total_flat_clusters * k * sizeof(int)));
                CUDA_CHECK(cudaMemsetAsync(d_flat_cluster_status, 0, (size_t)total_flat_clusters * sizeof(int)));
                CUDA_CHECK(cudaMemsetAsync(d_flat_final_effects_batch, 0, (size_t)cur_failed * k * sizeof(int)));
                CUDA_CHECK(cudaDeviceSynchronize());

                size_t shared_mem_size =                                                                        // 计算 Stage3 kernel 需要的共享内存大小。
                    (MAX_CLUSTER_COLS * PITCH_WORDS * sizeof(unsigned int)) +
                    (MAX_CLUSTER_ROWS * sizeof(int)) * 2 +
                    (MAX_CLUSTER_COLS * sizeof(int)) +
                    (MAX_CLUSTER_COLS * sizeof(float)) +
                    (MAX_CLUSTER_COLS * sizeof(unsigned int)) +
                    (MAX_K * sizeof(float)) * 2;

                stage3_analyze_clusters_flat_kernel<<<total_flat_clusters, 64, shared_mem_size>>>(              // 并行分析所有失败样本的 cluster。
                    d_ac_H_packed_batch, d_ac_sigma_batch, d_ac_row_pivot_cols_batch, d_L, d_epsilon,
                    d_flat_c_rows, d_flat_c_cols, d_flat_c_row_off, d_flat_c_col_off,
                    d_flat_c_row_cnt, d_flat_c_col_cnt, d_flat_cluster_to_local,
                    m, n, k, pitch, total_flat_clusters, d_flat_cluster_effs, d_flat_cluster_status);
                CUDA_CHECK(cudaGetLastError());

                std::vector<int> cluster_status_host(total_flat_clusters, 0);
                CUDA_CHECK(cudaMemcpy(cluster_status_host.data(), d_flat_cluster_status,
                                      (size_t)total_flat_clusters * sizeof(int), cudaMemcpyDeviceToHost));
                int too_large = 0, not_reduced = 0, k_limit = 0, other_status = 0;                              // 初始化 Stage3 各类失败状态计数。
                for (int status : cluster_status_host) {                                                        // 遍历 cluster。
                    if (status == 1) too_large++;
                    else if (status == 2) not_reduced++;                                                        // 维护当前 BP-AC 阶段的调度或调试信息。
                    else if (status == 3) k_limit++;                                                            // 维护当前 BP-AC 阶段的调度或调试信息。
                    else if (status != 0) other_status++;                                                       // 维护当前 BP-AC 阶段的调度或调试信息。
                }
                last_stats.num_stage3_too_large += too_large;                                                   // 维护当前 BP-AC 阶段的调度或调试信息。
                last_stats.num_stage3_not_reduced += not_reduced;                                               // 维护当前 BP-AC 阶段的调度或调试信息。
                last_stats.num_stage3_k_limit += k_limit;                                                       // 维护当前 BP-AC 阶段的调度或调试信息。
                last_stats.num_stage3_other_status += other_status;                                             // 维护当前 BP-AC 阶段的调度或调试信息。
                if (too_large || not_reduced || k_limit || other_status) {
                    throw std::runtime_error(
                        "AC Stage3 failed instead of silently returning zero logical effect: too_large=" +      // 初始化 Stage3 各类失败状态计数。
                        std::to_string(too_large) + ", not_reduced=" + std::to_string(not_reduced) +            // 维护当前 BP-AC 阶段的调度或调试信息。
                        ", k_limit=" + std::to_string(k_limit) + ", other=" + std::to_string(other_status));    // 维护当前 BP-AC 阶段的调度或调试信息。
                }

                int merge_threads = 256;                                                                        // 保存 kernel 启动规模，用来覆盖当前 batch 的任务数。
                int merge_blocks = (total_flat_clusters * k + merge_threads - 1) / merge_threads;               // 保存 kernel 启动规模，用来覆盖当前 batch 的任务数。
                stage3_merge_cluster_effects_by_local_kernel<<<merge_blocks, merge_threads>>>(                  // 把 cluster logical effect 异或合并成 shot 预测。
                    d_flat_cluster_effs, d_flat_cluster_to_local, total_flat_clusters, cur_failed, k, d_flat_final_effects_batch);
                CUDA_CHECK(cudaGetLastError());

                std::vector<int> final_effects_host((size_t)cur_failed * k, 0);
                CUDA_CHECK(cudaMemcpy(final_effects_host.data(), d_flat_final_effects_batch,                    // 取回 AC 合并后的 logical effect。
                                      (size_t)cur_failed * k * sizeof(int), cudaMemcpyDeviceToHost));

                for (int local_failed = 0; local_failed < cur_failed; local_failed++) {
                    if (!local_has_clusters[local_failed]) continue;
                    int shot_local = h_failed_indices[failed_offset + local_failed];                            // 失败 shot 在 BP batch 中的原编号。
                    int shot = base + shot_local;                                                               // 换算当前小批次 shot 在整批输入中的全局编号。
                    std::copy(final_effects_host.begin() + (size_t)local_failed * k,
                              final_effects_host.begin() + (size_t)(local_failed + 1) * k,
                              flat_predictions + (size_t)shot * k);
                }
                last_stats.seconds_stage3 += elapsed_seconds_since(stage3_t0);                                  // 维护当前 BP-AC 阶段的调度或调试信息。
            }
        }
    }

}




extern "C" {
    AC_API void* ac_create(int m, int n, int k, int bp_iters, int stage2_K,
                           const int* H, const int* L, const float* eps) {
        return new ACCudaBackend(m, n, k, bp_iters, stage2_K, H, L, eps);
    }

    AC_API void ac_destroy(void* ptr) {
        if (ptr != nullptr) {
            delete static_cast<ACCudaBackend*>(ptr);
        }
    }

    AC_API void ac_decode_batch(void* ptr, int num_shots, const int* synd,
                                int* pred, int* bp_status) {
        if (ptr != nullptr) {
            static_cast<ACCudaBackend*>(ptr)->decode_batch(num_shots, synd, pred, bp_status);
        }
    }

    AC_API int ac_decode_one_debug_json(void* ptr, const int* synd,                                             // 单 shot 调试接口：导出 BP 后验、Stage1/2 轨迹和 Stage3 候选。
                                        int bp_top_count, int stage3_top_count,
                                        char* out_json, int out_capacity) {
        std::string payload;
        try {
            const char* trace_env = std::getenv("AC_ENABLE_DEBUG_TRACE");                                       // trace_env 参与当前 BP-AC 阶段的数据整理。
            if (ptr == nullptr || synd == nullptr) {
                payload = "{\"error\":\"null pointer\"}";                                                       // payload 参与当前 BP-AC 阶段的数据整理。
            } else if (trace_env == nullptr || std::strcmp(trace_env, "1") != 0) {
                payload = "{\"error\":\"AC_ENABLE_DEBUG_TRACE=1 is required for debug trace\"}";                // payload 参与当前 BP-AC 阶段的数据整理。
            } else {
                payload = static_cast<ACCudaBackend*>(ptr)->decode_one_debug_json(synd, bp_top_count, stage3_top_count);  // 单 shot 调试接口：导出 BP 后验、Stage1/2 轨迹和 Stage3 候选。
            }
        } catch (const std::exception& exc) {
            payload = std::string("{\"error\":\"") + exc.what() + "\"}";                                        // payload 参与当前 BP-AC 阶段的数据整理。
        } catch (...) {
            payload = "{\"error\":\"unknown exception\"}";                                                      // payload 参与当前 BP-AC 阶段的数据整理。
        }

        int required = static_cast<int>(payload.size()) + 1;                                                    // required 参与当前 BP-AC 阶段的数据整理。
        if (out_json != nullptr && out_capacity > 0) {
            int copy_len = std::min(out_capacity - 1, static_cast<int>(payload.size()));                        // copy_len 参与当前 BP-AC 阶段的数据整理。
            if (copy_len > 0) {
                std::memcpy(out_json, payload.data(), (size_t)copy_len);
            }
            out_json[copy_len] = '\0';                                                                          // out_json 参与当前 BP-AC 阶段的数据整理。
        }
        return (out_capacity >= required) ? required : -required;
    }










    AC_API int ac_get_last_stats(void* ptr, double* seconds_out, long long* counts_out) {                       // 把最近一次解码统计暴露给 Python。
        if (ptr == nullptr || seconds_out == nullptr || counts_out == nullptr) return 0;
        const ACDecodeStats& st = static_cast<ACCudaBackend*>(ptr)->get_last_stats();                           // st 参与当前 BP-AC 阶段的数据整理。
        seconds_out[0] = st.seconds_bp;                                                                         // 保存阶段耗时或规模统计，供 Python benchmark 读取。
        seconds_out[1] = st.seconds_bp_projection;                                                              // 保存阶段耗时或规模统计，供 Python benchmark 读取。
        seconds_out[2] = st.seconds_compact;                                                                    // 保存阶段耗时或规模统计，供 Python benchmark 读取。
        seconds_out[3] = st.seconds_ac_init;                                                                    // 保存阶段耗时或规模统计，供 Python benchmark 读取。
        seconds_out[4] = st.seconds_stage1_batch;                                                               // 保存阶段耗时或规模统计，供 Python benchmark 读取。
        seconds_out[5] = st.seconds_stage2_batch;                                                               // 保存阶段耗时或规模统计，供 Python benchmark 读取。
        seconds_out[6] = st.seconds_cluster_collect;                                                            // 保存阶段耗时或规模统计，供 Python benchmark 读取。
        seconds_out[7] = st.seconds_stage3;                                                                     // 保存阶段耗时或规模统计，供 Python benchmark 读取。
        seconds_out[8] = st.seconds_zero_cluster_fallback;                                                      // 保存阶段耗时或规模统计，供 Python benchmark 读取。

        counts_out[0] = st.num_ac_microbatches;                                                                 // counts_out 表示当前阶段实际参与处理的数量。
        counts_out[1] = st.total_clusters;                                                                      // counts_out 表示当前阶段实际参与处理的数量。
        counts_out[2] = st.total_cluster_rows;                                                                  // counts_out 表示当前阶段实际参与处理的数量。
        counts_out[3] = st.total_cluster_cols;                                                                  // counts_out 表示当前阶段实际参与处理的数量。
        counts_out[4] = st.num_zero_cluster_failed_shots;                                                       // counts_out 表示当前阶段实际参与处理的数量。
        counts_out[5] = st.num_stage3_too_large;                                                                // counts_out 表示当前阶段实际参与处理的数量。
        counts_out[6] = st.num_stage3_not_reduced;                                                              // counts_out 表示当前阶段实际参与处理的数量。
        counts_out[7] = st.num_stage3_k_limit;                                                                  // counts_out 表示当前阶段实际参与处理的数量。
        counts_out[8] = st.num_stage3_other_status;                                                             // counts_out 表示当前阶段实际参与处理的数量。
        counts_out[9] = st.max_clusters_per_failed_shot;                                                        // counts_out 表示当前阶段实际参与处理的数量。
        counts_out[10] = st.max_cluster_rows;                                                                   // counts_out 表示当前阶段实际参与处理的数量。
        counts_out[11] = st.max_cluster_cols;                                                                   // counts_out 表示当前阶段实际参与处理的数量。
        counts_out[12] = st.num_stage3_flat_launches;                                                           // counts_out 表示当前阶段实际参与处理的数量。
        counts_out[13] = st.max_flat_clusters_per_stage3_launch;                                                // counts_out 表示当前阶段实际参与处理的数量。
        counts_out[14] = st.resolved_stage2_K;                                                                  // counts_out 表示当前阶段实际参与处理的数量。
        return 1;
    }
}
