# ============================================================================
# 构造 BB-code 存储实验并运行 Sinter 基准测试。
# ============================================================================

import argparse
import csv
import glob
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import sinter
import stim

from sinter_bposd_timed import SinterCPUOSDDecoder
from sinter_bptac_timed_full_pgfast_release import SinterACDecoder

try:


    from ldpc.sinter_decoders.sinter_bposd_decoder import SinterBpOsdDecoder as SinterLibraryBpOsdDecoder
except Exception:
    SinterLibraryBpOsdDecoder = None

GPU_DECODER_NAME = "BP-AC (GPU)"
CPU_DECODER_NAME = "BP-OSD (CPU)"


@dataclass
class BBCodeParams:                                                                         # BB code 参数容器。


    key: str
    name: str
    l: int
    m: int
    a_poly: list
    b_poly: list
    rounds: int




BB_CODES = {                                                                                # 列出脚本支持的 BBCode 参数集合。
    "72": BBCodeParams("72", "[[72,12,6]]", 6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)], 6),
    "90": BBCodeParams("90", "[[90,8,10]]", 15, 3, [(9, 0), (0, 1), (0, 2)], [(0, 0), (2, 0), (7, 0)], 10),
    "108": BBCodeParams("108", "[[108,8,10]]", 9, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)], 10),
    "144": BBCodeParams("144", "[[144,12,12]]", 12, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)], 12),
    "288": BBCodeParams("288", "[[288,12,18]]", 12, 12, [(3, 0), (0, 2), (0, 7)], [(0, 3), (1, 0), (2, 0)], 18),
}


def row_reduce(mat: np.ndarray):                                                            # GF(2) 行消元。


    M = mat.astype(np.int8).copy()                                                          # 复制一份 GF(2) 工作矩阵用于行消元。
    rows, cols = M.shape
    pivots = []                                                                             # 记录 GF(2) 消元找到的主元列。
    rank = 0                                                                                # 维护当前 GF(2) 矩阵秩。
    for c in range(cols):
        pivot_row = -1                                                                      # 记录当前列找到的主元行。
        for r in range(rank, rows):
            if M[r, c] == 1:
                pivot_row = r                                                               # 记录当前列找到的主元行。
                break
        if pivot_row != -1:                                                                 # 找到当前列主元后才执行 GF(2) 消元。
            if pivot_row != rank:                                                           # 主元不在当前秩行时先交换到位。
                M[[rank, pivot_row]] = M[[pivot_row, rank]]
            for i in range(rows):
                if i != rank and M[i, c] == 1:                                              # 只消去主元列中除主元行外的 1。
                    M[i] ^= M[rank]                                                         # 用主元行消去同列其它行的 1。
            pivots.append(c)
            rank += 1                                                                       # 维护当前 GF(2) 矩阵秩。
    return M, pivots, rank


def gf2_rank(mat: np.ndarray) -> int:                                                       # GF(2) rank。

    return row_reduce(mat)[2]


def get_logical_z_generic(HX: np.ndarray, HZ: np.ndarray) -> np.ndarray:                    # 通用 logical-Z 构造。


    M_hx, pivots_hx, _ = row_reduce(HX)
    cols = HX.shape[1]                                                                      # 读取 BBCode 校验矩阵的列数。
    free_vars = [j for j in range(cols) if j not in pivots_hx]                              # 找出非主元列，用来构造 HX 的核空间基。
    ker_hx = []                                                                             # 构造 CSS 码的 ker_hx 校验矩阵。
    for free in free_vars:
        vec = np.zeros(cols, dtype=np.int8)                                                 # 构造一个 GF(2) 基向量或平移项向量。
        vec[free] = 1                                                                       # 构造一个 GF(2) 基向量或平移项向量。
        for r, pivot in enumerate(pivots_hx):
            if pivot < free:
                vec[pivot] = M_hx[r, free]                                                  # 构造一个 GF(2) 基向量或平移项向量。
        ker_hx.append(vec)
    ker_hx = np.array(ker_hx, dtype=np.int8) if ker_hx else np.zeros((0, cols), dtype=np.int8) # 构造 CSS 码的 ker_hx 校验矩阵。

    M_hz, _, rank_hz = row_reduce(HZ)
    M_comb = np.zeros((rank_hz + len(ker_hx), cols), dtype=np.int8)                         # 维护稳定子行空间与候选 logical 的组合矩阵。
    M_comb[:rank_hz] = M_hz[:rank_hz]                                                       # 维护稳定子行空间与候选 logical 的组合矩阵。
    basis = []                                                                              # 收集独立的 logical 基向量。
    curr_rank = rank_hz                                                                     # 维护加入 logical 候选后的当前秩。
    for vec in ker_hx:
        temp = vec.copy()                                                                   # 保存 temp，用于拼接量子码校验矩阵块。
        for r in range(curr_rank):
            pivs = np.nonzero(M_comb[r])[0]                                                 # 维护稳定子行空间与候选 logical 的组合矩阵。
            if len(pivs) > 0 and temp[pivs[0]] == 1:                                        # 利用已有主元行约减候选 logical 向量。
                temp ^= M_comb[r]                                                           # 保存 temp，用于拼接量子码校验矩阵块。
        if np.any(temp):
            basis.append(vec)
            M_comb[curr_rank] = temp                                                        # 维护稳定子行空间与候选 logical 的组合矩阵。
            curr_rank += 1                                                                  # 维护当前 GF(2) 矩阵秩。
    return np.array(basis, dtype=np.int8)


def generate_bb_matrices(l: int, m: int, a_poly: list, b_poly: list):                       # 由 BB 多项式生成 HX/HZ。


    def poly_to_matrix(poly):

        n = l * m                                                                           # 计算 BBCode 单侧循环网格包含的量子比特数。
        mat = np.zeros((n, n), dtype=np.int8)                                               # mat 是当前构码步骤使用的 0/1 矩阵。
        for x, y in poly:
            for i in range(n):
                r, c = i // m, i % m
                mat[i, ((r + x) % l) * m + ((c + y) % m)] ^= 1                              # mat 是当前构码步骤使用的 0/1 矩阵。
        return mat

    A = poly_to_matrix(a_poly)                                                              # 保存 A，用于拼接量子码校验矩阵块。
    B = poly_to_matrix(b_poly)                                                              # 保存 B，用于拼接量子码校验矩阵块。
    return np.hstack([A, B]), np.hstack([B.T, A.T]), A, B


def apply_shift(idx: int, term, l_dim: int, m_dim: int, forward: bool = True) -> int:       # 周期网格平移。


    u, v = term
    r, c = idx // m_dim, idx % m_dim
    if forward:
        return ((r + u) % l_dim) * m_dim + ((c + v) % m_dim)
    return ((r - u) % l_dim) * m_dim + ((c - v) % m_dim)


def poly_terms_to_vec(terms: Iterable[tuple], l_dim: int, m_dim: int) -> np.ndarray:

    vec = np.zeros(l_dim * m_dim, dtype=np.int8)                                            # 构造一个 GF(2) 基向量或平移项向量。
    for x, y in terms:
        vec[(x % l_dim) * m_dim + (y % m_dim)] ^= 1                                         # 构造一个 GF(2) 基向量或平移项向量。
    return vec


def transpose_terms(terms: Iterable[tuple], l_dim: int, m_dim: int) -> list:

    return [((-x) % l_dim, (-y) % m_dim) for x, y in terms]


def shift_terms(terms: Iterable[tuple], alpha: tuple, l_dim: int, m_dim: int) -> list:

    ax, ay = alpha
    return [((x + ax) % l_dim, (y + ay) % m_dim) for x, y in terms]


def build_z_operator_from_poly_terms(left_terms: Iterable[tuple], right_terms: Iterable[tuple], l_dim: int, m_dim: int) -> np.ndarray:

    left = poly_terms_to_vec(left_terms, l_dim, m_dim)                                      # 把多项式项转换成循环移位向量。
    right = poly_terms_to_vec(right_terms, l_dim, m_dim)                                    # 把多项式项转换成循环移位向量。
    return np.concatenate([left, right]).astype(np.int8)



TABLE7_144_F = [                                                                            # 保存论文表 7 中 [[144,12,12]] BBCode 的多项式项。
    (0, 0), (1, 0), (2, 0), (3, 0), (6, 0), (7, 0), (8, 0), (9, 0),
    (1, 3), (5, 3), (7, 3), (11, 3),
]
TABLE7_144_G = [(0, 4), (2, 3), (0, 2), (1, 2), (2, 1), (1, 0)]                             # 保存论文表 7 中 [[144,12,12]] BBCode 的多项式项。
TABLE7_144_H = [(0, 3), (1, 3), (0, 2), (0, 1), (1, 1), (0, 0)]                             # 保存论文表 7 中 [[144,12,12]] BBCode 的多项式项。
TABLE7_144_M = [(0, 1), (0, 5), (1, 1), (0, 0), (4, 0), (5, 2)]                             # 保存论文表 7 中 [[144,12,12]] BBCode 的多项式项。


def get_logical_z_table7_144() -> np.ndarray:                                               # 论文 Table 7 的 144 码 logical-Z。


    l_dim, m_dim = 12, 6
    f_t = transpose_terms(TABLE7_144_F, l_dim, m_dim)                                       # 保存论文表 7 中 [[144,12,12]] BBCode 的多项式项。
    g_t = transpose_terms(TABLE7_144_G, l_dim, m_dim)                                       # 保存论文表 7 中 [[144,12,12]] BBCode 的多项式项。
    h_t = transpose_terms(TABLE7_144_H, l_dim, m_dim)                                       # 保存论文表 7 中 [[144,12,12]] BBCode 的多项式项。

    logicals = []
    for alpha in TABLE7_144_M:
        logicals.append(
            build_z_operator_from_poly_terms(
                shift_terms(h_t, alpha, l_dim, m_dim),
                shift_terms(g_t, alpha, l_dim, m_dim),
                l_dim,
                m_dim,
            )
        )
    for alpha in TABLE7_144_M:
        logicals.append(
            build_z_operator_from_poly_terms([], shift_terms(f_t, alpha, l_dim, m_dim), l_dim, m_dim)
        )
    return np.array(logicals, dtype=np.int8)


def validate_logical_z_set(LZ: np.ndarray, HX: np.ndarray, HZ: np.ndarray, expected_k: Optional[int] = None) -> None:  # 检查 logical-Z 对易性和独立性。




    if LZ.ndim != 2:                                                                        # logical 基必须是二维矩阵。
        raise ValueError("Logical-Z matrix must be 2D.")
    if expected_k is not None and LZ.shape[0] != expected_k:
        raise ValueError(f"Expected {expected_k} logical Z observables, got {LZ.shape[0]}.")
    if np.any((HX @ LZ.T) % 2):
        raise ValueError("Some logical-Z observables do not commute with X stabilizers (HX).")
    rank_hz = gf2_rank(HZ)                                                                  # 构造 CSS 码的 rank_hz 校验矩阵。
    rank_combined = gf2_rank(np.vstack([HZ, LZ]))                                           # rank_combined 属于 GF(2) 消元的秩或主元信息。
    if rank_combined - rank_hz != LZ.shape[0]:                                              # 检查 logical 基是否独立于稳定子行空间。
        raise ValueError("Logical-Z observables are not independent modulo the Z-stabilizer row space.")


def get_logical_z_for_code(cfg: BBCodeParams, logical_basis: str = "auto"):


    HX, HZ, _, _ = generate_bb_matrices(cfg.l, cfg.m, cfg.a_poly, cfg.b_poly)               # CSS 码 X/Z 校验矩阵。
    if logical_basis not in {"auto", "generic", "paper144"}:
        raise ValueError("logical_basis must be one of: auto, generic, paper144")
    if logical_basis == "paper144":
        if cfg.key != "144":
            raise ValueError("paper144 逻辑基底仅适用于 [[144,12,12]]。")
        LZ = get_logical_z_table7_144()                                                     # logical-Z 集合。
        validate_logical_z_set(LZ, HX, HZ, expected_k=12)                                   # CSS 码 X/Z 校验矩阵。
        return LZ, "paper144_table7"
    if logical_basis == "auto" and cfg.key == "144":
        LZ = get_logical_z_table7_144()                                                     # logical-Z 集合。
        validate_logical_z_set(LZ, HX, HZ, expected_k=12)                                   # CSS 码 X/Z 校验矩阵。
        return LZ, "paper144_table7"
    LZ = get_logical_z_generic(HX, HZ)                                                      # CSS 码 X/Z 校验矩阵。
    validate_logical_z_set(LZ, HX, HZ)                                                      # CSS 码 X/Z 校验矩阵。
    return LZ, "generic_gaussian"


def build_strict_memory_z_circuit(                                                          # 构造本仓库 Z-memory 电路。
    cfg: BBCodeParams,
    rounds: int,
    p: float,
    logical_basis: str = "auto",
    idle_noise_mode: str = "full",
):


    if idle_noise_mode not in {"full", "none", "no_mr_timestep_idle"}:
        raise ValueError("idle_noise_mode must be one of: full, none, no_mr_timestep_idle")

    circuit = stim.Circuit()                                                                # 创建 Stim 电路。
    l_dim, m_dim = cfg.l, cfg.m
    a_poly, b_poly = cfg.a_poly, cfg.b_poly
    N_half = l_dim * m_dim                                                                  # 计算 BBCode 单侧循环网格包含的量子比特数。

    q_L = list(range(0, N_half))                                                            # 计算 BBCode 单侧循环网格包含的量子比特数。
    q_R = list(range(N_half, 2 * N_half))                                                   # 计算 BBCode 单侧循环网格包含的量子比特数。
    q_X = list(range(2 * N_half, 3 * N_half))                                               # 计算 BBCode 单侧循环网格包含的量子比特数。
    q_Z = list(range(3 * N_half, 4 * N_half))                                               # 计算 BBCode 单侧循环网格包含的量子比特数。
    all_qubits = set(range(4 * N_half))                                                     # 计算 BBCode 单侧循环网格包含的量子比特数。


    circuit.append("R", q_L + q_R)                                                          # 追加门、噪声、测量或 detector。
    if p > 0:
        circuit.append("X_ERROR", q_L + q_R, p)                                             # 追加门、噪声、测量或 detector。

    circuit.append("R", q_Z)                                                                # 追加门、噪声、测量或 detector。
    if p > 0:
        circuit.append("X_ERROR", q_Z, p)                                                   # 追加门、噪声、测量或 detector。

    for cycle in range(rounds):
        is_last = cycle == rounds - 1                                                       # 判断当前测量轮是否为最后一轮。
        for r_idx in range(1, 9):

            active = set()                                                                  # 记录当前时间步参与门操作或测量的量子比特。
            cnot_pairs = []                                                                 # 收集当前时间步需要执行的 CNOT 对。

            if r_idx == 1:
                circuit.append("RX", q_X)                                                   # 追加门、噪声、测量或 detector。
                if p > 0:
                    circuit.append("Z_ERROR", q_X, p)                                       # 追加门、噪声、测量或 detector。
                active.update(q_X)
                for i in range(N_half):
                    r_q = q_R[apply_shift(i, a_poly[0], l_dim, m_dim, False)]               # 划分 BBCode 电路中的数据/辅助量子比特区域。
                    z_q = q_Z[i]                                                            # 划分 BBCode 电路中的数据/辅助量子比特区域。
                    cnot_pairs.extend([r_q, z_q])
                    active.update([r_q, z_q])
            elif r_idx == 2:
                for i in range(N_half):
                    cnot_pairs.extend([q_X[i], q_L[apply_shift(i, a_poly[1], l_dim, m_dim, True)]])
                    cnot_pairs.extend([q_R[apply_shift(i, a_poly[2], l_dim, m_dim, False)], q_Z[i]])
                    active.update([q_X[i], q_L[apply_shift(i, a_poly[1], l_dim, m_dim, True)], q_R[apply_shift(i, a_poly[2], l_dim, m_dim, False)], q_Z[i]])
            elif r_idx == 3:
                for i in range(N_half):
                    cnot_pairs.extend([q_X[i], q_R[apply_shift(i, b_poly[1], l_dim, m_dim, True)]])
                    cnot_pairs.extend([q_L[apply_shift(i, b_poly[0], l_dim, m_dim, False)], q_Z[i]])
                    active.update([q_X[i], q_R[apply_shift(i, b_poly[1], l_dim, m_dim, True)], q_L[apply_shift(i, b_poly[0], l_dim, m_dim, False)], q_Z[i]])
            elif r_idx == 4:
                for i in range(N_half):
                    cnot_pairs.extend([q_X[i], q_R[apply_shift(i, b_poly[0], l_dim, m_dim, True)]])
                    cnot_pairs.extend([q_L[apply_shift(i, b_poly[1], l_dim, m_dim, False)], q_Z[i]])
                    active.update([q_X[i], q_R[apply_shift(i, b_poly[0], l_dim, m_dim, True)], q_L[apply_shift(i, b_poly[1], l_dim, m_dim, False)], q_Z[i]])
            elif r_idx == 5:
                for i in range(N_half):
                    cnot_pairs.extend([q_X[i], q_R[apply_shift(i, b_poly[2], l_dim, m_dim, True)]])
                    cnot_pairs.extend([q_L[apply_shift(i, b_poly[2], l_dim, m_dim, False)], q_Z[i]])
                    active.update([q_X[i], q_R[apply_shift(i, b_poly[2], l_dim, m_dim, True)], q_L[apply_shift(i, b_poly[2], l_dim, m_dim, False)], q_Z[i]])
            elif r_idx == 6:
                for i in range(N_half):
                    cnot_pairs.extend([q_X[i], q_L[apply_shift(i, a_poly[0], l_dim, m_dim, True)]])
                    cnot_pairs.extend([q_R[apply_shift(i, a_poly[1], l_dim, m_dim, False)], q_Z[i]])
                    active.update([q_X[i], q_L[apply_shift(i, a_poly[0], l_dim, m_dim, True)], q_R[apply_shift(i, a_poly[1], l_dim, m_dim, False)], q_Z[i]])
            elif r_idx == 7:


                active.update(q_Z)
                for i in range(N_half):
                    cnot_pairs.extend([q_X[i], q_L[apply_shift(i, a_poly[2], l_dim, m_dim, True)]])
                    active.update([q_X[i], q_L[apply_shift(i, a_poly[2], l_dim, m_dim, True)]])
            elif r_idx == 8:
                active.update(q_X)
                if not is_last:
                    active.update(q_Z)

            if cnot_pairs:
                circuit.append("CNOT", cnot_pairs)                                          # 追加门、噪声、测量或 detector。
                if p > 0:
                    circuit.append("DEPOLARIZE2", cnot_pairs, p)                            # 追加门、噪声、测量或 detector。

            retired = set()                                                                 # 记录最后一轮已经测量完成、不再加 idle noise 的辅助比特。
            if is_last and r_idx == 8:


                retired.update(q_Z)

            idle = list(all_qubits - active - retired)                                      # 记录电路中全部量子比特，用于添加 idle noise。
            skip_idle_noise = idle_noise_mode == "none" or (                                # 判断当前时间步是否跳过 idle noise。
                idle_noise_mode == "no_mr_timestep_idle" and r_idx in (7, 8)
            )
            if idle and p > 0 and not skip_idle_noise:
                circuit.append("DEPOLARIZE1", idle, p)                                      # 追加门、噪声、测量或 detector。

            if r_idx == 7:

                if p > 0:
                    circuit.append("X_ERROR", q_Z, p)                                       # 追加门、噪声、测量或 detector。
                circuit.append("MZ", q_Z)                                                   # 追加门、噪声、测量或 detector。
                for i in range(N_half):
                    if cycle == 0:
                        circuit.append("DETECTOR", [stim.target_rec(-N_half + i)])          # 追加门、噪声、测量或 detector。
                    else:
                        circuit.append("DETECTOR", [stim.target_rec(-N_half + i), stim.target_rec(-3 * N_half + i)])  # 追加门、噪声、测量或 detector。
            elif r_idx == 8:

                if p > 0:
                    circuit.append("Z_ERROR", q_X, p)                                       # 追加门、噪声、测量或 detector。
                circuit.append("MX", q_X)                                                   # 追加门、噪声、测量或 detector。
                if not is_last:
                    circuit.append("R", q_Z)                                                # 追加门、噪声、测量或 detector。
                    if p > 0:
                        circuit.append("X_ERROR", q_Z, p)                                   # 追加门、噪声、测量或 detector。

    if p > 0:
        circuit.append("X_ERROR", q_L + q_R, p)                                             # 追加门、噪声、测量或 detector。
    circuit.append("MZ", q_L + q_R)                                                         # 追加门、噪声、测量或 detector。


    for i in range(N_half):
        targets = []                                                                        # 收集 stim 指令的 target 列表。
        for term in b_poly:
            targets.append(stim.target_rec(-2 * N_half + apply_shift(i, term, l_dim, m_dim, False)))
        for term in a_poly:
            targets.append(stim.target_rec(-N_half + apply_shift(i, term, l_dim, m_dim, False)))
        targets.append(stim.target_rec(-4 * N_half + i))
        circuit.append("DETECTOR", targets)                                                 # 追加门、噪声、测量或 detector。

    LZ, logical_basis_used = get_logical_z_for_code(cfg, logical_basis=logical_basis)

    for log_idx, log_Z in enumerate(LZ):
        targets = []                                                                        # 收集 stim 指令的 target 列表。
        for j in range(2 * N_half):
            if log_Z[j] == 1:
                if j < N_half:
                    targets.append(stim.target_rec(-2 * N_half + j))
                else:
                    targets.append(stim.target_rec(-N_half + (j - N_half)))
        if targets:
            circuit.append("OBSERVABLE_INCLUDE", targets, log_idx)                          # 追加门、噪声、测量或 detector。

    return circuit, logical_basis_used


def _gong_power_lists_from_terms(terms: Iterable[tuple]) -> tuple[list, list]:


    x_pows = []
    y_pows = []
    for x_pow, y_pow in terms:
        if x_pow != 0 and y_pow != 0:
            raise ValueError(f"Gong BB builder expects pure x/y monomials, got {(x_pow, y_pow)}")
        if x_pow != 0:
            x_pows.append(int(x_pow))
        else:


            y_pows.append(int(y_pow))
    return x_pows, y_pows


def replace_final_observables(circuit: stim.Circuit, logicals: np.ndarray) -> stim.Circuit:

    if logicals.ndim != 2:
        raise ValueError("Logical matrix must be 2D.")
    data_measure_count = logicals.shape[1]
    filtered = stim.Circuit()
    for inst in circuit:
        if inst.name != "OBSERVABLE_INCLUDE":
            filtered.append(inst)
    for obs_idx, logical in enumerate(logicals):
        targets = [stim.target_rec(-data_measure_count + int(q)) for q in np.flatnonzero(logical)] # targets 参与 stim 电路 detector/observable 构造。
        filtered.append("OBSERVABLE_INCLUDE", targets, obs_idx)
    return filtered


def build_gong_bb_memory_circuit(cfg: BBCodeParams, rounds: int, p: float, logical_basis: str = "auto"):  # 构造 Gong 参考电路。

    from gong_src.codes_q import create_bivariate_bicycle_codes
    from gong_src.build_circuit import build_circuit

    a_x_pows, a_y_pows = _gong_power_lists_from_terms(cfg.a_poly)
    b_x_pows, b_y_pows = _gong_power_lists_from_terms(cfg.b_poly)

    code, a_list, b_list = create_bivariate_bicycle_codes(
        cfg.l,
        cfg.m,
        a_x_pows,
        a_y_pows,
        b_x_pows,
        b_y_pows,
        name=f"BB_{cfg.key}",
    )


    circuit = build_circuit(                                                                # circuit 参与 stim 电路 detector/observable 构造。
        code=code,
        A_list=a_list,                                                                      # 构造循环移位矩阵块，用于 lifted product/BBCode。
        B_list=b_list,                                                                      # 构造循环移位矩阵块，用于 lifted product/BBCode。
        p=p,
        num_repeat=rounds,
        z_basis=True,
        use_both=False,
        HZH=False,                                                                          # 构造 CSS 码的 HZH 校验矩阵。
    )
    logical_basis_used = "gong_lz"
    if logical_basis == "paper144":

        if cfg.key != "144":
            raise ValueError("paper144 logical basis is only available for [[144,12,12]].")
        paper_lz = get_logical_z_table7_144()
        HX, HZ, _, _ = generate_bb_matrices(cfg.l, cfg.m, cfg.a_poly, cfg.b_poly)           # CSS 码 X/Z 校验矩阵。
        validate_logical_z_set(paper_lz, HX, HZ, expected_k=int(code.K))                    # CSS 码 X/Z 校验矩阵。
        circuit = replace_final_observables(circuit, paper_lz)                              # circuit 参与 stim 电路 detector/observable 构造。
        logical_basis_used = "paper144_table7"


    expected_detectors = (rounds + 1) * (cfg.l * cfg.m)                                     # expected_detectors 参与 stim 电路 detector/observable 构造。
    if circuit.num_detectors != expected_detectors:
        raise ValueError(
            f"Gong circuit detector count mismatch for {cfg.key}: "
            f"got {circuit.num_detectors}, expected {expected_detectors}"
        )
    if circuit.num_observables != int(code.K):
        raise ValueError(
            f"Gong circuit observable count mismatch for {cfg.key}: "
            f"got {circuit.num_observables}, expected {int(code.K)}"
        )
    return circuit, logical_basis_used


def generate_bb_code_tasks(                                                                 # 生成 Sinter tasks。
    code_keys: List[str],
    ps: Iterable[float],
    logical_basis: str = "auto",
    circuit_source: str = "ours",
    idle_noise_mode: str = "full",
    task_decoder_names_by_p: Optional[Dict[str, List[str]]] = None,
    task_decoder_metadata: Optional[Dict[str, Dict[str, object]]] = None,
):


    task_decoder_metadata = task_decoder_metadata or {}
    for code_key in code_keys:
        cfg = BB_CODES[code_key]                                                            # 列出脚本支持的 BBCode 参数集合。
        for p in ps:
            p_float = float(p)
            if circuit_source == "gong":

                circuit, logical_basis_used = build_gong_bb_memory_circuit(
                    cfg,
                    rounds=cfg.rounds,
                    p=p_float,
                    logical_basis=logical_basis,
                )
                task_idle_noise_mode = "gong_internal"                                      # 保存 task_idle_noise_mode，用于 benchmark 的采样和解码流程。
            elif circuit_source == "ours":

                circuit, logical_basis_used = build_strict_memory_z_circuit(
                    cfg,
                    rounds=cfg.rounds,
                    p=p_float,
                    logical_basis=logical_basis,
                    idle_noise_mode=idle_noise_mode,
                )
                task_idle_noise_mode = idle_noise_mode                                      # 保存 task_idle_noise_mode，用于 benchmark 的采样和解码流程。
            else:
                raise ValueError("circuit_source must be one of: ours, gong")
            print(
                f"circuit_source={circuit_source} code={cfg.key} p={p_float} "
                f"num_qubits={circuit.num_qubits} num_detectors={circuit.num_detectors} "
                f"num_observables={circuit.num_observables}"
            )
            base_metadata = {
                "code": cfg.name,
                "code_key": cfg.key,
                "p": p_float,
                "d": cfg.rounds,
                "logical_basis": logical_basis_used,
                "circuit_source": circuit_source,
                "idle_noise_mode": task_idle_noise_mode,
            }
            decoder_names = None
            if task_decoder_names_by_p is not None:

                decoder_names = task_decoder_names_by_p[p_key(p_float)]
            if decoder_names is None:
                yield sinter.Task(circuit=circuit, json_metadata=base_metadata)
            else:
                for decoder_name in decoder_names:
                    metadata = dict(base_metadata)

                    metadata.update(task_decoder_metadata.get(decoder_name, {}))
                    yield sinter.Task(
                        circuit=circuit,                                                    # circuit 参与 stim 电路 detector/observable 构造。
                        decoder=decoder_name,
                        json_metadata=metadata,
                    )


def parse_codes(codes_arg: str) -> List[str]:

    codes = [c.strip() for c in codes_arg.split(",") if c.strip()]
    if not codes:
        raise ValueError("--codes 不能为空。")
    unknown = [c for c in codes if c not in BB_CODES]                                       # 列出脚本支持的 BBCode 参数集合。
    if unknown:
        raise ValueError(f"未知 code 选项: {unknown}。可选值: {sorted(BB_CODES)}")
    return codes


def parse_ps(ps_arg: Optional[str], p_min: float, p_max: float, num_p: int) -> List[float]:


    if ps_arg is not None:
        raw = [x.strip() for x in ps_arg.replace(";", ",").split(",") if x.strip()]
        if not raw:
            raise ValueError("--ps 提供后不能为空。")
        ps = [float(x) for x in raw]
    else:
        if num_p < 1:
            raise ValueError("--num-p 必须 >= 1")
        if num_p == 1:
            ps = [float(p_min)]
        else:
            ps = list(np.geomspace(p_min, p_max, num_p))
    if any(p <= 0 for p in ps):
        raise ValueError("物理错误率必须全部 > 0")
    return [float(p) for p in ps]


def parse_int_list(arg: Optional[str], default: List[int]) -> List[int]:

    if arg is None:
        return list(default)
    values = [x.strip() for x in arg.replace(";", ",").split(",") if x.strip()]
    if not values:
        raise ValueError("整数列表参数不能为空")
    return [int(v) for v in values]


def parse_float_list(arg: Optional[str], default: List[float]) -> List[float]:

    if arg is None:
        return list(default)
    values = [x.strip() for x in arg.replace(";", ",").split(",") if x.strip()]
    if not values:
        raise ValueError("浮点列表参数不能为空")
    return [float(v) for v in values]


def p_key(p: float) -> str:

    return f"{float(p):.12g}"


def parse_p_kappa_map(arg: Optional[str]) -> Dict[str, float]:


    if arg is None:
        return {}
    entries = [x.strip() for x in arg.replace(";", ",").split(",") if x.strip()]
    if not entries:
        raise ValueError("--ac-kappa-by-p was supplied but no p=kappa entries were found.")
    result: Dict[str, float] = {}
    for entry in entries:
        if "=" in entry:
            p_text, kappa_text = entry.split("=", 1)
        elif ":" in entry:
            p_text, kappa_text = entry.split(":", 1)
        else:
            raise ValueError(
                f"Invalid --ac-kappa-by-p entry {entry!r}; expected p=kappa, e.g. 0.003=0.01."
            )
        key = p_key(float(p_text.strip()))
        if key in result:
            raise ValueError(f"Duplicate p in --ac-kappa-by-p: {p_text.strip()}")
        result[key] = float(kappa_text.strip())
    return result


def validate_p_kappa_map(ps: List[float], ac_kappa_by_p: Dict[str, float]) -> None:

    if not ac_kappa_by_p:
        return
    ps_keys = {p_key(p) for p in ps}
    missing = [p_key(p) for p in ps if p_key(p) not in ac_kappa_by_p]
    extra = sorted(set(ac_kappa_by_p) - ps_keys)
    if missing:
        raise ValueError(f"--ac-kappa-by-p is missing kappa values for p: {missing}")
    if extra:
        raise ValueError(f"--ac-kappa-by-p includes p values not present in --ps/p-grid: {extra}")


def benchmark_defaults(mode: str):


    if mode == "paper_ac":
        return {
            "cpu_bp_iters": 10000,
            "cpu_osd_order": 7,
            "ac_bp_iters": [9, 19, 29],
            "ac_kappas": [round(0.01 * i, 2) for i in range(0, 31)],
        }
    return {
        "cpu_bp_iters": 30,
        "cpu_osd_order": 0,
        "ac_bp_iters": [9],
        "ac_kappas": [],
    }


def make_gpu_decoder_name(bp_iters: int, stage2_k: Optional[int] = None, stage2_kappa: Optional[float] = None) -> str:

    if stage2_kappa is not None:
        return f"{GPU_DECODER_NAME} BP{bp_iters} κ={stage2_kappa:.2f}"
    return f"{GPU_DECODER_NAME} BP{bp_iters} K={stage2_k}"


def make_gpu_decoder_group_name(bp_iters: int) -> str:

    return f"{GPU_DECODER_NAME} BP{bp_iters} kappa_by_p"


def make_cpu_decoder_name(max_iter: int, osd_order: int, impl: str = "timed") -> str:

    suffix = "[timed]" if impl == "timed" else "[library]"
    return f"{CPU_DECODER_NAME} {suffix} BP{max_iter} CS({osd_order})"


def build_custom_decoders(                                                                  # 创建 CPU/GPU 解码器。
    benchmark_mode: str,
    cpu_bp_iters: int,
    cpu_osd_order: int,
    cpu_decoder_impl: str,
    gpu_bp_iters: int,
    gpu_stage2_k: int,
    ac_bp_iters: List[int],
    ac_kappas: List[float],
    ac_kappa_by_p: Dict[str, float],
    timing_log_dir: str,
    decoder_mode: str,
) -> Dict[str, object]:


    decoders: Dict[str, object] = {}

    if decoder_mode in ("both", "osd_only"):

        cpu_name = make_cpu_decoder_name(cpu_bp_iters, cpu_osd_order, impl=cpu_decoder_impl)
        if cpu_decoder_impl == "timed":
            decoders[cpu_name] = SinterCPUOSDDecoder(
                max_iter=cpu_bp_iters,
                bp_method="ms",
                ms_scaling_factor=0.625,
                schedule="parallel",
                osd_method="osd_cs",
                osd_order=cpu_osd_order,
                timing_log_dir=timing_log_dir,
                decoder_label=cpu_name,
            )
        else:
            if SinterLibraryBpOsdDecoder is None:
                raise ImportError(
                    "--cpu-decoder-impl=library 需要 ldpc.sinter_decoders.sinter_bposd_decoder.SinterBpOsdDecoder 可导入。"
                )
            decoders[cpu_name] = SinterLibraryBpOsdDecoder(
                max_iter=cpu_bp_iters,
                bp_method="ms",
                ms_scaling_factor=0.625,
                schedule="parallel",
                osd_method="osd_cs",
                osd_order=cpu_osd_order,
            )

    if decoder_mode in ("both", "ac_only"):
        if ac_kappa_by_p:

            active_bp_iters = ac_bp_iters if benchmark_mode == "paper_ac" else [gpu_bp_iters]
            for bp_iter in active_bp_iters:
                for kappa in sorted(set(ac_kappa_by_p.values())):
                    name = make_gpu_decoder_name(bp_iters=bp_iter, stage2_kappa=kappa)
                    decoders[name] = SinterACDecoder(
                        bp_iters=bp_iter,
                        stage2_K=None,
                        stage2_kappa=kappa,
                        timing_log_dir=timing_log_dir,
                        decoder_label=name,
                    )
        elif benchmark_mode == "paper_ac":

            for bp_iter in ac_bp_iters:
                for kappa in ac_kappas:
                    name = make_gpu_decoder_name(bp_iters=bp_iter, stage2_kappa=kappa)
                    decoders[name] = SinterACDecoder(
                        bp_iters=bp_iter,
                        stage2_K=None,
                        stage2_kappa=kappa,
                        timing_log_dir=timing_log_dir,
                        decoder_label=name,
                    )
        else:


            if ac_kappas:
                for kappa in ac_kappas:
                    name = make_gpu_decoder_name(bp_iters=gpu_bp_iters, stage2_kappa=kappa)
                    decoders[name] = SinterACDecoder(
                        bp_iters=gpu_bp_iters,
                        stage2_K=None,
                        stage2_kappa=kappa,
                        timing_log_dir=timing_log_dir,
                        decoder_label=name,
                    )
            else:
                name = make_gpu_decoder_name(bp_iters=gpu_bp_iters, stage2_k=gpu_stage2_k)
                decoders[name] = SinterACDecoder(
                    bp_iters=gpu_bp_iters,
                    stage2_K=gpu_stage2_k,
                    stage2_kappa=None,
                    timing_log_dir=timing_log_dir,
                    decoder_label=name,
                )

    if not decoders:
        raise ValueError("没有启用任何 decoder，请检查 --decoder-mode 参数。")

    return decoders


def build_task_decoder_selection_by_p(
    ps: List[float],
    benchmark_mode: str,
    cpu_bp_iters: int,
    cpu_osd_order: int,
    cpu_decoder_impl: str,
    gpu_bp_iters: int,
    ac_bp_iters: List[int],
    ac_kappa_by_p: Dict[str, float],
    decoder_mode: str,
):


    if not ac_kappa_by_p:
        return None, {}

    active_bp_iters = ac_bp_iters if benchmark_mode == "paper_ac" else [gpu_bp_iters]
    cpu_name = make_cpu_decoder_name(cpu_bp_iters, cpu_osd_order, impl=cpu_decoder_impl)
    task_decoder_names_by_p: Dict[str, List[str]] = {}
    task_decoder_metadata: Dict[str, Dict[str, object]] = {}

    for p in ps:

        key = p_key(p)
        names: List[str] = []
        if decoder_mode in ("both", "osd_only"):
            names.append(cpu_name)
        if decoder_mode in ("both", "ac_only"):
            kappa = ac_kappa_by_p[key]
            for bp_iter in active_bp_iters:
                name = make_gpu_decoder_name(bp_iters=bp_iter, stage2_kappa=kappa)
                names.append(name)
                task_decoder_metadata[name] = {
                    "ac_kappa": kappa,
                    "ac_kappa_mode": "by_p",
                    "decoder_group": make_gpu_decoder_group_name(bp_iter),
                }
        task_decoder_names_by_p[key] = names

    return task_decoder_names_by_p, task_decoder_metadata


def run_simulation(                                                                         # 运行 Sinter benchmark。
    code_keys: List[str],
    ps: List[float],
    logical_basis: str,
    circuit_source: str,
    idle_noise_mode: str,
    num_workers: int,
    max_shots: int,
    max_errors: int,
    benchmark_mode: str,
    cpu_bp_iters: int,
    cpu_osd_order: int,
    cpu_decoder_impl: str,
    gpu_bp_iters: int,
    gpu_stage2_k: int,
    ac_bp_iters: List[int],
    ac_kappas: List[float],
    ac_kappa_by_p: Dict[str, float],
    resume_csv_path: str,
    timing_log_dir: str,
    decoder_mode: str,
):




    code_names = ", ".join(BB_CODES[key].name for key in code_keys)                         # 列出脚本支持的 BBCode 参数集合。
    print("=========================================================")
    print(f"START Sinter benchmark (BB Codes: {code_names})")
    print(f"Benchmark mode: {benchmark_mode}")
    print(f"Physical error rates: {ps}")
    print(f"Logical basis mode: {logical_basis}")
    print(f"Circuit source: {circuit_source}")
    print(f"Idle noise mode: {idle_noise_mode}")
    print(f"Decoder mode: {decoder_mode}")
    print("=========================================================")


    custom_decoders = build_custom_decoders(
        benchmark_mode=benchmark_mode,
        cpu_bp_iters=cpu_bp_iters,
        cpu_osd_order=cpu_osd_order,
        cpu_decoder_impl=cpu_decoder_impl,
        gpu_bp_iters=gpu_bp_iters,                                                          # gpu_bp_iters 是当前 benchmark 使用的解码器对象。
        gpu_stage2_k=gpu_stage2_k,                                                          # gpu_stage2_k 是当前 benchmark 使用的解码器对象。
        ac_bp_iters=ac_bp_iters,
        ac_kappas=ac_kappas,
        ac_kappa_by_p=ac_kappa_by_p,
        timing_log_dir=timing_log_dir,
        decoder_mode=decoder_mode,
    )
    print("Decoders:")

    task_decoder_names_by_p, task_decoder_metadata = build_task_decoder_selection_by_p(
        ps=ps,
        benchmark_mode=benchmark_mode,
        cpu_bp_iters=cpu_bp_iters,
        cpu_osd_order=cpu_osd_order,
        cpu_decoder_impl=cpu_decoder_impl,
        gpu_bp_iters=gpu_bp_iters,                                                          # gpu_bp_iters 是当前 benchmark 使用的解码器对象。
        ac_bp_iters=ac_bp_iters,
        ac_kappa_by_p=ac_kappa_by_p,
        decoder_mode=decoder_mode,
    )
    for name in custom_decoders:
        print(f"   - {name}")
    if ac_kappa_by_p:
        print("AC kappa by p:")
        for p in ps:
            print(f"   p={p_key(p)} -> kappa={ac_kappa_by_p[p_key(p)]}")


    samples = sinter.collect(                                                               # 启动 Sinter 采样统计。
        num_workers=num_workers,
        max_shots=max_shots,                                                                # 保存 max_shots，表示本次采样或解码的 syndrome 样本数量/编号。
        max_errors=max_errors,
        tasks=generate_bb_code_tasks(                                                       # 保存 tasks，用于 benchmark 的采样和解码流程。
            code_keys=code_keys,
            ps=ps,
            logical_basis=logical_basis,
            circuit_source=circuit_source,                                                  # circuit_source 参与 stim 电路 detector/observable 构造。
            idle_noise_mode=idle_noise_mode,
            task_decoder_names_by_p=task_decoder_names_by_p,
            task_decoder_metadata=task_decoder_metadata,
        ),
        decoders=None if task_decoder_names_by_p is not None else list(custom_decoders.keys()),
        custom_decoders=custom_decoders,
        print_progress=True,
        save_resume_filepath=resume_csv_path,
    )
    return samples


def plot_results_with_throughput(samples, title_suffix, filename):                          # 绘制错误率和吞吐率。

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    ler_data = defaultdict(lambda: {"x": [], "y": [], "yerr": []})

    for stat in samples:

        decoder_label = stat.json_metadata.get("decoder_group", stat.decoder)
        decoder = f"{decoder_label} {stat.json_metadata['code']}"
        p = stat.json_metadata["p"]
        d = stat.json_metadata["d"]


        ler = stat.errors / (stat.shots * d) if stat.shots > 0 and d > 0 else 0.0


        per_shot_fail = stat.errors / stat.shots if stat.shots > 0 else 0.0                 # 保存 per_shot_fail，表示本次采样或解码的 syndrome 样本数量/编号。
        per_shot_std = (per_shot_fail * (1 - per_shot_fail) / stat.shots) ** 0.5 if stat.shots > 0 else 0.0 # 保存 per_shot_std，表示本次采样或解码的 syndrome 样本数量/编号。
        ler_std = per_shot_std / d if d > 0 else 0.0

        ler_data[decoder]["x"].append(p)
        ler_data[decoder]["y"].append(ler)
        ler_data[decoder]["yerr"].append(ler_std)

    for decoder, data in ler_data.items():
        idx = np.argsort(data["x"])                                                         # 保存 idx，用于有限几何 incidence 矩阵构造。
        x_sorted = np.array(data["x"])[idx]
        y_sorted = np.array(data["y"])[idx]
        yerr_sorted = np.array(data["yerr"])[idx]
        marker = "o" if "GPU" in decoder else "s"
        ax1.errorbar(
            x_sorted,
            y_sorted,
            yerr=yerr_sorted,
            marker=marker,
            label=decoder,
            linewidth=1.8,
            capsize=3,
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.grid(which="both", ls="--", alpha=0.5)
    ax1.set_title(f"Logical Error Rate - {title_suffix}")
    ax1.set_xlabel("Physical Error Rate (p)")
    ax1.set_ylabel("Logical Error Rate (per round)")
    ax1.legend(fontsize=8)

    throughput_data = defaultdict(lambda: {"x": [], "y": []})
    for stat in samples:

        decoder_label = stat.json_metadata.get("decoder_group", stat.decoder)
        decoder = f"{decoder_label} {stat.json_metadata['code']}"
        p = stat.json_metadata["p"]
        throughput = stat.shots / stat.seconds if stat.seconds > 0 else 0.0
        throughput_data[decoder]["x"].append(p)
        throughput_data[decoder]["y"].append(throughput)

    for decoder, data in throughput_data.items():
        idx = np.argsort(data["x"])                                                         # 保存 idx，用于有限几何 incidence 矩阵构造。
        x_sorted = np.array(data["x"])[idx]
        y_sorted = np.array(data["y"])[idx]
        marker = "o" if "GPU" in decoder else "s"
        ax2.plot(x_sorted, y_sorted, marker=marker, label=decoder, linewidth=1.8)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.grid(which="both", ls="--", alpha=0.5)
    ax2.set_title("Decoder Callback Throughput (Shots / sec)")
    ax2.set_xlabel("Physical Error Rate (p)")
    ax2.set_ylabel("Throughput (shots/s)")
    ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close(fig)


def write_callback_summary(samples, out_csv: str):

    rows = []
    for stat in samples:
        rows.append(
            {
                "decoder": stat.decoder,
                "code": stat.json_metadata.get("code"),
                "code_key": stat.json_metadata.get("code_key"),
                "p": stat.json_metadata.get("p"),
                "d": stat.json_metadata.get("d"),
                "logical_basis": stat.json_metadata.get("logical_basis"),
                "circuit_source": stat.json_metadata.get("circuit_source"),
                "idle_noise_mode": stat.json_metadata.get("idle_noise_mode"),
                "ac_kappa": stat.json_metadata.get("ac_kappa"),
                "ac_kappa_mode": stat.json_metadata.get("ac_kappa_mode"),
                "decoder_group": stat.json_metadata.get("decoder_group"),
                "shots": stat.shots,
                "errors": stat.errors,
                "discards": stat.discards,
                "logical_error_rate_per_shot": (stat.errors / stat.shots if stat.shots > 0 else 0.0),
                "logical_error_rate_per_round": (
                    stat.errors / (stat.shots * stat.json_metadata.get("d", 1)) if stat.shots > 0 else 0.0
                ),
                "seconds_callback_total": stat.seconds,
                "throughput_shots_per_sec_callback_total": (stat.shots / stat.seconds if stat.seconds > 0 else 0.0),
            }
        )
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["decoder"])
        writer.writeheader()
        writer.writerows(rows)


def clear_timing_logs(log_dir: str):


    os.makedirs(log_dir, exist_ok=True)
    for path in glob.glob(os.path.join(log_dir, "*_timing_*.jsonl")):
        os.remove(path)


def summarize_timing_logs(log_dir: str):                                                    # 汇总 timing 日志。

    records = []
    for path in glob.glob(os.path.join(log_dir, "*_timing_*.jsonl")):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()                                                         # 解析 alist 文件中的度数和邻接表。
                if line:
                    records.append(json.loads(line))
    if not records:
        return [], []

    aggregate = {}
    for r in records:

        key = (r.get("decoder"), r.get("num_dets"), r.get("num_obs"), r.get("num_errors"))
        if key not in aggregate:
            aggregate[key] = {
                "decoder": r.get("decoder"),
                "num_dets": r.get("num_dets"),
                "num_obs": r.get("num_obs"),
                "num_errors": r.get("num_errors"),
                "calls": 0,
                "shots": 0,
                "seconds_init": 0.0,
                "seconds_read_input": 0.0,
                "seconds_core_decode_only": 0.0,
                "seconds_observable_projection": 0.0,
                "seconds_core_total": 0.0,
                "seconds_write_output": 0.0,
                "seconds_callback_total": 0.0,
                "seconds_non_core_total": 0.0,
                "num_bp_converged": 0,
                "num_bp_failed": 0,
                "seconds_bp": 0.0,
                "seconds_bp_projection": 0.0,
                "seconds_compact": 0.0,
                "seconds_ac_init": 0.0,
                "seconds_stage1_batch": 0.0,
                "seconds_stage2_batch": 0.0,
                "seconds_cluster_collect": 0.0,
                "seconds_stage3": 0.0,
                "seconds_zero_cluster_fallback": 0.0,
                "num_ac_microbatches": 0,
                "total_clusters": 0,
                "total_cluster_rows": 0,
                "total_cluster_cols": 0,
                "num_zero_cluster_failed_shots": 0,
                "num_stage3_too_large": 0,
                "num_stage3_not_reduced": 0,
                "num_stage3_k_limit": 0,
                "num_stage3_other_status": 0,
                "max_clusters_per_failed_shot": 0,
                "max_cluster_rows": 0,
                "max_cluster_cols": 0,
                "num_stage3_flat_launches": 0,
                "max_flat_clusters_per_stage3_launch": 0,
                "resolved_stage2_K": 0,
            }
        a = aggregate[key]                                                                  # 保存 a，用于拼接量子码校验矩阵块。

        a["calls"] += 1                                                                     # 保存 a，用于拼接量子码校验矩阵块。
        a["shots"] += int(r.get("num_shots", 0))                                            # 保存 a，用于拼接量子码校验矩阵块。
        a["seconds_init"] += float(r.get("init_seconds", 0.0))                              # 保存 a，用于拼接量子码校验矩阵块。
        a["seconds_read_input"] += float(r.get("read_seconds", 0.0))                        # 保存 a，用于拼接量子码校验矩阵块。
        a["seconds_core_decode_only"] += float(r.get("core_decode_seconds", 0.0))           # 保存 a，用于拼接量子码校验矩阵块。
        a["seconds_observable_projection"] += float(r.get("observables_projection_seconds", 0.0)) # 保存 a，用于拼接量子码校验矩阵块。
        a["seconds_core_total"] += float(r.get("core_total_seconds", r.get("core_decode_seconds", 0.0))) # 保存 a，用于拼接量子码校验矩阵块。
        a["seconds_write_output"] += float(r.get("write_seconds", 0.0))                     # 保存 a，用于拼接量子码校验矩阵块。
        a["seconds_callback_total"] += float(r.get("callback_seconds", 0.0))                # 保存 a，用于拼接量子码校验矩阵块。
        a["seconds_non_core_total"] += float(r.get("non_core_seconds", 0.0))                # 保存 a，用于拼接量子码校验矩阵块。
        a["num_bp_converged"] += int(r.get("num_bp_converged", 0))                          # 保存 a，用于拼接量子码校验矩阵块。
        a["num_bp_failed"] += int(r.get("num_bp_failed", 0))                                # 保存 a，用于拼接量子码校验矩阵块。
        for f in [

            "seconds_bp", "seconds_bp_projection", "seconds_compact", "seconds_ac_init",
            "seconds_stage1_batch", "seconds_stage2_batch", "seconds_cluster_collect",
            "seconds_stage3", "seconds_zero_cluster_fallback",
        ]:
            a[f] += float(r.get(f, 0.0))                                                    # 保存 a，用于拼接量子码校验矩阵块。
        for f in [

            "num_ac_microbatches", "total_clusters", "total_cluster_rows", "total_cluster_cols",
            "num_zero_cluster_failed_shots", "num_stage3_too_large", "num_stage3_not_reduced",
            "num_stage3_k_limit", "num_stage3_other_status",
            "num_stage3_flat_launches",
        ]:
            a[f] += int(r.get(f, 0))                                                        # 保存 a，用于拼接量子码校验矩阵块。
        a["resolved_stage2_K"] = max(a["resolved_stage2_K"], int(r.get("resolved_stage2_K", 0))) # 保存 a，用于拼接量子码校验矩阵块。
        a["max_clusters_per_failed_shot"] = max(a["max_clusters_per_failed_shot"], int(r.get("max_clusters_per_failed_shot", 0))) # 保存 a，用于拼接量子码校验矩阵块。
        a["max_cluster_rows"] = max(a["max_cluster_rows"], int(r.get("max_cluster_rows", 0))) # 保存 a，用于拼接量子码校验矩阵块。
        a["max_cluster_cols"] = max(a["max_cluster_cols"], int(r.get("max_cluster_cols", 0))) # 保存 a，用于拼接量子码校验矩阵块。
        a["max_flat_clusters_per_stage3_launch"] = max(a["max_flat_clusters_per_stage3_launch"], int(r.get("max_flat_clusters_per_stage3_launch", 0))) # 保存 a，用于拼接量子码校验矩阵块。

    rows = list(aggregate.values())
    for row in rows:

        row["throughput_shots_per_sec_callback_total"] = (
            row["shots"] / row["seconds_callback_total"] if row["seconds_callback_total"] > 0 else 0.0
        )
        row["throughput_shots_per_sec_core_total"] = (
            row["shots"] / row["seconds_core_total"] if row["seconds_core_total"] > 0 else 0.0
        )
        row["throughput_shots_per_sec_core_decode_only"] = (
            row["shots"] / row["seconds_core_decode_only"] if row["seconds_core_decode_only"] > 0 else 0.0
        )
        row["bp_converged_rate"] = (                                                        # 统计本批 shot 中 BP 单独收敛的比例。
            row["num_bp_converged"] / row["shots"] if row["shots"] > 0 else 0.0
        )
        row["bp_failed_rate"] = (                                                           # 统计本批 shot 中需要进入 AC 的比例。
            row["num_bp_failed"] / row["shots"] if row["shots"] > 0 else 0.0
        )
        row["mean_clusters_per_failed_shot"] = (
            row["total_clusters"] / row["num_bp_failed"] if row["num_bp_failed"] > 0 else 0.0
        )
        row["mean_cluster_rows"] = (
            row["total_cluster_rows"] / row["total_clusters"] if row["total_clusters"] > 0 else 0.0
        )
        row["mean_cluster_cols"] = (
            row["total_cluster_cols"] / row["total_clusters"] if row["total_clusters"] > 0 else 0.0
        )
        row["stage_timed_seconds_total"] = sum(float(row.get(f, 0.0)) for f in [
            "seconds_bp", "seconds_bp_projection", "seconds_compact", "seconds_ac_init",
            "seconds_stage1_batch", "seconds_stage2_batch", "seconds_cluster_collect",
            "seconds_stage3", "seconds_zero_cluster_fallback",
        ])
    return records, rows


def write_timing_summaries(log_dir: str, raw_csv: str, summary_csv: str):

    records, summary_rows = summarize_timing_logs(log_dir)
    if records:
        raw_fields = sorted({k for r in records for k in r.keys()})
        with open(raw_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=raw_fields)
            writer.writeheader()
            writer.writerows(records)
    if summary_rows:
        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
    return summary_rows


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Timed BB Code Sinter Benchmark with CPU/GPU decoder breakdown")
    parser.add_argument("--benchmark-mode", type=str, default="custom", choices=["custom", "paper_ac"])  # 命令行参数。
    parser.add_argument("--cpu-decoder-impl", type=str, default="timed", choices=["library", "timed"],  # 命令行参数。
                        help="CPU OSD 实现：library=直接使用 ldpc 自带 SinterBpOsdDecoder；timed=使用可拆时包装器")
    parser.add_argument("--decoder-mode", type=str, default="both", choices=["both", "ac_only", "osd_only"],  # 命令行参数。
                        help="选择只跑 AC、只跑 OSD，或两者都跑")
    parser.add_argument("--codes", type=str, default="144", help="逗号分隔，可选: 72,90,108,144,288")  # 命令行参数。
    parser.add_argument("--ps", type=str, default=None, help="自定义物理错误率列表，如 0.0005,0.001,0.003")  # 命令行参数。
    parser.add_argument("--p-min", type=float, default=5e-4)                                # 命令行参数。
    parser.add_argument("--p-max", type=float, default=1e-3)                                # 命令行参数。
    parser.add_argument("--num-p", type=int, default=2)                                     # 命令行参数。
    parser.add_argument("--logical-basis", type=str, default="auto", choices=["auto", "generic", "paper144"])  # 命令行参数。
    parser.add_argument(                                                                    # 命令行参数。
        "--circuit-source",
        type=str,
        default="ours",
        choices=["ours", "gong"],
        help="Choose circuit builder: ours uses this script; gong uses python/gong_src/build_circuit.py.",
    )
    parser.add_argument(                                                                    # 命令行参数。
        "--idle-noise-mode",
        type=str,
        default="full",
        choices=["full", "none", "no_mr_timestep_idle"],
        help="Idle noise mode for --circuit-source=ours. Ignored for Gong circuits.",
    )
    parser.add_argument("--num-workers", type=int, default=4)                               # 命令行参数。
    parser.add_argument("--max-shots", type=int, default=2000)                              # 命令行参数。
    parser.add_argument("--max-errors", type=int, default=30)                               # 命令行参数。
    parser.add_argument("--cpu-bp-iters", type=int, default=None)                           # 命令行参数。
    parser.add_argument("--cpu-osd-order", type=int, default=None)                          # 命令行参数。
    parser.add_argument("--gpu-bp-iters", type=int, default=None)                           # 命令行参数。
    parser.add_argument("--gpu-stage2-k", type=int, default=None)                           # 命令行参数。
    parser.add_argument("--ac-bp-iters", type=str, default=None, help="paper_ac 模式下 AC 的 BP 轮数列表，如 9,19,29")  # 命令行参数。
    parser.add_argument("--ac-kappas", type=str, default=None, help="AC κ 列表，如 0,0.01,0.02；custom 模式下也会生效")  # 命令行参数。
    parser.add_argument("--clear-resume", action="store_true", help="启动前删除 resume CSV；默认保留以便长跑断点续跑")  # 命令行参数。
    parser.add_argument(                                                                    # 命令行参数。
        "--ac-kappa-by-p",
        type=str,
        default=None,
        help="Per-p AC kappa map, e.g. 0.006=0,0.005=0.01,0.003=0.02. Overrides --ac-kappas.",
    )
    parser.add_argument("--tag", type=str, default="")                                      # 命令行参数。
    parser.add_argument(                                                                    # 命令行参数。
        "--results-root",
        type=str,
        default="test_results",
        help="Root directory for benchmark outputs. Defaults to test_results/<tag-or-run-name>/.",
    )
    parser.add_argument("--resume-csv", type=str, default=None)                             # 命令行参数。
    parser.add_argument("--timing-log-dir", type=str, default=None)                         # 命令行参数。
    parser.add_argument("--figure", type=str, default=None)                                 # 命令行参数。
    args = parser.parse_args()

    defaults = benchmark_defaults(args.benchmark_mode)
    code_keys = parse_codes(args.codes)
    ps = parse_ps(args.ps, args.p_min, args.p_max, args.num_p)


    cpu_bp_iters = defaults["cpu_bp_iters"] if args.cpu_bp_iters is None else args.cpu_bp_iters
    cpu_osd_order = defaults["cpu_osd_order"] if args.cpu_osd_order is None else args.cpu_osd_order
    gpu_bp_iters = defaults["ac_bp_iters"][0] if args.gpu_bp_iters is None else args.gpu_bp_iters # gpu_bp_iters 是当前 benchmark 使用的解码器对象。
    gpu_stage2_k = 0 if args.gpu_stage2_k is None else args.gpu_stage2_k                    # gpu_stage2_k 是当前 benchmark 使用的解码器对象。
    ac_bp_iters = parse_int_list(args.ac_bp_iters, defaults["ac_bp_iters"])
    ac_kappas = parse_float_list(args.ac_kappas, defaults["ac_kappas"])
    ac_kappa_by_p = parse_p_kappa_map(args.ac_kappa_by_p)
    validate_p_kappa_map(ps, ac_kappa_by_p)


    code_tag = "_".join(code_keys)
    run_tag = f"_{args.tag}" if args.tag else ""
    run_name = f"{code_tag}_{args.benchmark_mode}{run_tag}"
    result_subdir = args.tag if args.tag else run_name
    if result_subdir in {"", ".", ".."} or any(sep and sep in result_subdir for sep in (os.sep, os.altsep)):
        raise ValueError("--tag must be a simple directory name without path separators.")
    output_dir = os.path.join(args.results_root, result_subdir)
    os.makedirs(output_dir, exist_ok=True)

    def output_path(default_name: str, override: Optional[str] = None) -> str:

        if override:
            return override if os.path.isabs(override) else os.path.join(output_dir, override)
        return os.path.join(output_dir, default_name)

    resume_csv = output_path(f"bbcode_{run_name}.csv", args.resume_csv)
    timing_log_dir = output_path(f"timing_logs_{run_name}", args.timing_log_dir)
    os.makedirs(os.path.dirname(os.path.abspath(resume_csv)), exist_ok=True)

    os.environ["BPTAC_TIMING_LOG_DIR"] = os.path.abspath(timing_log_dir)
    os.makedirs(timing_log_dir, exist_ok=True)
    print(f"output dir: {os.path.abspath(output_dir)}")
    print(f"timing log dir: {os.path.abspath(timing_log_dir)}")
    figure = output_path(f"BBCode_{run_name}.png", args.figure)
    os.makedirs(os.path.dirname(os.path.abspath(figure)), exist_ok=True)


    if args.clear_resume and os.path.exists(resume_csv):
        os.remove(resume_csv)
    clear_timing_logs(timing_log_dir)

    samples = run_simulation(
        code_keys=code_keys,
        ps=ps,
        logical_basis=args.logical_basis,
        circuit_source=args.circuit_source,                                                 # circuit_source 参与 stim 电路 detector/observable 构造。
        idle_noise_mode=args.idle_noise_mode,
        num_workers=args.num_workers,
        max_shots=args.max_shots,                                                           # 保存 max_shots，表示本次采样或解码的 syndrome 样本数量/编号。
        max_errors=args.max_errors,
        benchmark_mode=args.benchmark_mode,
        cpu_bp_iters=cpu_bp_iters,
        cpu_osd_order=cpu_osd_order,
        cpu_decoder_impl=args.cpu_decoder_impl,
        gpu_bp_iters=gpu_bp_iters,                                                          # gpu_bp_iters 是当前 benchmark 使用的解码器对象。
        gpu_stage2_k=gpu_stage2_k,                                                          # gpu_stage2_k 是当前 benchmark 使用的解码器对象。
        ac_bp_iters=ac_bp_iters,
        ac_kappas=ac_kappas,
        ac_kappa_by_p=ac_kappa_by_p,
        resume_csv_path=resume_csv,
        timing_log_dir=timing_log_dir,
        decoder_mode=args.decoder_mode,
    )


    title_suffix = ", ".join(BB_CODES[key].name for key in code_keys)                       # 列出脚本支持的 BBCode 参数集合。
    plot_results_with_throughput(samples, title_suffix=title_suffix, filename=figure)

    callback_csv = output_path(f"bbcode_{run_name}_callback_summary.csv")
    raw_timing_csv = output_path(f"bbcode_{run_name}_timing_raw.csv")
    timing_summary_csv = output_path(f"bbcode_{run_name}_timing_summary.csv")
    for out_file in (callback_csv, raw_timing_csv, timing_summary_csv):
        os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)

    write_callback_summary(samples, callback_csv)
    summary_rows = write_timing_summaries(timing_log_dir, raw_timing_csv, timing_summary_csv)

    print(f"\nFigure saved to {figure}")
    print(f"Callback summary saved to {callback_csv}")
    if summary_rows:
        print(f"Raw timing records saved to {raw_timing_csv}")
        print(f"Timing summary saved to {timing_summary_csv}")
        print("\n=== timing summary (decoder-only vs callback) ===")
        for row in summary_rows:
            print(row)
    else:
        print("No timing logs found; CPU/GPU timing summary was not written.")
