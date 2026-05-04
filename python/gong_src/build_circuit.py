# ============================================================================
# 构造参考 BB-code 综合测量电路。
# ============================================================================

import stim
import numpy as np
from scipy.sparse import csc_matrix
from typing import List, FrozenSet, Dict




def build_circuit(code, A_list, B_list, p, num_repeat, z_basis=True, use_both=False, HZH=False):  # 构造参考综合测量电路。

    n = code.N                                                                              # n 表示样本数、码长或矩阵规模。
    a1, a2, a3 = A_list
    b1, b2, b3 = B_list

    def nnz(m):

        a, b = m.nonzero()
        return b[np.argsort(a)]

    A1, A2, A3 = nnz(a1), nnz(a2), nnz(a3)
    B1, B2, B3 = nnz(b1), nnz(b2), nnz(b3)

    A1_T, A2_T, A3_T = nnz(a1.T), nnz(a2.T), nnz(a3.T)
    B1_T, B2_T, B3_T = nnz(b1.T), nnz(b2.T), nnz(b3.T)


    X_check_offset = 0

    L_data_offset = n//2

    R_data_offset = n

    Z_check_offset = 3*n//2


    p_after_clifford_depolarization = p
    p_after_reset_flip_probability = p
    p_before_measure_flip_probability = p
    p_before_round_data_depolarization = p

    detector_circuit_str = ""                                                               # detector_circuit_str 参与 stim 电路 detector/observable 构造。
    for i in range(n//2):

        detector_circuit_str += f"DETECTOR rec[{-n//2+i}]\n"                                # detector_circuit_str 参与 stim 电路 detector/observable 构造。
    detector_circuit = stim.Circuit(detector_circuit_str)                                   # 创建 Stim 电路。

    detector_repeat_circuit_str = ""                                                        # detector_repeat_circuit_str 参与 stim 电路 detector/observable 构造。
    for i in range(n//2):

        detector_repeat_circuit_str += f"DETECTOR rec[{-n//2+i}] rec[{-n-n//2+i}]\n"        # detector_repeat_circuit_str 参与 stim 电路 detector/observable 构造。
    detector_repeat_circuit = stim.Circuit(detector_repeat_circuit_str)                     # 创建 Stim 电路。

    def append_blocks(circuit, repeat=False):


        if repeat:
            for i in range(n//2):

                circuit.append("X_ERROR", Z_check_offset + i, p_after_reset_flip_probability)  # 追加门、噪声、测量或 detector。
                if HZH:
                    circuit.append("X_ERROR", X_check_offset + i, p_after_reset_flip_probability)  # 追加门、噪声、测量或 detector。
                    circuit.append("H", [X_check_offset + i])                               # 追加门、噪声、测量或 detector。
                    circuit.append("DEPOLARIZE1", X_check_offset + i, p_after_clifford_depolarization)  # 追加门、噪声、测量或 detector。
                else:
                    circuit.append("Z_ERROR", X_check_offset + i, p_after_reset_flip_probability)  # 追加门、噪声、测量或 detector。

                circuit.append("DEPOLARIZE1", R_data_offset + i, p_before_round_data_depolarization)  # 追加门、噪声、测量或 detector。
        else:

            for i in range(n//2):
                circuit.append("H", [X_check_offset + i])                                   # 追加门、噪声、测量或 detector。
                if HZH:
                    circuit.append("DEPOLARIZE1", X_check_offset + i, p_after_clifford_depolarization)  # 追加门、噪声、测量或 detector。

        for i in range(n//2):

            circuit.append("CNOT", [R_data_offset + A1_T[i], Z_check_offset + i])           # 追加门、噪声、测量或 detector。
            circuit.append("DEPOLARIZE2", [R_data_offset + A1_T[i], Z_check_offset + i], p_after_clifford_depolarization)  # 追加门、噪声、测量或 detector。

            circuit.append("DEPOLARIZE1", L_data_offset + i, p_before_round_data_depolarization)  # 追加门、噪声、测量或 detector。


        circuit.append("TICK")                                                              # 追加门、噪声、测量或 detector。


        for i in range(n//2):

            circuit.append("CNOT", [X_check_offset + i, L_data_offset + A2[i]])             # 追加门、噪声、测量或 detector。
            circuit.append("DEPOLARIZE2", [X_check_offset + i, L_data_offset + A2[i]], p_after_clifford_depolarization)  # 追加门、噪声、测量或 detector。

            circuit.append("CNOT", [R_data_offset + A3_T[i], Z_check_offset + i])           # 追加门、噪声、测量或 detector。
            circuit.append("DEPOLARIZE2", [R_data_offset + A3_T[i], Z_check_offset + i], p_after_clifford_depolarization)  # 追加门、噪声、测量或 detector。


        circuit.append("TICK")                                                              # 追加门、噪声、测量或 detector。


        for i in range(n//2):

            circuit.append("CNOT", [X_check_offset + i, R_data_offset + B2[i]])             # 追加门、噪声、测量或 detector。
            circuit.append("DEPOLARIZE2", [X_check_offset + i, R_data_offset + B2[i]], p_after_clifford_depolarization)  # 追加门、噪声、测量或 detector。

            circuit.append("CNOT", [L_data_offset + B1_T[i], Z_check_offset + i])           # 追加门、噪声、测量或 detector。
            circuit.append("DEPOLARIZE2", [L_data_offset + B1_T[i], Z_check_offset + i], p_after_clifford_depolarization)  # 追加门、噪声、测量或 detector。


        circuit.append("TICK")                                                              # 追加门、噪声、测量或 detector。


        for i in range(n//2):

            circuit.append("CNOT", [X_check_offset + i, R_data_offset + B1[i]])             # 追加门、噪声、测量或 detector。
            circuit.append("DEPOLARIZE2", [X_check_offset + i, R_data_offset + B1[i]], p_after_clifford_depolarization)  # 追加门、噪声、测量或 detector。

            circuit.append("CNOT", [L_data_offset + B2_T[i], Z_check_offset + i])           # 追加门、噪声、测量或 detector。
            circuit.append("DEPOLARIZE2", [L_data_offset + B2_T[i], Z_check_offset + i], p_after_clifford_depolarization)  # 追加门、噪声、测量或 detector。


        circuit.append("TICK")                                                              # 追加门、噪声、测量或 detector。


        for i in range(n//2):

            circuit.append("CNOT", [X_check_offset + i, R_data_offset + B3[i]])             # 追加门、噪声、测量或 detector。
            circuit.append("DEPOLARIZE2", [X_check_offset + i, R_data_offset + B3[i]], p_after_clifford_depolarization)  # 追加门、噪声、测量或 detector。

            circuit.append("CNOT", [L_data_offset + B3_T[i], Z_check_offset + i])           # 追加门、噪声、测量或 detector。
            circuit.append("DEPOLARIZE2", [L_data_offset + B3_T[i], Z_check_offset + i], p_after_clifford_depolarization)  # 追加门、噪声、测量或 detector。


        circuit.append("TICK")                                                              # 追加门、噪声、测量或 detector。


        for i in range(n//2):

            circuit.append("CNOT", [X_check_offset + i, L_data_offset + A1[i]])             # 追加门、噪声、测量或 detector。
            circuit.append("DEPOLARIZE2", [X_check_offset + i, L_data_offset + A1[i]], p_after_clifford_depolarization)  # 追加门、噪声、测量或 detector。

            circuit.append("CNOT", [R_data_offset + A2_T[i], Z_check_offset + i])           # 追加门、噪声、测量或 detector。
            circuit.append("DEPOLARIZE2", [R_data_offset + A2_T[i], Z_check_offset + i], p_after_clifford_depolarization)  # 追加门、噪声、测量或 detector。


        circuit.append("TICK")                                                              # 追加门、噪声、测量或 detector。


        for i in range(n//2):

            circuit.append("CNOT", [X_check_offset + i, L_data_offset + A3[i]])             # 追加门、噪声、测量或 detector。
            circuit.append("DEPOLARIZE2", [X_check_offset + i, L_data_offset + A3[i]], p_after_clifford_depolarization)  # 追加门、噪声、测量或 detector。

            circuit.append("X_ERROR", Z_check_offset + i, p_before_measure_flip_probability)  # 追加门、噪声、测量或 detector。
            circuit.append("MR", [Z_check_offset + i])                                      # 追加门、噪声、测量或 detector。




        if z_basis:
            if repeat:
                circuit += detector_repeat_circuit                                          # circuit 参与 stim 电路 detector/observable 构造。
            else:
                circuit += detector_circuit                                                 # circuit 参与 stim 电路 detector/observable 构造。
        elif use_both and repeat:
            circuit += detector_repeat_circuit                                              # circuit 参与 stim 电路 detector/observable 构造。


        circuit.append("TICK")                                                              # 追加门、噪声、测量或 detector。


        for i in range(n//2):
            if HZH:
                circuit.append("H", [X_check_offset + i])                                   # 追加门、噪声、测量或 detector。
                circuit.append("DEPOLARIZE1", X_check_offset + i, p_after_clifford_depolarization)  # 追加门、噪声、测量或 detector。
                circuit.append("X_ERROR", X_check_offset + i, p_before_measure_flip_probability)  # 追加门、噪声、测量或 detector。
                circuit.append("MR", [X_check_offset + i])                                  # 追加门、噪声、测量或 detector。
            else:
                circuit.append("Z_ERROR", X_check_offset + i, p_before_measure_flip_probability)  # 追加门、噪声、测量或 detector。
                circuit.append("MRX", [X_check_offset + i])                                 # 追加门、噪声、测量或 detector。




        if not z_basis:
            if repeat:
                circuit += detector_repeat_circuit                                          # circuit 参与 stim 电路 detector/observable 构造。
            else:
                circuit += detector_circuit                                                 # circuit 参与 stim 电路 detector/observable 构造。
        elif use_both and repeat:
            circuit += detector_repeat_circuit                                              # circuit 参与 stim 电路 detector/observable 构造。


        circuit.append("TICK")                                                              # 追加门、噪声、测量或 detector。


    circuit = stim.Circuit()                                                                # 创建 Stim 电路。
    for i in range(n//2):
        circuit.append("R", X_check_offset + i)                                             # 追加门、噪声、测量或 detector。
        circuit.append("R", Z_check_offset + i)                                             # 追加门、噪声、测量或 detector。
        circuit.append("X_ERROR", X_check_offset + i, p_after_reset_flip_probability)       # 追加门、噪声、测量或 detector。
        circuit.append("X_ERROR", Z_check_offset + i, p_after_reset_flip_probability)       # 追加门、噪声、测量或 detector。
    for i in range(n):

        circuit.append("R" if z_basis else "RX", L_data_offset + i)                         # 追加门、噪声、测量或 detector。
        circuit.append("X_ERROR" if z_basis else "Z_ERROR", L_data_offset + i, p_after_reset_flip_probability)  # 追加门、噪声、测量或 detector。


    circuit.append("TICK")                                                                  # 追加门、噪声、测量或 detector。
    append_blocks(circuit, repeat=False)


    rep_circuit = stim.Circuit()                                                            # 创建 Stim 电路。

    append_blocks(rep_circuit, repeat=True)
    circuit += (num_repeat-1) * rep_circuit                                                 # circuit 参与 stim 电路 detector/observable 构造。

    for i in range(0, n):


        circuit.append("M" if z_basis else "MX", L_data_offset + i)                         # 追加门、噪声、测量或 detector。

    pcm = code.hz if z_basis else code.hx                                                   # pcm 是当前构码步骤使用的 0/1 矩阵。
    logical_pcm = code.lz if z_basis else code.lx
    stab_detector_circuit_str = ""                                                          # 累积稳定子 detector 的 stim 文本。
    for i, s in enumerate(pcm):
        nnz = np.nonzero(s)[0]                                                              # 统计稀疏矩阵或 detector 关系中的非零项。
        det_str = "DETECTOR"                                                                # 构造一条 DETECTOR 或 OBSERVABLE_INCLUDE 指令文本。
        for ind in nnz:
            det_str += f" rec[{-n+ind}]"                                                    # 构造一条 DETECTOR 或 OBSERVABLE_INCLUDE 指令文本。
        det_str += f" rec[{-n-n+i}]" if z_basis else f" rec[{-n-n//2+i}]"                   # 构造一条 DETECTOR 或 OBSERVABLE_INCLUDE 指令文本。
        det_str += "\n"                                                                     # 构造一条 DETECTOR 或 OBSERVABLE_INCLUDE 指令文本。
        stab_detector_circuit_str += det_str                                                # 累积稳定子 detector 的 stim 文本。
    stab_detector_circuit = stim.Circuit(stab_detector_circuit_str)                         # 创建 Stim 电路。
    circuit += stab_detector_circuit                                                        # circuit 参与 stim 电路 detector/observable 构造。

    log_detector_circuit_str = ""
    for i, l in enumerate(logical_pcm):
        nnz = np.nonzero(l)[0]                                                              # 统计稀疏矩阵或 detector 关系中的非零项。
        det_str = f"OBSERVABLE_INCLUDE({i})"                                                # 构造一条 DETECTOR 或 OBSERVABLE_INCLUDE 指令文本。
        for ind in nnz:
            det_str += f" rec[{-n+ind}]"                                                    # 构造一条 DETECTOR 或 OBSERVABLE_INCLUDE 指令文本。
        det_str += "\n"                                                                     # 构造一条 DETECTOR 或 OBSERVABLE_INCLUDE 指令文本。
        log_detector_circuit_str += det_str
    log_detector_circuit = stim.Circuit(log_detector_circuit_str)                           # 创建 Stim 电路。
    circuit += log_detector_circuit                                                         # circuit 参与 stim 电路 detector/observable 构造。

    return circuit

def dict_to_csc_matrix(elements_dict, shape):

    nnz = sum(len(v) for k, v in elements_dict.items())                                     # 统计稀疏矩阵或 detector 关系中的非零项。
    data = np.ones(nnz, dtype=np.uint8)                                                     # 构造 scipy 稀疏矩阵的坐标数组。
    row_ind = np.zeros(nnz, dtype=np.int64)                                                 # 构造 scipy 稀疏矩阵的坐标数组。
    col_ind = np.zeros(nnz, dtype=np.int64)                                                 # 构造 scipy 稀疏矩阵的坐标数组。
    i = 0
    for col, v in elements_dict.items():
        for row in v:
            row_ind[i] = row                                                                # 构造 scipy 稀疏矩阵的坐标数组。
            col_ind[i] = col                                                                # 构造 scipy 稀疏矩阵的坐标数组。
            i += 1
    return csc_matrix((data, (row_ind, col_ind)), shape=shape)

def dem_to_check_matrices(dem: stim.DetectorErrorModel, return_col_dict=False):             # DEM 转参考校验矩阵。


    DL_ids: Dict[str, int] = {}                                                             # 给 detector/logical 组合分配压缩后的错误列编号。
    L_map: Dict[int, FrozenSet[int]] = {}
    priors_dict: Dict[int, float] = {}

    def handle_error(prob: float, detectors: List[int], observables: List[int]) -> None:

        dets = frozenset(detectors)                                                         # 把 detector 集合固定成可哈希 key。
        obs = frozenset(observables)                                                        # 把 logical observable 集合固定成可哈希 key。
        key = " ".join([f"D{s}" for s in sorted(dets)] + [f"L{s}" for s in sorted(obs)])    # 把 detector 与 logical 集合编码成合并错误机制的 key。

        if key not in DL_ids:
            DL_ids[key] = len(DL_ids)                                                       # 给 detector/logical 组合分配压缩后的错误列编号。
            priors_dict[DL_ids[key]] = 0.0

        hid = DL_ids[key]                                                                   # 给 detector/logical 组合分配压缩后的错误列编号。
        L_map[hid] = obs                                                                    # 记录该错误机制会翻转的 logical 集合。


        priors_dict[hid] += prob                                                            # 保存 priors_dict，表示错误列先验概率。

    for instruction in dem.flattened():                                                     # 遍历 DEM 中的错误机制。

        if instruction.type == "error":                                                     # DEM error 指令会产生 H/L 中的一列错误机制。
            dets: List[int] = []
            frames: List[int] = []
            t: stim.DemTarget
            p = instruction.args_copy()[0]                                                  # 读取当前 DEM error 指令的发生概率。
            for t in instruction.targets_copy():
                if t.is_relative_detector_id():
                    dets.append(t.val)
                elif t.is_logical_observable_id():
                    frames.append(t.val)
            handle_error(p, dets, frames)
        elif instruction.type == "detector":                                                # 记录 detector 坐标或编号偏移。
            pass
        elif instruction.type == "logical_observable":                                      # 记录 logical observable 编号偏移。
            pass
        else:
            raise NotImplementedError()

    check_matrix = dict_to_csc_matrix({v: [int(s[1:]) for s in k.split(" ") if s.startswith("D")] # check_matrix 是当前构码步骤使用的 0/1 矩阵。
                                       for k, v in DL_ids.items()},
                                      shape=(dem.num_detectors, len(DL_ids)))
    observables_matrix = dict_to_csc_matrix(L_map, shape=(dem.num_observables, len(DL_ids))) # 保存 observables_matrix，用于和真实 logical observable 比较逻辑错误。
    priors = np.zeros(len(DL_ids))                                                          # 保存 priors，表示错误列先验概率。
    for i, p in priors_dict.items():
        priors[i] = p                                                                       # 保存 priors，表示错误列先验概率。

    if return_col_dict:

        return check_matrix, observables_matrix, priors, DL_ids
    return check_matrix, observables_matrix, priors
