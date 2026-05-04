# ============================================================================
# 把 Stim 探测器错误模型转换成 H、L、错误先验概率。
# ============================================================================

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Tuple

import numpy as np
import stim
from scipy.sparse import csr_matrix


def dem_to_matrices(                                                                        # DEM 转 H/L/eps。
    dem: stim.DetectorErrorModel,
    *,
    dtype=np.int32,
) -> Tuple[csr_matrix, csr_matrix, np.ndarray]:


    error_map: Dict[Tuple[tuple, tuple], float] = defaultdict(float)

    for instruction in dem.flattened():                                                     # 遍历 DEM 中的错误机制。

        if instruction.type != "error":                                                     # 非 error 指令不产生矩阵列。
            continue

        p = instruction.args_copy()[0]                                                      # 读取该 DEM error instruction 的发生概率。
        dets_set = set()                                                                    # 收集该错误会触发的 detector 集合。
        obs_set = set()                                                                     # 收集该错误会翻转的 logical observable 集合。

        for target in instruction.targets_copy():


            if target.is_relative_detector_id():                                            # 该错误翻转 detector。
                target_set = dets_set                                                       # 当前 target 是 detector，把编号加入 H 的行集合。
            elif target.is_logical_observable_id():                                         # 该错误翻转 logical。
                target_set = obs_set                                                        # 当前 target 是 logical observable，把编号加入 L 的行集合。
            else:
                continue

            if target.val in target_set:
                target_set.remove(target.val)
            else:
                target_set.add(target.val)

        dets_tup = tuple(sorted(dets_set))                                                  # 把 detector 集合排序成稳定 key，用于合并相同 syndrome 模式的错误。
        obs_tup = tuple(sorted(obs_set))                                                    # 把 observable 集合排序成稳定 key，用于合并相同 logical 影响的错误。
        if not dets_tup and not obs_tup:

            continue



        p_prev = error_map[(dets_tup, obs_tup)]                                             # 合并同 detector/logical 效应的错误概率。
        error_map[(dets_tup, obs_tup)] = p_prev * (1 - p) + p * (1 - p_prev)                # 合并同 detector/logical 效应的错误概率。

    num_errors = len(error_map)                                                             # DEM 合并后的错误机制数量，对应 H/L 的列数。
    num_detectors = dem.num_detectors                                                       # stim DEM 中 detector 数量，对应 H 的行数。
    num_observables = dem.num_observables                                                   # stim DEM 中 logical observable 数量，对应 L 的行数。

    h_rows, h_cols = [], []                                                                 # 暂存 H 的稀疏坐标，表示错误列触发哪些 detector。
    l_rows, l_cols = [], []                                                                 # 暂存 L 的稀疏坐标，表示错误列翻转哪些 logical。
    priors = np.zeros(num_errors, dtype=np.float32)                                         # 保存每个合并错误列的先验概率。

    for col_idx, ((dets, obs), p) in enumerate(error_map.items()):


        priors[col_idx] = p                                                                 # 记录错误列先验概率。
        for detector in dets:
            h_rows.append(detector)                                                         # 该错误列作用到 detector。
            h_cols.append(col_idx)
        for observable in obs:
            l_rows.append(observable)                                                       # 该错误列作用到 logical。
            l_cols.append(col_idx)



    matrix_dtype = np.dtype(dtype)                                                          # 指定 H/L 矩阵的数据类型，后续转成后端需要的格式。
    H = csr_matrix(                                                                         # 构造 detector 校验矩阵 H。
        (np.ones(len(h_rows), dtype=matrix_dtype), (h_rows, h_cols)),
        shape=(num_detectors, num_errors),
        dtype=matrix_dtype,
    )
    L = csr_matrix(                                                                         # 构造 logical 效应矩阵 L。
        (np.ones(len(l_rows), dtype=matrix_dtype), (l_rows, l_cols)),
        shape=(num_observables, num_errors),
        dtype=matrix_dtype,
    )
    return H, L, priors
