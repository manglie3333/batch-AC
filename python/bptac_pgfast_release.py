# ============================================================================
# Python 到 CUDA BP-AC 后端的调用封装。
# ============================================================================


from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
from typing import Any

import numpy as np




def _as_dense_i32(matrix: Any) -> np.ndarray:                                               # 把矩阵转为后端需要的连续 int32。
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()                                                           # 把稀疏矩阵展开成 dense 矩阵，便于传给 CUDA 后端。
    return np.ascontiguousarray(matrix, dtype=np.int32)




def _load_backend_library() -> ctypes.CDLL:                                                 # 加载 CUDA 后端动态库。
    explicit = os.environ.get("BPTAC_DLL_PATH")                                             # 优先读取用户指定的 BP-AC 后端库路径。
    candidates = []                                                                         # 收集可能的 CUDA 后端库文件名。
    if explicit:
        candidates.append(Path(explicit))

    here = Path(__file__).resolve().parent                                                  # 以当前脚本目录作为默认后端库搜索位置。
    for name in [
        "ac.dll",
        "bptac.dll",
        "ac_backend.dll",
        "ac_decoder.dll",
        "bptac_backend.dll",
        "libbptac.so",
        "libac_backend.so",
        "libac_decoder.so",
        "libbptac.dylib",
    ]:
        candidates.append(here / name)

    last_error = None                                                                       # 保留最后一次动态库加载失败原因，方便报错定位。
    for path in candidates:
        if not path.exists():
            continue
        try:
            return ctypes.CDLL(str(path))
        except OSError as exc:
            last_error = exc                                                                # 保留最后一次动态库加载失败原因，方便报错定位。

    searched = "\n".join(str(p) for p in candidates)                                        # 整理所有尝试过的后端库路径。

    msg = "Could not load BP-AC CUDA backend library. Set BPTAC_DLL_PATH to the compiled DLL/SO. Searched:\n" + searched # 把库加载失败原因和搜索路径写入异常信息。
    if last_error is not None:
        msg += f"\nLast load error: {last_error}"                                           # 把库加载失败原因和搜索路径写入异常信息。
    raise RuntimeError(msg)


class BPTACDecoder:                                                                         # GPU BP-AC Python 包装类。


    def __init__(self, H, L, eps, bp_iters: int = 30, stage2_K: int = 64):                  # 初始化 BP-AC 解码器，绑定 H、L、错误率和后端参数。

        self.H = _as_dense_i32(H)                                                           # 保存校验矩阵 H，行对应 detector，列对应可能错误。
        self.L = _as_dense_i32(L)                                                           # 保存 logical 矩阵 L，用于把错误预测投影到 observable。
        self.eps = np.ascontiguousarray(eps, dtype=np.float32)                              # 保存每个错误列的先验错误率，BP 用它初始化 LLR。
        self.m, self.n = self.H.shape                                                       # 记录 H 的 detector 数 m 和错误机制数 n。
        self.k = self.L.shape[0]                                                            # 记录 logical observable 数量。

        if self.L.shape[1] != self.n:                                                       # 检查 L 的错误列数是否与 H 一致。
            raise ValueError(f"L has incompatible shape {self.L.shape}; expected second dimension {self.n}")
        if self.eps.shape[0] != self.n:                                                     # 检查先验错误率数量是否与 H 的错误列数一致。
            raise ValueError(f"epsilon length {self.eps.shape[0]} does not match num_errors {self.n}")

        self.lib = _load_backend_library()                                                  # 加载 CUDA BP-AC 后端动态库。
        self._configure_c_api()

        self.ptr = self.lib.ac_create(                                                      # 创建后端解码器实例，并把 H、L、先验错误率交给 GPU 侧保存。
            ctypes.c_int(self.m),
            ctypes.c_int(self.n),
            ctypes.c_int(self.k),
            ctypes.c_int(int(bp_iters)),
            ctypes.c_int(int(stage2_K)),
            self.H.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            self.L.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            self.eps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if not self.ptr:
            raise RuntimeError("ac_create returned null pointer")

    def _configure_c_api(self) -> None:                                                     # 声明 Python 调 C 接口的参数类型。


        self.lib.ac_create.restype = ctypes.c_void_p                                        # 声明 C 接口返回值类型，保证 ctypes 正确解释后端结果。
        self.lib.ac_create.argtypes = [                                                     # 声明 C 接口参数类型，保证矩阵指针和维度按约定传入后端。
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.ac_destroy.restype = None                                                  # 声明 C 接口返回值类型，保证 ctypes 正确解释后端结果。
        self.lib.ac_destroy.argtypes = [ctypes.c_void_p]                                    # 声明 C 接口参数类型，保证矩阵指针和维度按约定传入后端。
        self.lib.ac_decode_batch.restype = None                                             # 声明 C 接口返回值类型，保证 ctypes 正确解释后端结果。
        self.lib.ac_decode_batch.argtypes = [                                               # 声明 C 接口参数类型，保证矩阵指针和维度按约定传入后端。
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        if hasattr(self.lib, "ac_get_last_stats"):

            self.lib.ac_get_last_stats.restype = ctypes.c_int                               # 声明 C 接口返回值类型，保证 ctypes 正确解释后端结果。
            self.lib.ac_get_last_stats.argtypes = [                                         # 声明 C 接口参数类型，保证矩阵指针和维度按约定传入后端。
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_longlong),
            ]
        if hasattr(self.lib, "ac_decode_one_debug_json"):

            self.lib.ac_decode_one_debug_json.restype = ctypes.c_int                        # 声明 C 接口返回值类型，保证 ctypes 正确解释后端结果。
            self.lib.ac_decode_one_debug_json.argtypes = [                                  # 声明 C 接口参数类型，保证矩阵指针和维度按约定传入后端。
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
            ]

    def decode_batch(self, syndromes) -> tuple[np.ndarray, np.ndarray]:                     # 批量 syndrome 解码。

        syndromes = np.ascontiguousarray(syndromes, dtype=np.int32)                         # 把一批 syndrome 整理成连续 int32 缓冲区，直接传给 CUDA。
        if syndromes.ndim != 2 or syndromes.shape[1] != self.m:                             # 检查 syndrome batch 形状是否与 H 的 detector 数匹配。
            raise ValueError(f"syndromes must have shape (num_shots, {self.m}); got {syndromes.shape}")
        num_shots = int(syndromes.shape[0])                                                 # 记录本批次要解码的 shot 数量。

        predictions = np.zeros((num_shots, self.k), dtype=np.int32)                         # 预分配 logical observable 预测结果矩阵。
        bp_status = np.zeros(num_shots, dtype=np.int32)                                     # 预分配 BP 是否收敛的状态数组。

        self.lib.ac_decode_batch(
            self.ptr,
            ctypes.c_int(num_shots),
            syndromes.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            predictions.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            bp_status.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        )
        return predictions, bp_status

    def decode_one_debug(self, syndrome, bp_top_count: int = 32, stage3_top_count: int = 50) -> dict:  # 单 syndrome 调试入口。
        if not hasattr(self.lib, "ac_decode_one_debug_json"):
            raise RuntimeError("Loaded BP-AC backend does not export ac_decode_one_debug_json; rebuild the DLL with the updated source.")
        syndrome = np.ascontiguousarray(syndrome, dtype=np.int32).reshape(-1)               # 把单个 syndrome 整理成 CUDA 调试接口需要的一维缓冲区。
        if syndrome.shape[0] != self.m:                                                     # 检查单个 syndrome 长度是否等于 detector 数 m。
            raise ValueError(f"syndrome must have length {self.m}; got {syndrome.shape[0]}")

        capacity = 1 << 20                                                                  # 给单 shot 调试 JSON 预留初始缓冲区。
        while True:
            buf = ctypes.create_string_buffer(capacity)                                     # 创建接收后端调试 JSON 的字符缓冲区。
            rc = self.lib.ac_decode_one_debug_json(                                         # 调用后端单 shot 调试接口，返回 BP/AC 中间轨迹。
                self.ptr,
                syndrome.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                ctypes.c_int(int(bp_top_count)),
                ctypes.c_int(int(stage3_top_count)),
                buf,
                ctypes.c_int(capacity),
            )
            if rc >= 0:                                                                     # 后端已成功写入调试 JSON，可以开始解析轨迹。
                payload = buf.value.decode("utf-8")                                         # 把后端返回的 UTF-8 JSON 字节流转成字符串。
                trace = json.loads(payload)                                                 # 解析调试轨迹，供 Python 侧检查 BP/AC 过程。
                if "error" in trace:
                    raise RuntimeError(trace["error"])
                return trace
            capacity = -int(rc)                                                             # 后端提示缓冲区不足时，按返回值扩大 JSON 缓冲区。

    def get_last_stats(self) -> dict[str, float | int]:                                     # 读取后端阶段统计。

        if not hasattr(self.lib, "ac_get_last_stats"):
            return {}
        seconds = (ctypes.c_double * 9)()                                                   # 接收后端各解码阶段耗时。
        counts = (ctypes.c_longlong * 15)()                                                 # 接收后端 cluster、失败状态和批处理规模统计。

        ok = self.lib.ac_get_last_stats(self.ptr, seconds, counts)                          # 从 CUDA 后端读取最近一次 batch 的统计信息。
        if not ok:
            return {}
        total_clusters = int(counts[1])                                                     # 取出本次 AC 阶段生成的 cluster 总数。

        num_bp_failed_proxy = None                                                          # 保留 BP 失败数量的兼容字段。

        return {
            "seconds_bp": float(seconds[0]),
            "seconds_bp_projection": float(seconds[1]),
            "seconds_compact": float(seconds[2]),
            "seconds_ac_init": float(seconds[3]),
            "seconds_stage1_batch": float(seconds[4]),
            "seconds_stage2_batch": float(seconds[5]),
            "seconds_cluster_collect": float(seconds[6]),
            "seconds_stage3": float(seconds[7]),
            "seconds_zero_cluster_fallback": float(seconds[8]),
            "num_ac_microbatches": int(counts[0]),
            "total_clusters": total_clusters,
            "total_cluster_rows": int(counts[2]),
            "total_cluster_cols": int(counts[3]),
            "num_zero_cluster_failed_shots": int(counts[4]),
            "num_stage3_too_large": int(counts[5]),
            "num_stage3_not_reduced": int(counts[6]),
            "num_stage3_k_limit": int(counts[7]),
            "num_stage3_other_status": int(counts[8]),
            "max_clusters_per_failed_shot": int(counts[9]),
            "max_cluster_rows": int(counts[10]),
            "max_cluster_cols": int(counts[11]),
            "num_stage3_flat_launches": int(counts[12]),
            "max_flat_clusters_per_stage3_launch": int(counts[13]),
            "resolved_stage2_K": int(counts[14]),
        }

    def __del__(self):

        ptr = getattr(self, "ptr", None)                                                    # 取出后端解码器句柄，释放时避免访问不存在的属性。
        lib = getattr(self, "lib", None)                                                    # 取出后端动态库对象，用于调用销毁接口。
        if ptr and lib:
            try:
                lib.ac_destroy(ptr)
            except Exception:
                pass
            self.ptr = None                                                                 # 释放后清空后端句柄，避免重复销毁。
