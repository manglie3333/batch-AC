# ============================================================================
# CPU BP-OSD 对照解码器封装。
# ============================================================================

import json
import os
import pathlib
import time
from typing import Dict

import numpy as np
import sinter
import stim
from scipy.sparse import csr_matrix


from dem_utils import dem_to_matrices

try:

    from ldpc.bposd_decoder import BpOsdDecoder
except Exception:
    try:

        from ldpc import BpOsdDecoder
    except Exception as exc:
        raise ImportError(
            "无法导入 ldpc 的 BpOsdDecoder。请确认当前环境已安装支持 bposd 的 ldpc 版本。"
        ) from exc


class SinterTimedBpOsdDecoder(sinter.Decoder):                                              # Sinter 调用的 CPU BP-OSD 解码器。

    def __init__(
        self,
        max_iter: int = 30,
        bp_method: str = "ms",
        ms_scaling_factor: float = 0.625,
        schedule: str = "parallel",
        omp_thread_count: int = 1,
        serial_schedule_order=None,
        osd_method: str = "osd_cs",
        osd_order: int = 0,
        timing_log_dir: str | None = None,
        decoder_label: str = "BP-OSD (CPU)",
    ):
        self.max_iter = max_iter                                                            # BP-OSD 适配器保存 BP 最大迭代轮数。
        self.bp_method = bp_method                                                          # BP-OSD 适配器保存 BP 消息更新方法。
        self.ms_scaling_factor = ms_scaling_factor                                          # BP-OSD 适配器保存 min-sum 缩放系数。
        self.schedule = schedule                                                            # BP-OSD 适配器保存消息更新调度方式。
        self.omp_thread_count = omp_thread_count
        self.serial_schedule_order = serial_schedule_order                                  # BP-OSD 适配器保存串行调度顺序。
        self.osd_method = osd_method                                                        # BP-OSD 适配器保存 OSD 后处理方法。
        self.osd_order = osd_order                                                          # BP-OSD 适配器保存 OSD 搜索阶数。
        self.timing_log_dir = timing_log_dir
        self.decoder_label = decoder_label
        self._decoder_cache: Dict[str, dict] = {}

    def _append_timing_record(self, record: dict) -> None:                                  # 写入 timing JSONL。

        if not self.timing_log_dir:
            return
        os.makedirs(self.timing_log_dir, exist_ok=True)
        path = os.path.join(self.timing_log_dir, f"cpu_timing_{os.getpid()}.jsonl")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _build_cached_backend(self, dem_path_str: str) -> dict:

        dem = stim.DetectorErrorModel.from_file(dem_path_str)                               # 保存 dem，用于从 stim 模型构造 H、L 和先验概率。
        H, L, priors = dem_to_matrices(dem, dtype=np.uint8)
        H = H.astype(np.uint8, copy=False)                                                  # 保存 detector-error 校验矩阵 H。
        L = L.astype(np.uint8, copy=False)                                                  # 保存 error-logical 映射矩阵 L。
        bposd = BpOsdDecoder(                                                               # 准备或取出 CPU BP-OSD 对照解码器。
            H,
            error_channel=list(priors),                                                     # 把 DEM 先验概率传给 BP-OSD。
            max_iter=self.max_iter,                                                         # BP-OSD 适配器保存 BP 最大迭代轮数。
            bp_method=self.bp_method,                                                       # BP-OSD 适配器保存 BP 消息更新方法。
            ms_scaling_factor=self.ms_scaling_factor,                                       # BP-OSD 适配器保存 min-sum 缩放系数。
            schedule=self.schedule,                                                         # BP-OSD 适配器保存消息更新调度方式。
            omp_thread_count=self.omp_thread_count,
            serial_schedule_order=self.serial_schedule_order,                               # BP-OSD 适配器保存串行调度顺序。
            osd_method=self.osd_method,                                                     # BP-OSD 适配器保存 OSD 后处理方法。
            osd_order=self.osd_order,                                                       # BP-OSD 适配器保存 OSD 搜索阶数。
        )
        return {
            "decoder": bposd,
            "L": L,
            "num_errors": int(H.shape[1]),
            "num_dets": int(H.shape[0]),
            "num_obs": int(L.shape[0]),
        }

    def decode_via_files(                                                                   # Sinter 文件回调入口。
        self,
        *,
        num_shots: int,
        num_dets: int,
        num_obs: int,
        dem_path: pathlib.Path,
        dets_b8_in_path: pathlib.Path,
        obs_predictions_b8_out_path: pathlib.Path,
        tmp_dir: pathlib.Path,
    ) -> None:

        callback_t0 = time.perf_counter()                                                   # 记录 sinter 回调中对应阶段的起始或结束时间。

        dem_path_str = str(dem_path)                                                        # 保存 dem_path_str，用于从 stim 模型构造 H、L 和先验概率。
        cache_hit = dem_path_str in self._decoder_cache                                     # 判断当前 DEM 是否已经构造过解码器，避免重复初始化。
        init_seconds = 0.0                                                                  # 保存 init_seconds，用于统计当前阶段耗时。
        if not cache_hit:

            init_t0 = time.perf_counter()                                                   # 记录 sinter 回调中对应阶段的起始或结束时间。
            self._decoder_cache[dem_path_str] = self._build_cached_backend(dem_path_str)
            init_seconds = time.perf_counter() - init_t0                                    # 保存 init_seconds，用于统计当前阶段耗时。

        backend = self._decoder_cache[dem_path_str]                                         # 保存 backend，用于定位脚本、数据或后端库。
        bposd = backend["decoder"]                                                          # 准备或取出 CPU BP-OSD 对照解码器。
        observables_matrix: csr_matrix = backend["L"]


        read_t0 = time.perf_counter()                                                       # 记录 sinter 回调中对应阶段的起始或结束时间。
        shots = stim.read_shot_data_file(                                                   # 读取 detector syndrome。
            path=str(dets_b8_in_path),
            format="b8",
            num_detectors=num_dets,
            bit_packed=False,                                                               # 要求 sinter 写出未压缩的 0/1 观测矩阵，便于解码器直接读取。
        )
        shots_u8 = shots.astype(np.uint8, copy=False)                                       # 保存 shots_u8，表示本次采样或解码的 syndrome 样本数量/编号。
        read_seconds = time.perf_counter() - read_t0                                        # 保存 read_seconds，用于统计当前阶段耗时。

        core_decode_seconds = 0.0                                                           # 保存 core_decode_seconds，用于统计当前阶段耗时。
        projection_seconds = 0.0                                                            # 保存 projection_seconds，用于统计当前阶段耗时。
        predictions = np.zeros((num_shots, num_obs), dtype=bool)                            # 预分配 logical observable 预测结果矩阵。



        for i in range(num_shots):
            syndrome = shots_u8[i]                                                          # 保存 syndrome，作为 BP-AC 解码器输入的 syndrome 数据。

            t0 = time.perf_counter()                                                        # 记录 sinter 回调中对应阶段的起始或结束时间。
            correction = np.asarray(bposd.decode(syndrome), dtype=np.uint8).reshape(-1)     # 调用 CPU BP-OSD。
            core_decode_seconds += time.perf_counter() - t0                                 # 保存 core_decode_seconds，用于统计当前阶段耗时。

            t1 = time.perf_counter()                                                        # 记录 sinter 回调中对应阶段的起始或结束时间。
            logical = np.asarray((observables_matrix @ correction) % 2, dtype=np.uint8).reshape(-1)
            predictions[i, :] = logical.astype(bool, copy=False)                            # 保存 predictions，用于和真实 logical observable 比较逻辑错误。
            projection_seconds += time.perf_counter() - t1                                  # 保存 projection_seconds，用于统计当前阶段耗时。


        write_t0 = time.perf_counter()                                                      # 记录 sinter 回调中对应阶段的起始或结束时间。
        stim.write_shot_data_file(                                                          # 写出 logical 预测。
            data=predictions,                                                               # 把解码预测写回 sinter 期望的 observable 数据格式。
            path=str(obs_predictions_b8_out_path),
            format="b8",
            num_observables=num_obs,                                                        # 保存 num_observables，用于和真实 logical observable 比较逻辑错误。
        )
        write_seconds = time.perf_counter() - write_t0                                      # 保存 write_seconds，用于统计当前阶段耗时。

        callback_seconds = time.perf_counter() - callback_t0                                # 保存 callback_seconds，用于统计当前阶段耗时。
        core_total_seconds = core_decode_seconds + projection_seconds                       # 保存 core_total_seconds，用于统计当前阶段耗时。


        self._append_timing_record(
            {
                "decoder": self.decoder_label,
                "pid": os.getpid(),
                "num_shots": int(num_shots),
                "num_dets": int(num_dets),
                "num_obs": int(num_obs),
                "num_errors": int(backend["num_errors"]),
                "max_iter": int(self.max_iter),
                "bp_method": str(self.bp_method),
                "osd_method": str(self.osd_method),
                "osd_order": int(self.osd_order),
                "cache_hit": bool(cache_hit),
                "init_seconds": float(init_seconds),
                "read_seconds": float(read_seconds),
                "core_decode_seconds": float(core_decode_seconds),
                "observables_projection_seconds": float(projection_seconds),
                "core_total_seconds": float(core_total_seconds),
                "write_seconds": float(write_seconds),
                "callback_seconds": float(callback_seconds),
                "non_core_seconds": float(max(0.0, callback_seconds - core_total_seconds)),
            }
        )


SinterCPUOSDDecoder = SinterTimedBpOsdDecoder
