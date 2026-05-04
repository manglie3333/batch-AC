# ============================================================================
# Sinter 的 GPU BP-AC 解码器封装，负责读写样本和记录耗时。
# ============================================================================

import json
import os
import pathlib
import time
from typing import Dict

import numpy as np
import sinter
import stim

from bptac_pgfast_release import BPTACDecoder

from dem_utils import dem_to_matrices


class SinterBPTACDecoder(sinter.Decoder):                                                   # Sinter 调用的 GPU 解码器。

    def __init__(
        self,
        bp_iters: int = 30,
        stage2_K: int | None = 64,
        stage2_kappa: float | None = None,
        timing_log_dir: str | None = None,
        decoder_label: str = "BP-AC (GPU)",
    ):
        self.bp_iters = bp_iters                                                            # BP-AC 适配器保存 BP 最大迭代轮数。
        self.stage2_K = stage2_K                                                            # BP-AC 适配器保存 Stage2 候选扩展列数。
        self.stage2_kappa = stage2_kappa                                                    # BP-AC 适配器保存 Stage2 扩展比例参数。


        self.timing_log_dir = (
            timing_log_dir
            or os.environ.get("BPTAC_TIMING_LOG_DIR")
            or os.path.abspath("timing_logs_bptac_forced")
        )
        self.decoder_label = decoder_label
        self._decoder_cache: Dict[str, dict] = {}

    def _append_timing_record(self, record: dict) -> None:                                  # 写入 timing JSONL。


        os.makedirs(self.timing_log_dir, exist_ok=True)
        path = os.path.join(self.timing_log_dir, f"gpu_timing_{os.getpid()}.jsonl")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _resolve_stage2_k(self, num_errors: int) -> int:                                    # 计算 AC Stage2 的 K。

        if self.stage2_K is not None:
            return int(self.stage2_K)
        if self.stage2_kappa is None:
            return 0
        return max(0, int(round(float(self.stage2_kappa) * float(num_errors))))

    def _get_backend_stage_stats(self, gpu_decoder) -> dict:


        get_stats = getattr(gpu_decoder, "get_last_stats", None)                            # 获取 GPU 后端统计接口；旧后端没有该接口时跳过。
        if get_stats is None:
            return {}
        try:
            stats = get_stats()                                                             # 读取 GPU 后端最近一次解码的阶段统计。
        except Exception as exc:
            return {"backend_stats_error": repr(exc)}
        return dict(stats or {})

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
            dem = stim.DetectorErrorModel.from_file(dem_path_str)                           # 保存 dem，用于从 stim 模型构造 H、L 和先验概率。
            H, L, eps = dem_to_matrices(dem)                                                # 当前 DEM 的 H/L/eps。
            resolved_k = self._resolve_stage2_k(H.shape[1])                                 # 实际使用的 Stage2 K。
            self._decoder_cache[dem_path_str] = {
                "decoder": BPTACDecoder(H, L, eps, bp_iters=self.bp_iters, stage2_K=resolved_k),
                "resolved_stage2_K": int(resolved_k),
                "num_errors": int(H.shape[1]),
            }
            init_seconds = time.perf_counter() - init_t0                                    # 保存 init_seconds，用于统计当前阶段耗时。

        backend = self._decoder_cache[dem_path_str]                                         # 保存 backend，用于定位脚本、数据或后端库。
        gpu_decoder = backend["decoder"]


        read_t0 = time.perf_counter()                                                       # 记录 sinter 回调中对应阶段的起始或结束时间。
        shots = stim.read_shot_data_file(                                                   # 读取 detector syndrome。
            path=str(dets_b8_in_path),
            format="b8",
            num_detectors=num_dets,
            bit_packed=False,                                                               # 要求 sinter 写出未压缩的 0/1 观测矩阵，便于解码器直接读取。
        )
        shots_i32 = shots.astype(np.int32, copy=False)                                      # 保存 shots_i32，表示本次采样或解码的 syndrome 样本数量/编号。
        read_seconds = time.perf_counter() - read_t0                                        # 保存 read_seconds，用于统计当前阶段耗时。


        core_t0 = time.perf_counter()                                                       # 记录 sinter 回调中对应阶段的起始或结束时间。
        predictions, bp_status = gpu_decoder.decode_batch(shots_i32)                        # 调用 GPU BP-AC。
        core_decode_seconds = time.perf_counter() - core_t0                                 # 保存 core_decode_seconds，用于统计当前阶段耗时。
        backend_stage_stats = self._get_backend_stage_stats(gpu_decoder)                    # 保存 backend_stage_stats，用于定位脚本、数据或后端库。




        bp_status_arr = np.asarray(bp_status).reshape(-1)                                   # 整理 GPU 返回的 BP 收敛状态数组。
        if bp_status_arr.size != int(num_shots):                                            # 确认后端返回的 BP 状态数量与 shot 数一致。
            raise RuntimeError(
                f"BP status length mismatch: got {bp_status_arr.size}, expected {num_shots}"
            )
        num_bp_converged = int(np.count_nonzero(bp_status_arr != 0))                        # BP 直接收敛样本数。
        num_bp_failed = int(num_shots) - num_bp_converged                                   # 需要 AC fallback 的样本数。
        bp_converged_rate = float(num_bp_converged / num_shots) if num_shots else 0.0       # 统计本批 shot 中 BP 单独收敛的比例。
        bp_failed_rate = float(num_bp_failed / num_shots) if num_shots else 0.0             # 统计本批 shot 中需要进入 AC 的比例。


        write_t0 = time.perf_counter()                                                      # 记录 sinter 回调中对应阶段的起始或结束时间。
        stim.write_shot_data_file(                                                          # 写出 logical 预测。
            data=predictions.astype(bool),                                                  # 把解码预测写回 sinter 期望的 observable 数据格式。
            path=str(obs_predictions_b8_out_path),
            format="b8",
            num_observables=num_obs,                                                        # 保存 num_observables，用于和真实 logical observable 比较逻辑错误。
        )
        write_seconds = time.perf_counter() - write_t0                                      # 保存 write_seconds，用于统计当前阶段耗时。

        callback_seconds = time.perf_counter() - callback_t0                                # 保存 callback_seconds，用于统计当前阶段耗时。

        record = {                                                                          # 组装本次 sinter 回调的耗时和 BP/AC 统计记录。
            "decoder": self.decoder_label,
            "pid": os.getpid(),
            "num_shots": int(num_shots),
            "num_dets": int(num_dets),
            "num_obs": int(num_obs),
            "num_errors": int(backend["num_errors"]),
            "bp_iters": int(self.bp_iters),
            "stage2_K_requested": None if self.stage2_K is None else int(self.stage2_K),
            "stage2_kappa": None if self.stage2_kappa is None else float(self.stage2_kappa),
            "resolved_stage2_K": int(backend["resolved_stage2_K"]),
            "cache_hit": bool(cache_hit),
            "num_bp_converged": int(num_bp_converged),
            "num_bp_failed": int(num_bp_failed),
            "bp_converged_rate": float(bp_converged_rate),
            "bp_failed_rate": float(bp_failed_rate),
            "init_seconds": float(init_seconds),
            "read_seconds": float(read_seconds),
            "core_decode_seconds": float(core_decode_seconds),
            "core_total_seconds": float(core_decode_seconds),
            "write_seconds": float(write_seconds),
            "callback_seconds": float(callback_seconds),
            "non_core_seconds": float(max(0.0, callback_seconds - core_decode_seconds)),
        }
        record.update(backend_stage_stats)
        self._append_timing_record(record)


SinterACDecoder = SinterBPTACDecoder
