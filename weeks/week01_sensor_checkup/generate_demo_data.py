# -*- coding: utf-8 -*-
"""
模拟数据手套 CSV 生成脚本（仅用于第 1 周跑通流程与教学演练）
================================================================
用途：
  1. 帮同学们先 10 秒跑通 sensor_checkup.py，看到标准输出图表和报告样例；
  2. 演示真实数据手套最常见的 4 类典型“病灶”：
     - 采样间隔偶尔丢帧/抖动
     - 转向角(yaw)和积分速度(velocity)在静止时发生漂移
     - 重新佩戴手套后，手指弯曲电压出现整体基线偏移
     - 不同通道量纲相差悬殊（电压 0~3.3V，加速度 ±10 m/s²，角度 0~360°）

运行方式：
  python generate_demo_data.py
"""

from pathlib import Path
import numpy as np
import pandas as pd


def main():
    rng = np.random.default_rng(42)
    out_dir = Path(__file__).resolve().parent / "data_demo"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. 生成模拟的“现有静态手语数据集” existing_gestures.csv
    #    5 种静态手语手势（如数字 1~5），每种录 120 帧（约 2.4 秒 @50Hz）
    # ------------------------------------------------------------------
    gestures = {
        # (名称): (5路手指电压均值 [拇,食,中,无,小], 静态加速度均值 [ax,ay,az], 初始转向角)
        "手势1_数字1": ([2.4, 0.9, 2.6, 2.7, 2.8], [0.2, 9.6, 1.2], 25.0),
        "手势2_数字2": ([2.5, 0.9, 1.0, 2.7, 2.8], [0.5, 9.5, 1.5], 40.0),
        "手势3_数字3": ([2.5, 0.9, 1.0, 1.1, 2.7], [0.8, 9.4, 1.8], 65.0),
        "手势4_点赞":  ([0.9, 2.5, 2.6, 2.7, 2.7], [9.5, 0.6, 1.0], 90.0),
        "手势5_握拳":  ([2.3, 2.6, 2.7, 2.7, 2.8], [1.2, 9.3, 2.1], 115.0),
    }

    rows = []
    t_ms = 0.0
    vel_drift = 0.0
    yaw_drift = 0.0

    # 故意让“手势5_握拳”样本略少，演示类别不均衡检测
    counts_map = {
        "手势1_数字1": 120,
        "手势2_数字2": 120,
        "手势3_数字3": 120,
        "手势4_点赞":  120,
        "手势5_握拳":  85,
    }

    for label, (v_means, a_means, base_yaw) in gestures.items():
        n_frames = counts_map[label]
        for i in range(n_frames):
            # 标称 20ms (50Hz)，偶尔丢 1~2 帧
            dt = 20.0 + rng.normal(0, 0.8)
            if rng.random() < 0.03:
                dt += 40.0
            t_ms += max(5.0, dt)

            # 模拟手指电压（单位: V）+ 轻微噪声 + 偶发尖峰
            v = np.array(v_means) + rng.normal(0, 0.06, size=5)
            if rng.random() < 0.01:
                v[2] += rng.choice([-0.6, 0.6])  # 模拟接触不良毛刺

            # 模拟三轴加速度（单位: m/s^2）
            acc = np.array(a_means) + rng.normal(0, 0.25, size=3)

            # 模拟转向角漂移（单位: deg）和积分速度漂移（单位: m/s）
            yaw_drift += 0.005 * (dt / 20.0)
            vel_drift += 0.003 * (dt / 20.0) + rng.normal(0, 0.004)
            yaw = base_yaw + yaw_drift + rng.normal(0, 0.4)
            velocity = vel_drift + rng.normal(0, 0.02)

            rows.append({
                "timestamp_ms": round(t_ms, 1),
                "v_thumb":  round(float(v[0]), 4),
                "v_index":  round(float(v[1]), 4),
                "v_middle": round(float(v[2]), 4),
                "v_ring":   round(float(v[3]), 4),
                "v_pinky":  round(float(v[4]), 4),
                "ax":       round(float(acc[0]), 4),
                "ay":       round(float(acc[1]), 4),
                "az":       round(float(acc[2]), 4),
                "velocity": round(float(velocity), 4),
                "yaw":      round(float(yaw), 4),
                "label":    label,
            })

    df_gestures = pd.DataFrame(rows)
    df_gestures.to_csv(out_dir / "existing_gestures.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # 2. 生成“静止 60 秒体检数据” test_static.csv
    #    用于观察噪声底噪、丢帧、以及速度和转向角的零偏漂移
    # ------------------------------------------------------------------
    static_rows = []
    t_ms = 0.0
    n_static = 3000  # 约 60 秒 @ 50Hz
    vel_acc = 0.0
    for i in range(n_static):
        dt = 20.0 + rng.normal(0, 0.7)
        if rng.random() < 0.02:
            dt += 40.0  # 2% 概率丢两帧
        t_ms += max(5.0, dt)
        t_sec = t_ms / 1000.0

        # 电压很稳（只有微小热噪声）
        v = np.array([1.20, 1.15, 1.18, 1.22, 1.25]) + rng.normal(0, 0.015, size=5)
        # 加速度平放桌面（重力集中在 az ≈ 9.8）
        acc = np.array([0.05, -0.04, 9.81]) + rng.normal(0, 0.08, size=3)
        # 转向角随时间明显线性漂移（60 秒漂移约 15°）
        yaw = 10.0 + 0.25 * t_sec + rng.normal(0, 0.2)
        # 积分速度随时间二次/线性发散漂移
        vel_acc += 0.0012 + rng.normal(0, 0.002)
        velocity = vel_acc

        static_rows.append({
            "timestamp_ms": round(t_ms, 1),
            "v_thumb":  round(float(v[0]), 4),
            "v_index":  round(float(v[1]), 4),
            "v_middle": round(float(v[2]), 4),
            "v_ring":   round(float(v[3]), 4),
            "v_pinky":  round(float(v[4]), 4),
            "ax":       round(float(acc[0]), 4),
            "ay":       round(float(acc[1]), 4),
            "az":       round(float(acc[2]), 4),
            "velocity": round(float(velocity), 4),
            "yaw":      round(float(yaw), 4),
        })

    pd.DataFrame(static_rows).to_csv(out_dir / "test_static.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # 3. 生成“同手势脱戴 5 次一致性测试数据” test_rewear.csv
    #    演示每次重新佩戴手套带来的电压基线漂移（决定是否需要开机校准）
    # ------------------------------------------------------------------
    rewear_rows = []
    t_ms = 0.0
    # 模拟 5 次重戴的随机佩戴松紧偏移（伏特）
    trial_offsets = [0.00, 0.22, -0.18, 0.31, -0.09]
    for trial_idx, offset in enumerate(trial_offsets, start=1):
        for i in range(100):  # 每次保持“握拳”2 秒
            t_ms += 20.0
            v = np.array([2.3, 2.6, 2.7, 2.7, 2.8]) + offset + rng.normal(0, 0.04, size=5)
            acc = np.array([1.2, 9.3, 2.1]) + rng.normal(0, 0.20, size=3)
            yaw = 30.0 * trial_idx + rng.normal(0, 0.5)  # 每次朝向略有变化
            velocity = rng.normal(0, 0.05) + 0.08 * trial_idx
            rewear_rows.append({
                "timestamp_ms": round(t_ms, 1),
                "trial":    f"第{trial_idx}次佩戴",
                "v_thumb":  round(float(v[0]), 4),
                "v_index":  round(float(v[1]), 4),
                "v_middle": round(float(v[2]), 4),
                "v_ring":   round(float(v[3]), 4),
                "v_pinky":  round(float(v[4]), 4),
                "ax":       round(float(acc[0]), 4),
                "ay":       round(float(acc[1]), 4),
                "az":       round(float(acc[2]), 4),
                "velocity": round(float(velocity), 4),
                "yaw":      round(float(yaw), 4),
            })

    pd.DataFrame(rewear_rows).to_csv(out_dir / "test_rewear.csv", index=False, encoding="utf-8-sig")
    print(f"[完成] 已在 {out_dir} 生成 3 份演练数据：")
    print("  1) existing_gestures.csv (已有静态手语手势数据)")
    print("  2) test_static.csv       (静止 60 秒体检数据)")
    print("  3) test_rewear.csv       (同手势重复佩戴 5 次数据)")


if __name__ == "__main__":
    main()
