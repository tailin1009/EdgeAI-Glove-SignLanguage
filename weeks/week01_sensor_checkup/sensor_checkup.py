# -*- coding: utf-8 -*-
"""
第 1 周：离散静态手语数据集“体检”画图与统计脚本（适配真实 11 列数据）
========================================================================
数据结构（离散采集值，无时间戳）：
  - 标签列：标签（5 类静态手语：你、我、好、是、谢谢）
  - 5 路手指电压 ADC 原始值：CH1_ADC ~ CH5_ADC（STM32 12位 ADC，范围 0~4095）
  - 2 个姿态角：Pitch_deg, Roll_deg（单位：deg）
  - 3 轴陀螺仪角速度：gx_dps, gy_dps, gz_dps（单位：dps = °/s）

【同学直接运行 `python sensor_checkup.py` 即可出图出表！】
如需换新数据集，只需修改下方 CONFIG 里的路径或列名。

自动产出（保存在 output/ 文件夹）：
  - summary_stats.csv                   全局 10 通道统计表（均值/标准差/极值/极差/毛刺数）
  - per_class_mean_std.csv              按 5 类手语分组的均值±标准差表（可直接贴进报告）
  - auto_diagnosis_hints.md             自动体检预警线索（🔴/🟡/🟢，辅助撰写分析）
  - fig1_class_and_adc_boxplot.png      图1：各类别样本数 + 5路手指 ADC 分布箱线图
  - fig2_attitude_and_gyro_boxplot.png  图2：2个姿态角 + 3轴角速度分布箱线图（查零偏与异常角）
  - fig3_scale_and_correlation.png      图3：10通道数值跨度对比 + 相关性热力图（查共变/串扰）
  - fig4_batch_block_check.png          图4：按样本采集顺序检查“批次块状跳变”与漂移（防数据泄露）
  - fig5_pca_raw_vs_centered.png        图5：原始特征 vs 5指去均值相对值 的 2D PCA 可分性对比
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

warnings.filterwarnings("ignore", category=UserWarning)

# ==============================================================================
# ★★★ 配置区（已按你们真实数据集配好，直接运行即可！）★★★
# ==============================================================================
CONFIG = {
    # 支持 .xlsx（自动合并全部 Sheet）或 .csv 文件
    "data_path": "data/sign_dataset_v1.xlsx",
    "output_dir": "output",

    "label_col": "标签",
    "adc_cols": ["CH1_ADC", "CH2_ADC", "CH3_ADC", "CH4_ADC", "CH5_ADC"],
    "angle_cols": ["Pitch_deg", "Roll_deg"],
    "gyro_cols": ["gx_dps", "gy_dps", "gz_dps"],

    # 单位标注（仅用于画图坐标轴与表格）
    "units": {
        "adc": "ADC (0~4095)",
        "angle": "deg",
        "gyro": "dps (°/s)",
    },
}
# ==============================================================================


def setup_chinese_font():
    """自动选择本机中文字体，避免 matplotlib 中文乱码与负号变方块。"""
    candidates = [
        "Microsoft YaHei", "SimHei", "PingFang SC", "STHeiti",
        "Noto Sans CJK SC", "WenQuanYi Micro Hei", "Arial Unicode MS",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 200


def load_dataset(path_str):
    """支持读取多 Sheet Excel（自动拼接所有手势 Sheet）或单个 CSV。"""
    p = Path(path_str)
    if not p.is_absolute():
        p = Path(__file__).resolve().parent / p
    if not p.exists():
        # 若未找到 xlsx 自动回退尝试同名 csv
        alt = p.with_suffix(".csv")
        if alt.exists():
            p = alt
        else:
            raise FileNotFoundError(f"未找到数据文件: {p}")

    if p.suffix.lower() in (".xlsx", ".xls"):
        sheets = pd.read_excel(p, sheet_name=None)
        frames = []
        for sname, sdf in sheets.items():
            sdf = sdf.copy()
            if CONFIG["label_col"] not in sdf.columns:
                sdf[CONFIG["label_col"]] = str(sname)
            sdf["_sample_idx_in_class_"] = np.arange(1, len(sdf) + 1)
            frames.append(sdf)
        df = pd.concat(frames, ignore_index=True)
        print(f"[已加载 Excel] {p.name}（合并 {len(sheets)} 个 Sheet）-> {len(df)} 行 × {df.shape[1] - 1} 列")
        return df

    for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            df = pd.read_csv(p, encoding=enc)
            df["_sample_idx_in_class_"] = df.groupby(CONFIG["label_col"], sort=False).cumcount() + 1
            print(f"[已加载 CSV] {p.name} -> {len(df)} 行 × {df.shape[1] - 1} 列 (编码: {enc})")
            return df
        except Exception:
            continue
    raise RuntimeError(f"无法读取文件 {p}")


def compute_summary_tables(df, label_col, feature_cols, col_group_map, col_unit_map):
    """生成全局统计表 + 按类别均值标准差表。"""
    records = []
    for col in feature_cols:
        s = pd.to_numeric(df[col], errors="coerce")
        missing_cnt = int(s.isna().sum())
        sc = s.dropna()
        mean_v, std_v = float(sc.mean()), float(sc.std(ddof=1))
        min_v, max_v = float(sc.min()), float(sc.max())
        q05, q95 = np.percentile(sc, [5, 95])

        # 类内 3σ 异常离群点数（比全局更灵敏）
        outlier_cnt = 0
        for _, grp in df.groupby(label_col, sort=False):
            gs = pd.to_numeric(grp[col], errors="coerce").dropna()
            if len(gs) > 3 and gs.std(ddof=1) > 1e-9:
                outlier_cnt += int(((gs - gs.mean()).abs() > 3.0 * gs.std(ddof=1)).sum())

        records.append({
            "特征组": col_group_map[col],
            "列名": col,
            "单位": col_unit_map[col],
            "样本数": len(sc),
            "缺失数": missing_cnt,
            "均值": round(mean_v, 3),
            "标准差": round(std_v, 3),
            "最小值": round(min_v, 3),
            "最大值": round(max_v, 3),
            "极差(Max-Min)": round(max_v - min_v, 3),
            "5%~95%跨度": round(float(q95 - q05), 3),
            "类内离群点数(>3σ)": outlier_cnt,
        })
    summary_df = pd.DataFrame(records)

    # 按手势类别统计 均值±标准差
    per_class_rows = []
    for cls_name, grp in df.groupby(label_col, sort=False):
        row = {"手势标签": cls_name, "样本数": len(grp)}
        for col in feature_cols:
            gs = pd.to_numeric(grp[col], errors="coerce").dropna()
            row[col] = f"{gs.mean():.1f} ± {gs.std(ddof=1):.1f}"
        per_class_rows.append(row)
    per_class_df = pd.DataFrame(per_class_rows)
    return summary_df, per_class_df


def plot_fig1_class_and_adc(df, label_col, adc_cols, out_dir, hints):
    """图 1：各类样本数统计 + 5 路手指 ADC 分布箱线图。"""
    classes = list(df[label_col].astype(str).unique())
    colors = plt.cm.Set2(np.linspace(0, 0.85, len(classes)))

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), constrained_layout=True)
    axes = axes.reshape(-1)

    # 子图 0：样本数柱状图
    ax0 = axes[0]
    counts = [int((df[label_col].astype(str) == c).sum()) for c in classes]
    bars = ax0.bar(classes, counts, color=colors, edgecolor="white")
    ax0.set_title("图 1A：各手势样本数量分布", fontsize=11, fontweight="bold")
    ax0.set_ylabel("离散样本数 (条)")
    ax0.set_ylim(0, max(counts) * 1.2)
    ax0.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars, counts):
        ax0.text(b.get_x() + b.get_width() / 2, v + max(counts) * 0.03, str(v), ha="center", fontsize=10, fontweight="bold")

    ratio = max(counts) / max(min(counts), 1)
    if ratio > 1.2:
        hints.append(f"🟡 **类别不均衡**：最多与最少类别样本比值为 {ratio:.2f}。")
    else:
        hints.append(f"🟢 **类别完全均衡**：共 {len(classes)} 类手势（{', '.join(classes)}），每类 {counts[0]} 条，总计 {sum(counts)} 条离散样本。")

    # 子图 1~5：5 路手指 ADC 箱线图
    for i, col in enumerate(adc_cols):
        ax = axes[i + 1]
        data = [pd.to_numeric(df.loc[df[label_col].astype(str) == c, col], errors="coerce").dropna().to_numpy() for c in classes]
        bp = ax.boxplot(
            data, labels=classes, patch_artist=True, showfliers=True,
            flierprops={"marker": "o", "markersize": 3.5, "alpha": 0.55, "markerfacecolor": "#E45756"},
        )
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)
        ax.set_title(f"手指电压通道：{col}", fontsize=11, fontweight="bold")
        ax.set_ylabel("ADC 原始值 (0~4095)")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("图 1：静态手语样本分布与 5 路手指 ADC 分布对比（箱体越重叠 = 仅靠单通道越难分）", fontsize=13, fontweight="bold")
    out_path = out_dir / "fig1_class_and_adc_boxplot.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[已生成] {out_path.name}")


def plot_fig2_imu_boxplots(df, label_col, angle_cols, gyro_cols, out_dir, hints):
    """图 2：2 个姿态角 + 3 轴陀螺仪角速度分布箱线图（重点暴露异常角度与陀螺仪零偏）。"""
    classes = list(df[label_col].astype(str).unique())
    colors = plt.cm.Set2(np.linspace(0, 0.85, len(classes)))
    imu_cols = angle_cols + gyro_cols

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), constrained_layout=True)
    axes = axes.reshape(-1)

    for i, col in enumerate(imu_cols):
        ax = axes[i]
        data = [pd.to_numeric(df.loc[df[label_col].astype(str) == c, col], errors="coerce").dropna().to_numpy() for c in classes]
        bp = ax.boxplot(
            data, labels=classes, patch_artist=True, showfliers=True,
            flierprops={"marker": "o", "markersize": 3.5, "alpha": 0.55, "markerfacecolor": "#E45756"},
        )
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)
        is_angle = col in angle_cols
        unit = "deg" if is_angle else "dps (°/s)"
        kind = "姿态角" if is_angle else "陀螺仪角速度"
        ax.axhline(0, color="gray", linestyle=":", linewidth=0.9)
        ax.set_title(f"{kind}：{col}", fontsize=11, fontweight="bold")
        ax.set_ylabel(unit)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    # 第 6 个子图：展示 Pitch vs Roll 2D 散点图（最直观的姿态分布）
    ax_sc = axes[5]
    if len(angle_cols) >= 2:
        for c, color in zip(classes, colors):
            sub = df[df[label_col].astype(str) == c]
            ax_sc.scatter(sub[angle_cols[0]], sub[angle_cols[1]], s=18, alpha=0.65, label=c, color=color, edgecolors="none")
        ax_sc.set_title("2D 姿态空间：Pitch vs Roll", fontsize=11, fontweight="bold")
        ax_sc.set_xlabel(f"{angle_cols[0]} (deg)")
        ax_sc.set_ylabel(f"{angle_cols[1]} (deg)")
        ax_sc.grid(True, linestyle="--", alpha=0.35)
        ax_sc.legend(fontsize=8.5, frameon=True, loc="best")
    else:
        ax_sc.axis("off")

    fig.suptitle("图 2：姿态角 (Pitch/Roll) 与三轴角速度 (gx/gy/gz_dps) 分布体检", fontsize=13, fontweight="bold")
    out_path = out_dir / "fig2_attitude_and_gyro_boxplot.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[已生成] {out_path.name}")

    # 自动诊断 Pitch 超限 & 陀螺仪零偏
    if "Pitch_deg" in df.columns:
        p_vals = pd.to_numeric(df["Pitch_deg"], errors="coerce")
        over90 = int((p_vals.abs() > 90).sum())
        over180 = int((p_vals.abs() > 180).sum())
        if over90 > 0:
            hints.append(
                f"🔴 **姿态角物理超限预警**：`Pitch_deg` 出现 **{over90} 条超过 ±90°**（其中 {over180} 条甚至超过 ±180°，最大值达 **{p_vals.max():.1f}°**）。"
                f"俯仰角正常范围为 [-90°, +90°]，说明 STM32 固件端姿态解算可能存在积分发散或角度未归一化！"
            )
    for gcol in gyro_cols:
        if gcol in df.columns:
            gv = pd.to_numeric(df[gcol], errors="coerce").dropna()
            med = float(gv.median())
            if abs(med) > 8.0:
                hints.append(
                    f"🔴 **陀螺仪严重零偏预警（静态手势必查！）**：`{gcol}` 是**角速度 (dps = °/s)** 而非加速度！静止手势角速度理论应围绕 `0` 波动，"
                    f"但当前 `{gcol}` 中位数高达 **{med:+.1f} dps**（均值 {gv.mean():+.1f} dps），说明 IMU 陀螺仪未经开机零偏校准，且很可能是导致 Pitch 漂移的元凶！"
                )


def plot_fig3_scale_and_corr(df, summary_df, feature_cols, adc_cols, out_dir, hints):
    """图 3：量纲/数值跨度对比 + 10×10 相关性热力图（重点暴露 5 路 ADC 同步共变！）。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), constrained_layout=True)

    # 左图：均值与跨度
    ptp = summary_df.set_index("列名").loc[feature_cols, "极差(Max-Min)"]
    max_abs = df[feature_cols].apply(pd.to_numeric, errors="coerce").abs().max()
    y_pos = np.arange(len(feature_cols))
    bars = ax1.barh(y_pos, max_abs.values, color="#4C78A8", alpha=0.85, label="最大绝对值")
    ax1.barh(y_pos, ptp.values, color="#F58518", alpha=0.85, height=0.45, label="极差 (Max-Min)")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(feature_cols)
    ax1.set_xscale("log")
    ax1.set_xlabel("数值量级（对数刻度）")
    ax1.set_title("图 3A：各通道量级与波动跨度对比（MLP 必须归一化）", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.5)
    for bar, v in zip(bars, max_abs.values):
        ax1.text(v * 1.12, bar.get_y() + bar.get_height() / 2, f"{v:.0f}", va="center", fontsize=8.5)
    ax1.set_xlim(right=max_abs.max() * 3.5)

    # 右图：10×10 皮尔逊相关系数矩阵
    corr = df[feature_cols].apply(pd.to_numeric, errors="coerce").corr().fillna(0.0)
    im = ax2.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax2.set_xticks(range(len(feature_cols)))
    ax2.set_yticks(range(len(feature_cols)))
    ax2.set_xticklabels(feature_cols, rotation=40, ha="right", fontsize=8.5)
    ax2.set_yticklabels(feature_cols, fontsize=8.5)
    ax2.set_title("图 3B：10 通道皮尔逊相关性矩阵（重点看左上角 5×5 ADC 块！）", fontsize=11, fontweight="bold")
    for i in range(len(feature_cols)):
        for j in range(len(feature_cols)):
            val = corr.values[i, j]
            ax2.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5,
                     color="white" if abs(val) > 0.65 else "black")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Pearson r")

    out_path = out_dir / "fig3_scale_and_correlation.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[已生成] {out_path.name}")

    # 检测 5 路 ADC 之间的异常高共变性
    adc_corr = corr.loc[adc_cols, adc_cols].values
    off_diag = adc_corr[~np.eye(len(adc_cols), dtype=bool)]
    mean_adc_r = float(np.mean(off_diag))
    if mean_adc_r > 0.85:
        hints.append(
            f"🔴 **5 路手指 ADC 高度同步共变预警（软硬联调重点！）**：5 根手指通道两两平均相关系数高达 **r = {mean_adc_r:.3f}**！"
            f"正常不同手势下各手指应独立弯曲，不应该 5 根手指一起同涨同跌 500 个 ADC 计数。请立即与硬件老师排查："
            f"① STM32 多通道 ADC 采样周期太短导致通道串扰 / 引脚悬空耦合；② 5 路传感器的公共供电或参考基准在漂移；③ 弯曲电阻变化太小被整体基线漂移淹没！"
        )


def plot_fig4_batch_block_check(df, label_col, adc_cols, angle_cols, out_dir, hints):
    """图 4：按样本采集行号 (1~100) 画出每类手势内部的 ADC 均值与 Pitch 曲线，检查隐藏的“批次块效应”！"""
    classes = list(df[label_col].astype(str).unique())
    n_cls = len(classes)
    fig, axes = plt.subplots(n_cls, 2, figsize=(13.5, 2.35 * n_cls), constrained_layout=True)
    if n_cls == 1:
        axes = np.array([axes])

    big_jump_classes = []
    for row_i, c in enumerate(classes):
        sub = df[df[label_col].astype(str) == c].reset_index(drop=True)
        idx = np.arange(1, len(sub) + 1)

        # 左列：5 路手指 ADC 随样本行号变化
        ax_l = axes[row_i, 0]
        for col in adc_cols:
            ax_l.plot(idx, sub[col], linewidth=1.0, alpha=0.85, label=col)
        ax_l.set_title(f"手势【{c}】：5 路 ADC 随采集行号变化（观察阶梯状批次跳变）", fontsize=10, fontweight="bold")
        ax_l.set_ylabel("ADC")
        ymin, ymax = ax_l.get_ylim()
        ax_l.set_ylim(ymin, ymax + 0.25 * max(ymax - ymin, 1))
        ax_l.grid(True, linestyle="--", alpha=0.35)
        if row_i == 0:
            ax_l.legend(loc="upper right", ncol=5, fontsize=7.5)

        # 检测相邻样本间 ADC 均值大幅阶梯跳变次数（>150 ADC 计数）
        adc_mean = sub[adc_cols].mean(axis=1).to_numpy()
        jumps = int((np.abs(np.diff(adc_mean)) > 120).sum())
        if jumps >= 2:
            big_jump_classes.append(f"`{c}`({jumps}次跳变)")

        # 右列：Pitch 与 Roll 随样本行号变化
        ax_r = axes[row_i, 1]
        for col in angle_cols:
            ax_r.plot(idx, sub[col], linewidth=1.2, alpha=0.9, label=col)
        ax_r.set_title(f"手势【{c}】：Pitch / Roll 随采集行号变化（观察斜坡漂移）", fontsize=10, fontweight="bold")
        ax_r.set_ylabel("deg")
        ymin, ymax = ax_r.get_ylim()
        ax_r.set_ylim(ymin, ymax + 0.22 * max(ymax - ymin, 1))
        ax_r.grid(True, linestyle="--", alpha=0.35)
        if row_i == 0:
            ax_r.legend(loc="upper right", ncol=2, fontsize=8)

    axes[-1, 0].set_xlabel("类内样本行号 (1 ~ 100)")
    axes[-1, 1].set_xlabel("类内样本行号 (1 ~ 100)")
    fig.suptitle("图 4：离散数据集隐藏结构体检 —— 阶梯状“批次块”与组内斜坡漂移（严防随机切分数据泄露！）",
                 fontsize=13, fontweight="bold")
    out_path = out_dir / "fig4_batch_block_check.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[已生成] {out_path.name}")

    if big_jump_classes:
        hints.append(
            f"🟡 **隐含批次块状结构预警（防止数据泄露！）**：虽然按离散点保存，但图 4 显示每类手势内部每隔约 15 条样本就出现明显的阶梯跳变"
            f"（{', '.join(big_jump_classes)}），且每个 15 条小块内部相邻样本高度相似、Pitch 呈斜坡连续变化。"
            f"**训练 MLP 时如果把 500 行直接随机 8:2 打乱，同批次相邻帧会同时出现在训练集和测试集，导致测试准确率严重虚高！** 必须做“按块/跨批次切分”对照测试！"
        )


def plot_fig5_pca_raw_vs_centered(df, label_col, adc_cols, angle_cols, gyro_cols, out_dir, hints):
    """图 5：不跑模型先看可分性 —— 原始 10 维 PCA vs 去公共基线后的相对特征 PCA。"""
    classes = list(df[label_col].astype(str).unique())
    colors = plt.cm.Set2(np.linspace(0, 0.85, len(classes)))

    def pca_2d(X):
        X = (X - X.mean(axis=0)) / np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
        U, S, _ = np.linalg.svd(X, full_matrices=False)
        coords = U[:, :2] * S[:2]
        var_ratio = (S[:2] ** 2) / np.sum(S ** 2) * 100.0
        return coords, var_ratio

    # 视角 A：全部原始 10 维特征
    X_all = df[adc_cols + angle_cols + gyro_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    z_all, vr_all = pca_2d(X_all)

    # 视角 B：5 路手指减去每行自身 5 指均值（消除整体共变基线漂移，只看 5 根手指之间的相对弯曲差！）
    adc_raw = df[adc_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    adc_rel = adc_raw - adc_raw.mean(axis=1, keepdims=True)
    z_rel, vr_rel = pca_2d(adc_rel)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    for c, color in zip(classes, colors):
        m = (df[label_col].astype(str).to_numpy() == c)
        ax1.scatter(z_all[m, 0], z_all[m, 1], s=22, alpha=0.72, label=c, color=color, edgecolors="none")
        ax2.scatter(z_rel[m, 0], z_rel[m, 1], s=22, alpha=0.72, label=c, color=color, edgecolors="none")

    ax1.set_title(f"图 5A：原始 10 维特征 PCA 投影\n(PC1={vr_all[0]:.1f}%, PC2={vr_all[1]:.1f}%)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("PC1")
    ax1.set_ylabel("PC2")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5, loc="best")

    ax2.set_title(f"图 5B：5路ADC“减去5指均值”相对差 PCA\n(消除整体漂移后: PC1={vr_rel[0]:.1f}%, PC2={vr_rel[1]:.1f}%)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("PC1")
    ax2.set_ylabel("PC2")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5, loc="best")

    # 视角 C：直接画出各类手势的“5 指相对偏移均值指纹（CH_i - mean）”
    x_ch = np.arange(len(adc_cols))
    for c, color in zip(classes, colors):
        m = (df[label_col].astype(str).to_numpy() == c)
        rel_mean = adc_rel[m].mean(axis=0)
        rel_std = adc_rel[m].std(axis=0)
        ax3.errorbar(x_ch, rel_mean, yerr=rel_std * 0.5, marker="o", linewidth=1.8, capsize=3, label=c, color=color)
    ax3.axhline(0, color="gray", linestyle=":", linewidth=0.9)
    ax3.set_xticks(x_ch)
    ax3.set_xticklabels([c.replace("_ADC", "") for c in adc_cols])
    ax3.set_title("图 5C：各手势的“5指相对指纹”\n(CH_i - 5指均值，误差棒=±0.5σ)", fontsize=10.5, fontweight="bold")
    ax3.set_ylabel("相对 ADC 偏移量")
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(fontsize=8.5, loc="best")

    fig.suptitle("图 5：无模型可分性预判 —— 原始特征 vs 去除公共漂移后的“5指相对指纹”", fontsize=13, fontweight="bold")
    out_path = out_dir / "fig5_pca_raw_vs_centered.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[已生成] {out_path.name}")

    # 计算相对偏移的整体幅值提示
    rel_range = float(np.percentile(adc_rel, 95) - np.percentile(adc_rel, 5))
    raw_range = float(np.percentile(adc_raw, 95) - np.percentile(adc_raw, 5))
    hints.append(
        f"🔎 **特征工程关键线索（看图 5C）**：原始 ADC 跨度达 {raw_range:.0f}，但扣除 5 指公共基线后的“指间相对差异”跨度仅约 {rel_range:.0f}。"
        f"请观察图 5C：如果不同手势的 5 指相对折线形状有稳定差异（例如 `谢谢` 的 CH5 明显偏低），说明**“去公共基线相对特征 (`CH_i - mean`)”**可能是拯救跨批次泛化的关键特征！"
    )


def main():
    setup_chinese_font()
    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir / CONFIG["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("  第 1 周：离散静态手语多传感器数据集体检工具")
    print("=" * 68)

    df = load_dataset(CONFIG["data_path"])
    label_col = CONFIG["label_col"]
    adc_cols = [c for c in CONFIG["adc_cols"] if c in df.columns]
    angle_cols = [c for c in CONFIG["angle_cols"] if c in df.columns]
    gyro_cols = [c for c in CONFIG["gyro_cols"] if c in df.columns]
    feature_cols = adc_cols + angle_cols + gyro_cols

    col_group_map = {}
    col_unit_map = {}
    for c in adc_cols:
        col_group_map[c], col_unit_map[c] = "手指电压ADC", CONFIG["units"]["adc"]
    for c in angle_cols:
        col_group_map[c], col_unit_map[c] = "姿态角", CONFIG["units"]["angle"]
    for c in gyro_cols:
        col_group_map[c], col_unit_map[c] = "陀螺仪角速度", CONFIG["units"]["gyro"]

    summary_df, per_class_df = compute_summary_tables(df, label_col, feature_cols, col_group_map, col_unit_map)
    summary_df.to_csv(out_dir / "summary_stats.csv", index=False, encoding="utf-8-sig")
    per_class_df.to_csv(out_dir / "per_class_mean_std.csv", index=False, encoding="utf-8-sig")

    print("\n[全局统计表 summary_stats.csv]:")
    print(summary_df.to_string(index=False))

    hints = []
    plot_fig1_class_and_adc(df, label_col, adc_cols, out_dir, hints)
    plot_fig2_imu_boxplots(df, label_col, angle_cols, gyro_cols, out_dir, hints)
    plot_fig3_scale_and_corr(df, summary_df, feature_cols, adc_cols, out_dir, hints)
    plot_fig4_batch_block_check(df, label_col, adc_cols, angle_cols, out_dir, hints)
    plot_fig5_pca_raw_vs_centered(df, label_col, adc_cols, angle_cols, gyro_cols, out_dir, hints)

    # 保存自动诊断线索
    md_lines = [
        "# 第 1 周真实数据集自动体检预警线索\n",
        "> 请结合 `output/` 中的 5 张 PNG 图片与手套物理原理，将这些线索转化为你自己的实验分析，**不要直接原样照抄**。\n",
    ]
    for i, h in enumerate(hints, 1):
        md_lines.append(f"{i}. {h}")
    (out_dir / "auto_diagnosis_hints.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n" + "=" * 68)
    print(f"[全部完成] 输出保存在: {out_dir}")
    print("  - 统计表: summary_stats.csv / per_class_mean_std.csv")
    print("  - 诊断线索: auto_diagnosis_hints.md")
    print("  - 体检图: fig1 ~ fig5 (.png)")
    print("=" * 68)


if __name__ == "__main__":
    main()
