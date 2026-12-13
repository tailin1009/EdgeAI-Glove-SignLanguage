# -*- coding: utf-8 -*-
"""
第 1 周：数据手套多传感器“体检”画图与统计模板脚本
================================================================
适用场景：STM32 端侧 AI（ONNX + MLP）静态/动态手语手势识别前期数据摸底

【同学只需修改下方 CONFIG 配置区，不需要改动核心代码即可一键出图出表！】

自动产出（保存在 output/ 文件夹）：
  - summary_stats.csv                 各通道统计表（均值/标准差/极值/量纲，可直接放进报告）
  - auto_diagnosis_hints.md           自动体检预警清单（只给线索，帮你想分析方向）
  - fig1_gesture_overview.png         图1：现有手势数据样本分布 + 典型波形总览
  - fig2_gesture_separability.png     图2：静态手语各手势可分性箱线图（判断哪些手势好分/易混）
  - fig3_scale_and_correlation.png    图3：量纲差异对比 + 传感器通道相关性热力图（MLP 归一化依据）
  - fig4_static_drift_sampling.png    图4：[需静止数据] 采样稳定性（丢帧检测）+ 静止漂移体检
  - fig5_rewear_consistency.png       图5：[需重戴数据] 同手势重复佩戴基线偏移检测（开机校准依据）
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

warnings.filterwarnings("ignore", category=UserWarning)

# ==============================================================================
# ★★★ 同学唯一需要修改的配置区（CONFIG）★★★
# ==============================================================================
CONFIG = {
    # 1. 数据文件路径（先跑演练数据，熟悉后替换成你们自己采集的真实 CSV 路径）
    #    如果暂时没有静止数据或重戴数据，把对应路径设为 None 即可，脚本会自动跳过该图。
    "gesture_csv": "data_demo/existing_gestures.csv",  # 你们现有的手势数据 CSV
    "static_csv":  "data_demo/test_static.csv",        # 静止平放 60 秒的体检 CSV（没有则填 None）
    "rewear_csv":  "data_demo/test_rewear.csv",        # 同手势脱戴 5 次的体检 CSV（没有则填 None）

    # 2. 输出结果文件夹
    "output_dir": "output",

    # 3. 列名映射（请严格对照你们自己 CSV 第一行的表头填写！）
    "time_col":   "timestamp_ms",  # 时间戳列名（如果没有时间戳列，填 None）
    "time_unit":  "ms",            # 时间戳单位："ms"(毫秒) 或 "s"(秒)
    "label_col":  "label",         # 手势标签列名（在 gesture_csv 中）
    "trial_col":  "trial",         # 重复佩戴轮次列名（在 rewear_csv 中）

    # 4. 传感器通道分组（把你们 CSV 里的对应列名填进列表，没有的组留空 [] 即可）
    #    单位仅用于坐标轴标注，请按你们 STM32 实际输出单位填写！
    "sensor_groups": {
        "电压 (V)": {
            "cols": ["v_thumb", "v_index", "v_middle", "v_ring", "v_pinky"],
            "unit": "V",
        },
        "加速度 (m/s²)": {
            "cols": ["ax", "ay", "az"],
            "unit": "m/s²",
        },
        "速度 (m/s)": {
            "cols": ["velocity"],
            "unit": "m/s",
        },
        "转向角 (deg)": {
            "cols": ["yaw"],
            "unit": "deg",
        },
    },

    # 5. 图 2（静态手语可分性箱线图）最多展示几个关键通道（避免子图太挤，建议 6~9 个）
    "boxplot_max_channels": 9,
}
# ==============================================================================
# ★★★ 以下为核心分析代码，初学者无需修改 ★★★
# ==============================================================================


def setup_chinese_font():
    """自动选择本机可用的中文字体，避免 matplotlib 中文乱码和负号变方块。"""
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


def read_csv_safe(path_str):
    """兼容 UTF-8 / UTF-8-SIG / GBK 编码与常见分隔符读取 CSV。"""
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_absolute():
        p = Path(__file__).resolve().parent / p
    if not p.exists():
        print(f"[跳过] 未找到文件: {p}")
        return None

    for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            df = pd.read_csv(p, encoding=enc)
            if df.shape[1] == 1:
                # 尝试制表符或空白分隔
                df = pd.read_csv(p, encoding=enc, sep=r"[\t;\s]+", engine="python")
            print(f"[已加载] {p.name} -> {len(df)} 行 × {df.shape[1]} 列 (编码: {enc})")
            return df
        except Exception:
            continue
    raise RuntimeError(f"无法读取文件 {p}，请检查文件编码或是否为标准 CSV 格式。")


def get_valid_groups(df, sensor_groups):
    """过滤出在当前 DataFrame 中真实存在的传感器通道，给出友好提示。"""
    valid = {}
    missing = []
    for gname, info in sensor_groups.items():
        cols = [c for c in info["cols"] if c in df.columns]
        miss = [c for c in info["cols"] if c not in df.columns]
        missing.extend(miss)
        if cols:
            valid[gname] = {"cols": cols, "unit": info["unit"]}
    if missing:
        print(f"[提示] 以下配置列名在 CSV 中未找到（已自动忽略）: {missing}")
        print(f"       当前 CSV 实际包含的列: {list(df.columns)}")
    return valid


def get_time_seconds(df, time_col, time_unit):
    """返回从 0 开始的相对时间轴（秒）；若无时间戳列则返回帧序号。"""
    if time_col and time_col in df.columns:
        t = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=float)
        t = t - np.nanmin(t)
        if time_unit == "ms":
            t = t / 1000.0
        return t, "时间 (s)"
    return np.arange(len(df), dtype=float), "采样帧序号 (Frame)"


def compute_basic_stats(df, valid_groups, label_col=None):
    """计算各通道基础统计指标，返回 DataFrame（含类内毛刺检测，避免被类间差异掩盖）。"""
    has_label = bool(label_col and label_col in df.columns)
    records = []
    for gname, info in valid_groups.items():
        for col in info["cols"]:
            s = pd.to_numeric(df[col], errors="coerce")
            missing_cnt = int(s.isna().sum())
            s_clean = s.dropna()
            if len(s_clean) == 0:
                continue
            q01, q99 = np.percentile(s_clean, [1, 99])
            mean_val = float(s_clean.mean())
            std_val = float(s_clean.std(ddof=1)) if len(s_clean) > 1 else 0.0
            min_val = float(s_clean.min())
            max_val = float(s_clean.max())
            ptp_val = max_val - min_val

            # 若有手势标签，按每个手势内部做 3.5σ 毛刺检测（更灵敏）；否则全局检测
            if has_label:
                outlier_cnt = 0
                for _, grp in df.groupby(label_col, dropna=True):
                    gs = pd.to_numeric(grp[col], errors="coerce").dropna()
                    if len(gs) > 3:
                        g_std = float(gs.std(ddof=1))
                        if g_std > 1e-9:
                            outlier_cnt += int(((gs - gs.mean()).abs() > 3.5 * g_std).sum())
            else:
                outlier_cnt = int(((s_clean - mean_val).abs() > 3.5 * max(std_val, 1e-9)).sum())

            records.append({
                "传感器组": gname,
                "通道名": col,
                "单位": info["unit"],
                "有效样本数": len(s_clean),
                "缺失数": missing_cnt,
                "均值": round(mean_val, 4),
                "标准差": round(std_val, 4),
                "最小值": round(min_val, 4),
                "最大值": round(max_val, 4),
                "极差(Max-Min)": round(ptp_val, 4),
                "1%~99%跨度": round(float(q99 - q01), 4),
                "疑似毛刺点数(>3.5σ)": outlier_cnt,
            })
    return pd.DataFrame(records)


def plot_fig1_gesture_overview(df, valid_groups, label_col, time_col, time_unit, out_dir, hints):
    """图 1：现有手势数据的类别均衡柱状图 + 按组绘制原始波形。"""
    n_groups = len(valid_groups)
    has_label = bool(label_col and label_col in df.columns)
    total_rows = n_groups + (1 if has_label else 0)

    fig, axes = plt.subplots(total_rows, 1, figsize=(12, 2.8 * total_rows), constrained_layout=True)
    if total_rows == 1:
        axes = [axes]

    ax_idx = 0
    if has_label:
        ax = axes[ax_idx]
        ax_idx += 1
        counts = df[label_col].astype(str).value_counts()
        bars = ax.bar(counts.index, counts.values, color="#4C78A8", edgecolor="white")
        ax.set_title("图 1A：各手势样本帧数统计（检查类别是否均衡）", fontsize=12, fontweight="bold")
        ax.set_ylabel("样本帧数")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bar, val in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2, val + max(counts.values) * 0.02,
                    str(val), ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, max(counts.values) * 1.18)

        ratio = counts.max() / max(counts.min(), 1)
        if ratio > 1.3:
            hints.append(
                f"🟡 **类别不均衡预警**：最多手势 `{counts.idxmax()}` ({counts.max()} 帧) 是最少手势 "
                f"`{counts.idxmin()}` ({counts.min()} 帧) 的 **{ratio:.2f} 倍**。训练 MLP 前建议补采或记录类别权重。"
            )
        else:
            hints.append(f"🟢 **类别均衡良好**：各手势样本量最大/最小比值为 {ratio:.2f}。")

    t, xlabel = get_time_seconds(df, time_col, time_unit)
    # 找出手势标签切换点用于画虚线
    change_xs = []
    if has_label:
        labels = df[label_col].astype(str).to_numpy()
        change_idx = np.where(labels[1:] != labels[:-1])[0] + 1
        change_xs = t[change_idx]

    for gname, info in valid_groups.items():
        ax = axes[ax_idx]
        ax_idx += 1
        for col in info["cols"]:
            y = pd.to_numeric(df[col], errors="coerce")
            ax.plot(t, y, linewidth=1.1, label=col, alpha=0.9)
        for cx in change_xs:
            ax.axvline(cx, color="gray", linestyle=":", linewidth=0.9, alpha=0.7)
        ax.set_title(f"原始波形总览：{gname}（灰虚线为手势切换边界）", fontsize=11, fontweight="bold")
        ax.set_ylabel(info["unit"])
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax + 0.22 * max(ymax - ymin, 1e-6))
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", ncol=min(5, len(info["cols"])), fontsize=8.5, frameon=True)

    axes[-1].set_xlabel(xlabel, fontsize=10)
    out_path = out_dir / "fig1_gesture_overview.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[已生成] {out_path.name}")


def plot_fig2_separability_boxplot(df, valid_groups, label_col, max_channels, out_dir, hints):
    """图 2：各静态手势在不同通道上的箱线图（肉眼判断哪些手势好分、哪些容易混）。"""
    if not (label_col and label_col in df.columns):
        print("[跳过] fig2 需要 label 列才能画不同手势的对比箱线图。")
        return

    all_cols = []
    col_units = {}
    for gname, info in valid_groups.items():
        for c in info["cols"]:
            all_cols.append(c)
            col_units[c] = info["unit"]

    plot_cols = all_cols[:max_channels]
    n = len(plot_cols)
    ncols = 3
    nrows = int(np.ceil(n / ncols))

    gestures = list(df[label_col].astype(str).unique())
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 3.6 * nrows), constrained_layout=True)
    axes = np.array(axes).reshape(-1)

    for idx, col in enumerate(plot_cols):
        ax = axes[idx]
        data_by_g = [
            pd.to_numeric(df.loc[df[label_col].astype(str) == g, col], errors="coerce").dropna().to_numpy()
            for g in gestures
        ]
        bp = ax.boxplot(
            data_by_g,
            labels=gestures,
            patch_artist=True,
            showfliers=True,
            flierprops={"marker": "o", "markersize": 3, "alpha": 0.5, "markerfacecolor": "#E45756"},
        )
        colors = plt.cm.Set2(np.linspace(0, 1, len(gestures)))
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        ax.set_title(f"通道: {col} ({col_units[col]})", fontsize=11, fontweight="bold")
        ax.set_ylabel(col_units[col])
        ax.tick_params(axis="x", rotation=25, labelsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle("图 2：静态手语各手势通道分布箱线图（箱体不重叠 = 区分度好；红点 = 异常毛刺）",
                 fontsize=13, fontweight="bold")
    out_path = out_dir / "fig2_gesture_separability.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[已生成] {out_path.name}")

    # 计算手势对在所有通道归一化后的欧氏中心距，找出最容易混淆的一对手势作为提示
    if len(gestures) >= 2 and len(all_cols) >= 1:
        sub = df[all_cols].apply(pd.to_numeric, errors="coerce")
        norm = (sub - sub.mean()) / (sub.std().replace(0, 1.0))
        norm["_label_"] = df[label_col].astype(str)
        means = norm.groupby("_label_").mean()
        best_pair, min_dist = None, float("inf")
        g_list = list(means.index)
        for i in range(len(g_list)):
            for j in range(i + 1, len(g_list)):
                d = float(np.linalg.norm(means.iloc[i] - means.iloc[j]))
                if d < min_dist:
                    min_dist = d
                    best_pair = (g_list[i], g_list[j])
        if best_pair:
            hints.append(
                f"🔎 **静态可分性线索**：在归一化特征空间中，最接近（未来最可能认混）的一对手势是 "
                f"`{best_pair[0]}` 与 `{best_pair[1]}`（中心距离 {min_dist:.2f}）。请重点在图 2 中对比它俩在哪些手指/姿态通道上有差异！"
            )


def plot_fig3_scale_and_correlation(df, stats_df, valid_groups, out_dir, hints):
    """图 3：各通道量纲跨度对比（对数坐标）+ 通道相关性热力图。"""
    all_cols = [c for info in valid_groups.values() for c in info["cols"]]
    if len(all_cols) < 2:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)

    # 左图：极差量纲对比
    ptp = stats_df.set_index("通道名").loc[all_cols, "极差(Max-Min)"]
    bars = ax1.barh(all_cols, ptp.values, color="#54A24B")
    ax1.set_xscale("log")
    ax1.set_title("图 3A：各传感器通道数值跨度对比（对数坐标）", fontsize=11, fontweight="bold")
    ax1.set_xlabel("极差 Max - Min（对数刻度）")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, ptp.values):
        ax1.text(val * 1.12, bar.get_y() + bar.get_height() / 2,
                 f"{val:.3g}", va="center", fontsize=8.5)
    ax1.set_xlim(right=max(ptp.values) * 4.0)

    positive_ptp = ptp[ptp > 1e-6]
    if len(positive_ptp) >= 2:
        scale_ratio = positive_ptp.max() / positive_ptp.min()
        if scale_ratio > 10:
            hints.append(
                f"🔴 **量纲悬殊预警（MLP 必看！）**：最大跨度通道 `{positive_ptp.idxmax()}` ({positive_ptp.max():.2f}) "
                f"与最小跨度通道 `{positive_ptp.idxmin()}` ({positive_ptp.min():.2f}) 相差 **{scale_ratio:.1f} 倍**！"
                f"输入 MLP 前**必须做标准化（Z-score / Min-Max）**，且后期部署到 STM32 时要把同样的均值/标准差参数固化进 C 代码。"
            )

    # 右图：皮尔逊相关系数热力图
    corr = df[all_cols].apply(pd.to_numeric, errors="coerce").corr().fillna(0.0)
    im = ax2.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax2.set_xticks(range(len(all_cols)))
    ax2.set_yticks(range(len(all_cols)))
    ax2.set_xticklabels(all_cols, rotation=45, ha="right", fontsize=8.5)
    ax2.set_yticklabels(all_cols, fontsize=8.5)
    ax2.set_title("图 3B：传感器通道相关性矩阵（排查冗余通道）", fontsize=11, fontweight="bold")
    for i in range(len(all_cols)):
        for j in range(len(all_cols)):
            val = corr.values[i, j]
            txt_color = "white" if abs(val) > 0.65 else "black"
            ax2.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5, color=txt_color)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Pearson r")

    out_path = out_dir / "fig3_scale_and_correlation.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[已生成] {out_path.name}")


def plot_fig4_static_drift(df_static, valid_groups, time_col, time_unit, out_dir, hints):
    """图 4：静止 60 秒体检 —— 采样间隔稳定性（丢帧检测）+ 各通道零偏漂移检测。"""
    if df_static is None:
        return

    t, xlabel = get_time_seconds(df_static, time_col, time_unit)
    has_time = bool(time_col and time_col in df_static.columns)

    n_groups = len(valid_groups)
    total_rows = n_groups + (1 if has_time else 0)
    fig, axes = plt.subplots(total_rows, 1, figsize=(12, 2.7 * total_rows), constrained_layout=True)
    if total_rows == 1:
        axes = [axes]

    ax_idx = 0
    if has_time:
        ax = axes[ax_idx]
        ax_idx += 1
        dt_ms = np.diff(t) * 1000.0
        dt_ms = dt_ms[np.isfinite(dt_ms) & (dt_ms > 0)]
        med_dt = float(np.median(dt_ms))
        fs_est = 1000.0 / med_dt if med_dt > 0 else 0.0
        drop_cnt = int((dt_ms > 1.5 * med_dt).sum())
        drop_pct = 100.0 * drop_cnt / max(len(dt_ms), 1)

        ax.hist(dt_ms, bins=40, color="#4C78A8", edgecolor="white")
        ax.axvline(med_dt, color="#E45756", linestyle="--", linewidth=1.5,
                   label=f"中位间隔 = {med_dt:.1f} ms (≈ {fs_est:.1f} Hz)")
        ax.set_title(
            f"图 4A：采样间隔 Δt 分布（实测频率 ≈ {fs_est:.1f} Hz，疑似丢帧/卡顿次数 = {drop_cnt}，占比 {drop_pct:.2f}%）",
            fontsize=11, fontweight="bold",
        )
        ax.set_xlabel("相邻两帧时间间隔 Δt (ms)")
        ax.set_ylabel("出现次数")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.35)

        if drop_pct > 1.0:
            hints.append(
                f"🟡 **采样抖动/丢帧预警**：静止测试中实测采样率约 {fs_est:.1f} Hz，有 **{drop_pct:.2f}%** 的帧间隔超过正常值 1.5 倍。"
                f"静态手势影响不大，但后期升级**动态连续手语**时建议让硬件组检查 STM32 定时器中断与串口发送阻塞问题。"
            )
        else:
            hints.append(f"🟢 **采样率稳定**：实测约 {fs_est:.1f} Hz，丢帧率仅 {drop_pct:.2f}%。")

    duration_s = float(t[-1] - t[0]) if len(t) > 1 else 1.0
    drift_alerts = []

    for gname, info in valid_groups.items():
        ax = axes[ax_idx]
        ax_idx += 1
        for col in info["cols"]:
            y = pd.to_numeric(df_static[col], errors="coerce").to_numpy(dtype=float)
            mask = np.isfinite(t) & np.isfinite(y)
            if mask.sum() < 5:
                continue
            tm, ym = t[mask], y[mask]
            # 用头 5% 均值与尾 5% 均值之差衡量净漂移量
            k = max(5, int(len(ym) * 0.05))
            drift = float(ym[-k:].mean() - ym[:k].mean())
            noise_std = float(np.std(ym - np.polyval(np.polyfit(tm, ym, 1), tm)))
            drift_ratio = abs(drift) / max(noise_std, 1e-6)

            ax.plot(tm, ym - ym[:k].mean(), linewidth=1.1,
                    label=f"{col} (净漂移: {drift:+.3f} {info['unit']}, 底噪σ={noise_std:.3f})")
            if drift_ratio > 5.0 and abs(drift) > 1e-3:
                drift_alerts.append(f"`{col}`({duration_s:.0f}s内漂移 {drift:+.3f} {info['unit']})")

        ax.axhline(0, color="black", linestyle=":", linewidth=0.9)
        ax.set_title(f"静止相对变化曲线：{gname}（已减去初始值，理想静止应贴近 0 线）", fontsize=11, fontweight="bold")
        ax.set_ylabel(f"相对变化 ({info['unit']})")
        ymin, ymax = ax.get_ylim()
        n_leg_rows = int(np.ceil(len(info["cols"]) / 2))
        ax.set_ylim(ymin, ymax + (0.18 * n_leg_rows + 0.08) * max(ymax - ymin, 1e-6))
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", ncol=min(2, len(info["cols"])), fontsize=8.5, frameon=True)

    axes[-1].set_xlabel(xlabel, fontsize=10)
    out_path = out_dir / "fig4_static_drift_sampling.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[已生成] {out_path.name}")

    if drift_alerts:
        hints.append(
            f"🔴 **静止零偏/积分漂移严重预警**：手套平放不动时，以下通道发生了明显单向漂移："
            f"{', '.join(drift_alerts)}。**切勿把带持续漂移的绝对数值直接喂给静态手语 MLP**！"
            f"请在报告中分析物理原因（如 IMU 航向角零偏、加速度直接积分导致速度发散），并与硬件老师商讨是否改用相对变化量或剔除该通道。"
        )
    else:
        hints.append("🟢 **静止稳定性良好**：各通道在静止测试期间未发现显著单向漂移。")


def plot_fig5_rewear_consistency(df_rewear, valid_groups, trial_col, out_dir, hints):
    """图 5：同手势重复脱戴测试 —— 检查每次重新佩戴导致的传感器基线偏移。"""
    if df_rewear is None:
        return
    if not (trial_col and trial_col in df_rewear.columns):
        print(f"[跳过] fig5 需要在 rewear_csv 中包含佩戴轮次列 `{trial_col}`。")
        return

    trials = list(df_rewear[trial_col].astype(str).unique())
    n_groups = len(valid_groups)
    fig, axes = plt.subplots(n_groups, 1, figsize=(11, 3.0 * n_groups), constrained_layout=True)
    if n_groups == 1:
        axes = [axes]

    x = np.arange(len(trials))
    shift_notes = []

    for ax, (gname, info) in zip(axes, valid_groups.items()):
        for col in info["cols"]:
            means, stds = [], []
            for tr in trials:
                vals = pd.to_numeric(df_rewear.loc[df_rewear[trial_col].astype(str) == tr, col],
                                     errors="coerce").dropna()
                means.append(float(vals.mean()) if len(vals) else np.nan)
                stds.append(float(vals.std()) if len(vals) > 1 else 0.0)
            means = np.array(means)
            stds = np.array(stds)
            ax.errorbar(x, means, yerr=stds, marker="o", capsize=4, linewidth=1.6, label=col)

            inter_range = float(np.nanmax(means) - np.nanmin(means))
            intra_std = float(np.nanmean(stds))
            if intra_std > 1e-6 and inter_range > 3.0 * intra_std:
                shift_notes.append(f"`{col}`(轮次间极差 {inter_range:.3f}{info['unit']} vs 单次波动σ={intra_std:.3f})")

        ax.set_xticks(x)
        ax.set_xticklabels(trials)
        ax.set_title(f"图 5：同手势重复佩戴一致性 —— {gname}（点=每次佩戴均值，误差棒=单次抖动±1σ）",
                     fontsize=11, fontweight="bold")
        ax.set_ylabel(info["unit"])
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin - 0.05 * max(ymax - ymin, 1e-6), ymax + 0.25 * max(ymax - ymin, 1e-6))
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", ncol=min(5, len(info["cols"])), fontsize=8.5, frameon=True)

    out_path = out_dir / "fig5_rewear_consistency.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[已生成] {out_path.name}")

    if shift_notes:
        hints.append(
            f"🟡 **重复佩戴基线偏移预警**：同一手势脱下手套重戴后，轮次间的基线偏移远大于单次佩戴内的波动："
            f"{', '.join(shift_notes[:4])}。这意味着只靠绝对数值训练 MLP，换一次佩戴准确率就可能掉点！"
            f"建议思考：**是否在 STM32 开机时增加 3 秒“自然张手基准校准”（所有数值减去开机零点）**？"
        )


def main():
    setup_chinese_font()
    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir / CONFIG["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("  第 1 周：数据手套多传感器体检分析工具")
    print("=" * 65)

    df_gesture = read_csv_safe(CONFIG["gesture_csv"])
    df_static = read_csv_safe(CONFIG["static_csv"])
    df_rewear = read_csv_safe(CONFIG["rewear_csv"])

    if df_gesture is None and df_static is None and df_rewear is None:
        print("[错误] 未找到任何 CSV 文件！请先运行 generate_demo_data.py 或修改 CONFIG 中的文件路径。")
        return

    hints = []

    # 1. 现有手势数据统计与画图（核心）
    if df_gesture is not None:
        valid_groups = get_valid_groups(df_gesture, CONFIG["sensor_groups"])
        stats_df = compute_basic_stats(df_gesture, valid_groups, CONFIG["label_col"])
        stats_path = out_dir / "summary_stats.csv"
        stats_df.to_csv(stats_path, index=False, encoding="utf-8-sig")
        print(f"\n[统计表预览] 已保存至 {stats_path.name}:")
        print(stats_df.to_string(index=False))

        # 检查缺失值与毛刺
        total_missing = int(stats_df["缺失数"].sum())
        total_outliers = int(stats_df["疑似毛刺点数(>3.5σ)"].sum())
        if total_missing > 0:
            hints.append(f"🔴 **数据缺失预警**：现有手势数据共发现 {total_missing} 个缺失值(NaN)，训练前必须清洗或插值。")
        if total_outliers > 0:
            hints.append(f"🟡 **异常毛刺提示**：检测到 {total_outliers} 个超过 3.5σ 的疑似尖峰毛刺点，下周建议测试中值滤波。")

        plot_fig1_gesture_overview(
            df_gesture, valid_groups, CONFIG["label_col"], CONFIG["time_col"], CONFIG["time_unit"], out_dir, hints
        )
        plot_fig2_separability_boxplot(
            df_gesture, valid_groups, CONFIG["label_col"], CONFIG["boxplot_max_channels"], out_dir, hints
        )
        plot_fig3_scale_and_correlation(df_gesture, stats_df, valid_groups, out_dir, hints)

    # 2. 静止 60 秒漂移与采样率体检
    if df_static is not None:
        valid_static = get_valid_groups(df_static, CONFIG["sensor_groups"])
        plot_fig4_static_drift(
            df_static, valid_static, CONFIG["time_col"], CONFIG["time_unit"], out_dir, hints
        )

    # 3. 重复佩戴一致性体检
    if df_rewear is not None:
        valid_rewear = get_valid_groups(df_rewear, CONFIG["sensor_groups"])
        plot_fig5_rewear_consistency(
            df_rewear, valid_rewear, CONFIG["trial_col"], out_dir, hints
        )

    # 4. 保存自动体检线索文档
    hints_path = out_dir / "auto_diagnosis_hints.md"
    md_lines = [
        "# 第 1 周传感器自动体检线索（供撰写分析报告参考）\n",
        "> **重要说明**：以下是脚本根据统计阈值自动发现的异常线索，**不是最终结论**。",
        "> 请务必打开 `output/` 目录下的对应 PNG 图片，结合手套硬件物理原理，把这些线索写成你自己的实验分析！\n",
    ]
    for idx, h in enumerate(hints, start=1):
        md_lines.append(f"{idx}. {h}")
    hints_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n" + "=" * 65)
    print(f"[全部完成] 请查看输出目录: {out_dir}")
    print("  - 统计表: summary_stats.csv")
    print("  - 诊断线索: auto_diagnosis_hints.md")
    print("  - 图表文件: fig1 ~ fig5 (.png)")
    print("=" * 65)


if __name__ == "__main__":
    main()
