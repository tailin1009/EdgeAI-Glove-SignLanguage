# -*- coding: utf-8 -*-
"""
第 2~3 周：训练好 MLP 模型后，如何系统地“分析模型结果与分析数据”？（实战诊断模板）
================================================================================
解决核心问题：“假设模型已经训练出来了，不能只报一个 85% 准确率，该从哪 6 个维度解剖模型？”

本脚本直接在你们真实的 500 条离散手语数据上训练一个轻量 MLP（结构完全对齐 STM32 端侧：
Input -> 32 -> 16 -> 5 类），并自动执行 **6 大科学诊断分析**：
  1. 评估协议对比（揭穿数据泄露）：随机 5 折交叉验证 vs 按“采集批次块”分组交叉验证（GroupKFold）
  2. 混淆矩阵 & 逐类 Precision/Recall/F1（定位到底哪两类手势最容易认混）
  3. 传感器模态消融实验（Ablation Study）：谁在干活？谁在拖后腿？“5指去均值相对差”有没有奇效？
  4. 置换特征重要性（Permutation Importance）：打乱每个特征，看 MLP 准确率掉多少
  5. 预测置信度体检（Confidence Check）：判对 vs 判错样本的最大概率分布（定 STM32 拒识/防抖阈值）
  6. Top Bad Case 逐例“尸检表”（bad_cases_diagnosis.csv）：自动把判错样本的传感器值与真类/错判类中心并排对比

运行方式：
  python model_result_analysis.py
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

# ==============================================================================
# 配置区（直接对接第 1 周真实总数据集）
# ==============================================================================
CONFIG = {
    "data_path": "../week01_sensor_checkup/data/sign_dataset_v1.xlsx",
    "output_dir": "output",
    "label_col": "标签",
    "adc_cols": ["CH1_ADC", "CH2_ADC", "CH3_ADC", "CH4_ADC", "CH5_ADC"],
    "angle_cols": ["Pitch_deg", "Roll_deg"],
    "gyro_cols": ["gx_dps", "gy_dps", "gz_dps"],
    # STM32 轻量 MLP 隐层结构（参数量 < 1000，极度适合 ONNX -> X-CUBE-AI）
    "mlp_hidden": (32, 16),
    "random_state": 42,
    # 自动按“连续采样的批次块”切分（用于检测随机打乱是不是虚高！）
    "adc_jump_threshold": 110.0,
}


def setup_chinese_font():
    candidates = ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 200


def load_data(path_str):
    p = (Path(__file__).resolve().parent / path_str).resolve()
    if not p.exists():
        p = p.with_suffix(".csv")
    if p.suffix.lower() in (".xlsx", ".xls"):
        sheets = pd.read_excel(p, sheet_name=None)
        frames = []
        for sname, sdf in sheets.items():
            sdf = sdf.copy()
            if CONFIG["label_col"] not in sdf.columns:
                sdf[CONFIG["label_col"]] = str(sname)
            frames.append(sdf)
        return pd.concat(frames, ignore_index=True)
    return pd.read_csv(p, encoding="utf-8-sig")


def detect_collection_blocks(df, label_col, adc_cols, angle_cols, jump_thresh):
    """
    自动识别每一类内部“疑似同一批次连续采的块”（根据相邻行 ADC 均值或 Pitch 大幅跳变分段）。
    目的：用 GroupKFold 模拟“用没见过的新批次/新佩戴测试”，揭穿随机 8:2 切分的虚高准确率！
    """
    block_ids = np.zeros(len(df), dtype=int)
    current_block = 0
    for cls_name, idx in df.groupby(label_col, sort=False).groups.items():
        idx_list = list(idx)
        current_block += 1
        adc_m = df.loc[idx_list, adc_cols].mean(axis=1).to_numpy()
        pitch = df.loc[idx_list, angle_cols[0]].to_numpy()
        roll = df.loc[idx_list, angle_cols[1]].to_numpy()
        block_ids[idx_list[0]] = current_block
        run_len = 1
        for k in range(1, len(idx_list)):
            adc_jump = abs(adc_m[k] - adc_m[k - 1]) > jump_thresh
            ang_jump = abs(pitch[k] - pitch[k - 1]) > 25.0 or abs(roll[k] - roll[k - 1]) > 25.0
            # 当出现明显阶梯跳变且当前块已有至少 5 条时切出新块
            if (adc_jump or ang_jump) and run_len >= 5:
                current_block += 1
                run_len = 0
            block_ids[idx_list[k]] = current_block
            run_len += 1
    return block_ids


def build_feature_sets(df, adc_cols, angle_cols, gyro_cols):
    """构建不同传感器组合与特征工程版本，用于系统消融实验。"""
    adc = df[adc_cols].to_numpy(dtype=float)
    adc_rel = adc - adc.mean(axis=1, keepdims=True)  # 去 5 指公共基线后的相对弯曲度
    ang = df[angle_cols].to_numpy(dtype=float)
    gyr = df[gyro_cols].to_numpy(dtype=float)

    rel_names = [f"{c.replace('_ADC', '')}_rel" for c in adc_cols]

    return {
        "全10维原始特征": (np.hstack([adc, ang, gyr]), adc_cols + angle_cols + gyro_cols),
        "仅5路原始ADC": (adc, adc_cols),
        "仅5路去基线相对ADC": (adc_rel, rel_names),
        "仅2个姿态角(Pitch/Roll)": (ang, angle_cols),
        "仅3轴角速度(gx/gy/gz)": (gyr, gyro_cols),
        "原始ADC + 姿态角(去角速度)": (np.hstack([adc, ang]), adc_cols + angle_cols),
        "去基线相对ADC + 姿态角": (np.hstack([adc_rel, ang]), rel_names + angle_cols),
        "去基线相对ADC + 仅Roll(去Pitch)": (np.hstack([adc_rel, ang[:, 1:2]]), rel_names + [angle_cols[1]]),
        "原始+相对ADC + 姿态角(12维)": (np.hstack([adc, adc_rel, ang]), adc_cols + rel_names + angle_cols),
    }


def make_mlp():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=CONFIG["mlp_hidden"],
            activation="relu",
            max_iter=600,
            alpha=1e-2,
            random_state=CONFIG["random_state"],
            early_stopping=False,
        )),
    ])


def evaluate_cv(X, y, classes, splitter, groups=None):
    """运行交叉验证并返回完整预测结果（OOF 预测标签、概率矩阵、每折指标）。"""
    n = len(y)
    oof_pred = np.empty(n, dtype=object)
    oof_prob = np.zeros((n, len(classes)), dtype=float)
    fold_accs, fold_f1s = [], []

    splits = splitter.split(X, y, groups) if groups is not None else splitter.split(X, y)
    for tr_idx, te_idx in splits:
        model = make_mlp()
        model.fit(X[tr_idx], y[tr_idx])
        pred = model.predict(X[te_idx])
        prob = model.predict_proba(X[te_idx])
        # 按 classes 顺序对齐概率列
        cls_order = list(model.named_steps["mlp"].classes_)
        aligned_prob = np.zeros((len(te_idx), len(classes)), dtype=float)
        for j, cname in enumerate(cls_order):
            aligned_prob[:, classes.index(cname)] = prob[:, j]
        oof_pred[te_idx] = pred
        oof_prob[te_idx] = aligned_prob
        fold_accs.append(accuracy_score(y[te_idx], pred))
        fold_f1s.append(f1_score(y[te_idx], pred, average="macro"))

    return {
        "acc_mean": float(np.mean(fold_accs)) * 100,
        "acc_std": float(np.std(fold_accs)) * 100,
        "f1_mean": float(np.mean(fold_f1s)) * 100,
        "oof_pred": oof_pred,
        "oof_prob": oof_prob,
    }


def main():
    setup_chinese_font()
    out_dir = Path(__file__).resolve().parent / CONFIG["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(CONFIG["data_path"])
    label_col = CONFIG["label_col"]
    adc_cols = CONFIG["adc_cols"]
    angle_cols = CONFIG["angle_cols"]
    gyro_cols = CONFIG["gyro_cols"]

    classes = list(df[label_col].astype(str).unique())
    y = df[label_col].astype(str).to_numpy()
    blocks = detect_collection_blocks(df, label_col, adc_cols, angle_cols, CONFIG["adc_jump_threshold"])

    print("=" * 72)
    print("  模型结果与数据联合深度分析工具（轻量 MLP: Input -> 32 -> 16 -> 5）")
    print(f"  样本数: {len(df)} | 类别: {classes} | 自动检出采集批次块数: {len(np.unique(blocks))}")
    print("=" * 72)

    feature_sets = build_feature_sets(df, adc_cols, angle_cols, gyro_cols)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=CONFIG["random_state"])
    gkf = GroupKFold(n_splits=5)

    # ------------------------------------------------------------------
    # 1. 系统消融实验：对比“随机5折” vs “跨批次块5折”
    # ------------------------------------------------------------------
    ablation_rows = []
    results_cache = {}
    for name, (X, fnames) in feature_sets.items():
        res_rand = evaluate_cv(X, y, classes, skf)
        res_grp = evaluate_cv(X, y, classes, gkf, groups=blocks)
        results_cache[name] = (res_rand, res_grp, X, fnames)
        ablation_rows.append({
            "特征方案": name,
            "输入维度": X.shape[1],
            "随机5折准确率(%)": f"{res_rand['acc_mean']:.1f} ± {res_rand['acc_std']:.1f}",
            "跨批次5折准确率(%)": f"{res_grp['acc_mean']:.1f} ± {res_grp['acc_std']:.1f}",
            "虚高落差(随机-跨批次)": round(res_rand["acc_mean"] - res_grp["acc_mean"], 1),
            "跨批次Macro-F1(%)": round(res_grp["f1_mean"], 1),
            "_rand_mean": res_rand["acc_mean"],
            "_grp_mean": res_grp["acc_mean"],
            "_grp_std": res_grp["acc_std"],
        })

    ab_df = pd.DataFrame(ablation_rows)
    ab_df.drop(columns=["_rand_mean", "_grp_mean", "_grp_std"]).to_csv(
        out_dir / "ablation_comparison.csv", index=False, encoding="utf-8-sig"
    )
    print("\n[消融与防泄露切分对比总表 ablation_comparison.csv]:")
    print(ab_df.drop(columns=["_rand_mean", "_grp_mean", "_grp_std"]).to_string(index=False))

    # ------------------------------------------------------------------
    # 图 M1：随机划分 vs 跨批次划分 + 传感器消融柱状图
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12.5, 5.4), constrained_layout=True)
    x = np.arange(len(ab_df))
    w = 0.36
    b1 = ax.bar(x - w / 2, ab_df["_rand_mean"], width=w, color="#4C78A8", label="随机 5 折（可能含同批次数据泄露）")
    b2 = ax.bar(x + w / 2, ab_df["_grp_mean"], width=w, yerr=ab_df["_grp_std"], capsize=3,
                color="#F58518", label="跨批次块 5 折（真实新采集泛化能力）")
    ax.set_xticks(x)
    ax.set_xticklabels(ab_df["特征方案"], rotation=22, ha="right", fontsize=9)
    ax.set_ylabel("准确率 Accuracy (%)")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=9.5)
    ax.set_title("图 M1：传感器消融实验 & 随机切分 vs 跨批次切分对比（差距越大 = 过拟合越严重！）",
                 fontsize=12, fontweight="bold")
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=8)
    for bar, err in zip(b2, ab_df["_grp_std"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + err + 1.5,
                f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    fig.savefig(out_dir / "fig_m1_ablation_and_split_compare.png")
    plt.close(fig)
    print("[已生成] fig_m1_ablation_and_split_compare.png")

    # ------------------------------------------------------------------
    # 图 M2：对比“全10维原始特征”在 随机5折 vs 跨批次5折 下的混淆矩阵
    # ------------------------------------------------------------------
    res_rand_10, res_grp_10, X_10, fnames_10 = results_cache["全10维原始特征"]
    # 同时挑出跨批次最优方案
    best_name = ab_df.loc[ab_df["_grp_mean"].idxmax(), "特征方案"]
    _, res_grp_best, X_best, fnames_best = results_cache[best_name]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)
    cm_specs = [
        (f"全10维 · 随机5折\n(Acc={res_rand_10['acc_mean']:.1f}%)", res_rand_10["oof_pred"]),
        (f"全10维 · 跨批次5折\n(Acc={res_grp_10['acc_mean']:.1f}%)", res_grp_10["oof_pred"]),
        (f"跨批次最优【{best_name}】\n(Acc={res_grp_best['acc_mean']:.1f}%)", res_grp_best["oof_pred"]),
    ]
    for ax, (title, preds) in zip(axes, cm_specs):
        cm = confusion_matrix(y, preds, labels=classes)
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, fontsize=10)
        ax.set_yticklabels(classes, fontsize=10)
        ax.set_xlabel("模型预测标签")
        ax.set_ylabel("真实手势标签")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        for i in range(len(classes)):
            for j in range(len(classes)):
                val = cm[i, j]
                ax.text(j, i, str(val), ha="center", va="center", fontsize=10,
                        fontweight="bold" if i == j else "normal",
                        color="white" if val > 50 else "black")
    fig.suptitle("图 M2：混淆矩阵对比（对角线越深越好；非对角线数字 = 最容易认混的手势对！）",
                 fontsize=12.5, fontweight="bold")
    fig.savefig(out_dir / "fig_m2_confusion_matrices.png")
    plt.close(fig)
    print("[已生成] fig_m2_confusion_matrices.png")

    # 打印跨批次全10维分类细表（显式传入 labels=classes 防止 Unicode 排序错位！）
    print("\n[全10维 · 跨批次5折 逐类详细指标]:")
    print(classification_report(y, res_grp_10["oof_pred"], labels=classes, target_names=classes, digits=3))

    # ------------------------------------------------------------------
    # 图 M3：置换特征重要性（基于跨批次验证，看 MLP 真正依赖哪些传感器）
    # ------------------------------------------------------------------
    imp_accum = np.zeros(len(fnames_10), dtype=float)
    n_splits_cnt = 0
    for tr_idx, te_idx in gkf.split(X_10, y, blocks):
        m = make_mlp()
        m.fit(X_10[tr_idx], y[tr_idx])
        pi = permutation_importance(m, X_10[te_idx], y[te_idx], n_repeats=15,
                                    random_state=CONFIG["random_state"], scoring="accuracy")
        imp_accum += pi.importances_mean
        n_splits_cnt += 1
    imp_mean = (imp_accum / n_splits_cnt) * 100.0
    order = np.argsort(imp_mean)

    fig, ax = plt.subplots(figsize=(9.5, 5.0), constrained_layout=True)
    bar_colors = ["#E45756" if v <= 0 else "#54A24B" for v in imp_mean[order]]
    bars = ax.barh(np.array(fnames_10)[order], imp_mean[order], color=bar_colors)
    ax.axvline(0, color="black", linewidth=1.0)
    ax.set_xlabel("打乱该特征后，跨批次准确率平均下降幅度 (百分点 %)")
    ax.set_title("图 M3：MLP 置换特征重要性（绿条越长越有用；红条 ≤ 0 说明该特征在帮倒忙/无贡献！）",
                 fontsize=11.5, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, v in zip(bars, imp_mean[order]):
        offset = 0.25 if v >= 0 else -0.25
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, bar.get_y() + bar.get_height() / 2, f"{v:+.2f}%", va="center", ha=ha, fontsize=9)
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin - 2.0, xmax + 2.5)
    fig.savefig(out_dir / "fig_m3_feature_importance.png")
    plt.close(fig)
    print("[已生成] fig_m3_feature_importance.png")

    # ------------------------------------------------------------------
    # 图 M4：预测置信度分布（判对 vs 判错） + 拒识阈值权衡曲线
    # ------------------------------------------------------------------
    oof_pred = res_grp_best["oof_pred"]
    oof_prob = res_grp_best["oof_prob"]
    max_conf = oof_prob.max(axis=1)
    is_correct = (oof_pred == y)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)
    ax1.hist(max_conf[is_correct], bins=15, range=(0.2, 1.0), alpha=0.72, color="#54A24B",
             label=f"判对样本 (n={is_correct.sum()})")
    ax1.hist(max_conf[~is_correct], bins=15, range=(0.2, 1.0), alpha=0.75, color="#E45756",
             label=f"判错样本 (n={(~is_correct).sum()})")
    ax1.set_title(f"图 M4A：预测置信度分布（模型：{best_name}）\n红柱集中在右侧说明“高自信错判”！",
                  fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("模型输出的最大类别概率 (Confidence)")
    ax1.set_ylabel("样本数")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.35)

    # 右图：不同置信度阈值下的“接受率 vs 接受样本准确率”（STM32 端侧防抖拒识依据）
    ths = np.linspace(0.3, 0.95, 27)
    covs, accs_th = [], []
    for th in ths:
        keep = max_conf >= th
        covs.append(keep.mean() * 100.0)
        accs_th.append(is_correct[keep].mean() * 100.0 if keep.sum() > 0 else np.nan)
    ax2.plot(ths, accs_th, marker="o", linewidth=2, color="#4C78A8", label="保留样本的准确率 (%)")
    ax2.plot(ths, covs, marker="s", linewidth=2, linestyle="--", color="#F58518", label="系统有效输出占比/覆盖率 (%)")
    ax2.set_title("图 M4B：STM32 端侧置信度拒识阈值权衡\n（低于阈值时不输出，减少误触发）",
                  fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("置信度阈值 τ")
    ax2.set_ylabel("百分比 (%)")
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend()
    fig.savefig(out_dir / "fig_m4_confidence_and_threshold.png")
    plt.close(fig)
    print("[已生成] fig_m4_confidence_and_threshold.png")

    # ------------------------------------------------------------------
    # 导出 Top Bad Case 逐例“尸检表”（按高置信度错判排序，最值得排查！）
    # ------------------------------------------------------------------
    class_centers = df.groupby(label_col)[adc_cols + angle_cols].mean()
    bad_idx = np.where(~is_correct)[0]
    bad_rows = []
    for idx in bad_idx:
        true_c = y[idx]
        pred_c = oof_pred[idx]
        conf = float(max_conf[idx])
        adc_mean_sample = float(df.loc[idx, adc_cols].mean())
        bad_rows.append({
            "总表行号": int(idx) + 2,
            "采集块编号": int(blocks[idx]),
            "真实标签": true_c,
            "模型误判为": pred_c,
            "误判置信度": round(conf, 3),
            "样本5指ADC均值": round(adc_mean_sample, 1),
            "真类5指ADC均值": round(float(class_centers.loc[true_c, adc_cols].mean()), 1),
            "误判类5指ADC均值": round(float(class_centers.loc[pred_c, adc_cols].mean()), 1),
            "样本Pitch": round(float(df.loc[idx, "Pitch_deg"]), 1),
            "真类Pitch均值": round(float(class_centers.loc[true_c, "Pitch_deg"]), 1),
            "样本Roll": round(float(df.loc[idx, "Roll_deg"]), 1),
            "真类Roll均值": round(float(class_centers.loc[true_c, "Roll_deg"]), 1),
        })
    bad_df = pd.DataFrame(bad_rows).sort_values("误判置信度", ascending=False)
    bad_df.to_csv(out_dir / "bad_cases_diagnosis.csv", index=False, encoding="utf-8-sig")
    print(f"\n[已生成] bad_cases_diagnosis.csv（共 {len(bad_df)} 条跨批次误判样本，已按“最自信的错判”降序排列）")
    print("Top 8 高置信度 Bad Case 预览:")
    print(bad_df.head(8).to_string(index=False))

    # 估算轻量 MLP 在 STM32 上的参数量与 Flash 预算
    d_in = X_best.shape[1]
    h1, h2 = CONFIG["mlp_hidden"]
    n_out = len(classes)
    params = d_in * h1 + h1 + h1 * h2 + h2 + h2 * n_out + n_out
    print("\n" + "=" * 72)
    print(f"[STM32 端侧资源预估] 最优轻量 MLP ({d_in} -> {h1} -> {h2} -> {n_out}):")
    print(f"  总参数量: {params} 个 | FP32 权重体积: {params * 4 / 1024:.2f} KB | INT8 量化后: {params / 1024:.2f} KB")
    print("=" * 72)


if __name__ == "__main__":
    main()
