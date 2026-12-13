# 🧤 EdgeAI-Glove-SignLanguage：基于 STM32 与 ONNX 轻量 MLP 的数据手套手语识别项目

本项目是面向本科生的**跨学科端侧 AI（软件/AI 组 + 硬件/STM32 组）实战培养仓库**。通过规范化的 GitHub 任务表单、实验账本与分周代码脚手架，训练学生完成从**多传感器信号体检 → 规范建库与实验分析 → PyTorch MLP 训练与消融 → ONNX 导出与 STM32Cube.AI 端侧部署**的全链路闭环。

---

## 🎯 技术路线与两阶段演进

```
PyTorch 轻量 MLP  ──(torch.onnx.export)──▶  .onnx 模型  ──(STM32Cube.AI / X-CUBE-AI 量化转C)──▶  STM32 实时推理
```

> **重要提醒**：STM32 裸机 MCU 不直接运行 PC 端 ONNX Runtime；我们使用 **ONNX 作为标准模型交换格式**，由 ST 官方 `STM32Cube.AI (X-CUBE-AI)` 自动完成 INT8 量化并生成纯 C 推理库。

| 阶段 | 周期 | 核心目标 | 关键产出与验收方式 |
| :--- | :---: | :--- | :--- |
| **Phase A · Week 1** | 第 1 周 | **传感器体检与现有数据摸底**（电压/加速度/速度/转向角） | 运行 [week01_sensor_checkup](weeks/week01_sensor_checkup/README.md) 出 5 张体检图，填交 **Week01 GitHub Issue 表单** |
| **Phase A · Week 2** | 第 2 周 | **科学建库、防泄露划分与信号预处理对照** | 确定数据集 V1.0 与校准/滤波/Z-score 方案，登记 `EXPERIMENT_LOG.md` |
| **Phase A · Week 3–4** | 第 3–4 周 | **静态手语 PyTorch MLP + 消融与 Bad Case 分析** | 对比传感器消融、同人 vs 跨佩戴泛化、混淆矩阵尸检 |
| **Phase A · Week 5–6** | 第 5–6 周 | **ONNX 导出 + STM32Cube.AI 部署与四维端侧评测** | 上板实测准确率、Flash/RAM (KB)、单次推理耗时 (ms)、端到端延迟 |
| **Phase B · Week 7–12** | 第 7–12 周 | **扩展至动态连续手语识别 + 软硬闭环联调与总报告** | 滑动窗口 + 动作激活检测 + 时序特征 MLP/轻量 1D-CNN + 状态机防抖 + 结题报告 |

---

## 🚀 同学 3 分钟快速上手（零基础友好双轨制）

为了不让 Git 命令行劝退刚起步的同学，本仓库采用**“网页 Issue 交分析报告 + 渐进式 PR 交代码”**双轨制：

1. **第 1 周立刻开始（零 Git 命令门槛）**：
   * 在 GitHub 页面点击绿色按钮 `Code` → `Download ZIP`（或用 `git clone`）把仓库下载到本地。
   * 安装依赖：`pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`
   * 按 [weeks/week01_sensor_checkup/README.md](weeks/week01_sensor_checkup/README.md) 跑通 `sensor_checkup.py` 得到 5 张高清图。
   * 回到 GitHub 网页，点击顶部 **`Issues` → `New issue` → 选择 `📊 [第1周] 传感器体检与数据摸底提交单`**，直接把 `output/` 里的图片 `Ctrl+V` 贴进网页表单，逐空填写提交即可！
2. **软硬协同遇到问题**：
   * 发现丢帧、漂移、传感器异常时，凭波形图点击 **`Issues` → `New issue` → 选择 `🔧 [软硬协同] 硬件/固件/传感器问题反馈单`** 并 `@硬件老师` 或硬件同学。
3. **第 2 周起提交代码、实验账本与个人报告**：
   * 请先花 5 分钟阅读 [docs/GIT_FOR_BEGINNERS.md](docs/GIT_FOR_BEGINNERS.md)，把个人产出放入 `submissions/<姓名>/` 并提交 Pull Request，勾选自查红线等待老师审阅合并。

---

## 📁 仓库目录导航

```text
EdgeAI-Glove-SignLanguage/
├── .github/
│   ├── ISSUE_TEMPLATE/             # 强制规范化的网页提交表单（第1周体检 / 通用实验分析 / 软硬协同反馈）
│   └── PULL_REQUEST_TEMPLATE.md    # 提交代码与报告 PR 时的五条红线自查表
├── docs/
│   ├── ANALYSIS_AND_REPORT_GUIDE.md  # D-C-A-I 四步实验分析法 + 正反案例 + 五条打回红线（必读！）
│   └── GIT_FOR_BEGINNERS.md          # 零基础本科生 5 分钟 Git/GitHub 交作业指南
├── hardware/
│   └── DATA_PROTOCOL.md            # 软硬交界面契约：STM32 型号、采样率、CSV 表头与物理单位定义
├── weeks/
│   ├── week01_sensor_checkup/      # [已上线] 第 1 周传感器体检画图 + 统计脚本 + 填空模板
│   ├── week02_dataset_preprocess/  # [预告] 第 2 周规范建库与预处理对照
│   ├── week03_04_mlp_analysis/     # [预告] 第 3~4 周 PyTorch MLP 与消融/Bad Case 分析
│   ├── week05_06_stm32_onnx/       # [预告] 第 5~6 周 ONNX -> X-CUBE-AI -> STM32 部署评测
│   └── week07_12_dynamic_sign/     # [预告] 第 7~12 周动态连续手语扩展
├── submissions/                    # 同学们按个人/小组归档报告与专属脚本的目录
├── EXPERIMENT_LOG.md               # 全组共享实验总账本（每次成功或失败实验均须登记！）
├── requirements.txt                # Python 极简依赖清单
└── .gitignore                      # 防止误传大 CSV 数据集、本地缓存和临时图
```

---

## 📏 老师批改的“五条一票打回红线”

提交任何 Issue 或报告前请务必对照（详见 [docs/ANALYSIS_AND_REPORT_GUIDE.md](docs/ANALYSIS_AND_REPORT_GUIDE.md)）：
1. **无坐标轴/无物理单位/无图注** → 打回；
2. **只贴黑框终端截图、无整理后的表格与均值±标准差** → 打回；
3. **未写清训练/测试集防泄露划分方式（同人随机打乱视为无效）** → 打回；
4. **看图不说话（无“定量描述 + 物理/算法归因 + 下一步假设”）** → 打回；
5. **只报喜不报忧、全篇无 Bad Case 或失败案例分析** → 打回。
