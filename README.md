# 🧤 智能数据手套手语识别：同学任务入口（从这里开始！）

欢迎来到本项目的协作主页！**仓库里已经放好了总数据集**（5 个静态手语：`你、我、好、是、谢谢`，每类 100 条，共 500 条**离散采集值**）。

不用害怕代码和写报告——**不需要你会 Git 命令**，按下面 **3 步** 就能完成第 1 周“数据体检”，并无缝衔接第 2 周“模型结果深度分析”！

> **数据结构速览（11 列离散数据，无时间戳）**：
> `标签` + 5 路手指电压原始 ADC (`CH1_ADC ~ CH5_ADC`) + 2 个姿态角 (`Pitch_deg`, `Roll_deg`) + 3 轴陀螺仪角速度 (`gx_dps`, `gy_dps`, `gz_dps`，单位 °/s)

---

## ✅ 第 1 周任务：先给总数据集做一次全面“体检”

### 第 1 步：一键运行体检脚本，出 5 张高清图（约 5 分钟）

1. 点击本页面右上角绿色按钮 **`<> Code`** → **`Download ZIP`**，解压到你的 **`D:` 盘**。
2. 打开终端（VS Code / PowerShell / Anaconda Prompt），进入解压后的文件夹，**复制粘贴运行**：
   ```bash
   pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
   cd weeks/week01_sensor_checkup
   python sensor_checkup.py
   ```
   > **不需要修改任何路径！** 脚本会自动读取 `data/sign_dataset_v1.xlsx`（5 个 Sheet 自动合并），在 `output/` 里生成 **5 张体检图 + 统计表 `summary_stats.csv` + 预警线索 `auto_diagnosis_hints.md`**。

---

### 第 2 步：对照下表，看懂这 5 张图要“分析什么”

| 生成的体检图 | 你要盯着图看什么？（大白话提问） | 和后面 MLP / STM32 有啥关系？ |
| :--- | :--- | :--- |
| **图 1** 样本数与手指 ADC<br>`fig1_class_and_adc_boxplot.png` | 1. 5 类手势样本数一样多吗？<br>2. 单看 5 路手指 `CH1~CH5_ADC` 的箱子，5 类手势是不是重叠得很厉害？ | 箱子重叠说明单靠原始 ADC 很难区分，需要看清原因。 |
| **图 2** 姿态角与角速度<br>`fig2_attitude_and_gyro_boxplot.png` | 1. `Pitch_deg` 有没有超出正常的 `[-90°, +90°]`？<br>2. 后三列是**角速度 (`dps = °/s`)**，静止手势应在 `0` 附近，为什么 `gy_dps` 整体偏离 `0` 这么多？<br>3. `Pitch` 和 `Roll` 哪个把 5 类手势分得更开？ | 帮硬件组揪出未校准的陀螺仪零偏和发散的俯仰角！ |
| **图 3** 量级与相关性<br>`fig3_scale_and_correlation.png` | 1. ADC 数值接近 4000，姿态角不到 200，不归一化直接喂 MLP 会怎样？<br>2. 盯着图 3B 左上角 5×5 红块：为什么 5 根手指相关系数高达 `0.9+`？ | 决定 MLP 标准化参数（需固化到 STM32）和硬件通道串扰排查。 |
| **图 4** 采集顺序阶梯检查<br>`fig4_batch_block_check.png` | 按行号 `1~100` 画出来，是不是约每 15 条就出现一次阶梯跳变、组内 `Pitch` 呈斜坡滑落？ | **关键防坑**：说明数据是分批连录拼起来的！直接随机 8:2 划分会造成严重**数据泄露**！ |
| **图 5** 原始 vs 5 指相对指纹<br>`fig5_pca_raw_vs_centered.png` | 对比图 5A 和 5C：每行减去 5 指均值后（消除整体共模上下跳变），`你/我/好/是/谢谢` 的 5 指相对形状有啥不同？ | 启发第 2 周最重要的特征工程：“去公共基线相对弯曲度”。 |

---

### 第 3 步：打开网页表单，贴图 + 填空交作业（约 15 分钟）

1. 点本页面最上方 **`Issues`** → 点绿色按钮 **`New issue`**；
2. 选 **`📊 [第1周] 真实离散数据体检提交单`**；
3. 把 `output/` 里的 5 张 PNG 直接**拖进对应框里（或 `Ctrl+V` 粘贴）**，照提示把 `___` 换成你的真实数字和物理猜测；
4. 勾完底部自查框，点 **`Submit new issue`** 即可！老师会直接在页面下方点评追问。

> 不知道怎么写才不算“流水账”？👉 点这里看 **[📖 1 分钟看懂：怎么写分析才不会被打回](docs/ANALYSIS_AND_REPORT_GUIDE.md)**。

---

## 🧠 第 2 周进阶预览：训练好 MLP 后，怎么分析模型结果？

等第 1 周体检通过后，直接进入 [weeks/week02_dataset_preprocess/README.md](weeks/week02_dataset_preprocess/README.md) 运行 `python model_result_analysis.py`，学会用 **6 大维度**解剖训练好的轻量 MLP（严禁只报一个准确率！）：
1. **防泄露对比**：随机 5 折 vs 跨批次块 5 折（揭穿虚高准确率！）
2. **混淆矩阵**：到底哪两类手语最容易认混？
3. **传感器消融实验**：对比原始 ADC / 去基线相对 ADC / 姿态角 / 角速度谁在干活、谁在拖后腿
4. **置换特征重要性**：打乱哪个特征准确率暴跌？打乱哪个特征准确率反而上升（抓出“内鬼特征”）？
5. **预测置信度分布**：判错样本是不是盲目高自信？STM32 端侧该怎么定拒识阈值？
6. **Top Bad Case 逐例尸检**：翻出最离谱的错判行号，回溯原始传感器数据找错因！

---

## 🔧 发现硬件/数据异常怎么反馈？

在图里发现 `Pitch` 超限、`gy_dps` 零偏或 5 路 ADC 串扰时，点 **`Issues` → `New issue` → `🔧 [软硬协同] 硬件/固件/传感器问题反馈单`**，贴图并 `@硬件老师` 或硬件同学！

---

<details>
<summary><b>🗺️ 点我展开：12 周完整规划、STM32 + ONNX + MLP 路线与全部文档目录</b></summary>

### 技术路线（静态手语打基础 → 动态连续手语扩展）
`PyTorch / Sklearn 轻量 MLP` → `导出 .onnx` → **`STM32Cube.AI (X-CUBE-AI)` 自动 INT8 量化转 C 代码** → 烧录 STM32 实时推理（`7→32→16→5` 轻量 MLP 仅占 ~1 KB Flash，推理 < 1 ms）

* 🔌 [硬件与真实 11 列数据协议表 (`hardware/DATA_PROTOCOL.md`)](hardware/DATA_PROTOCOL.md)
* 📖 [D-C-A-I 实验分析法与五条红线 (`docs/ANALYSIS_AND_REPORT_GUIDE.md`)](docs/ANALYSIS_AND_REPORT_GUIDE.md)
* 🐣 [零基础 5 分钟 Git/GitHub 交代码指南 (`docs/GIT_FOR_BEGINNERS.md`)](docs/GIT_FOR_BEGINNERS.md)
* 📒 [全组实验总账本 (`EXPERIMENT_LOG.md`)](EXPERIMENT_LOG.md)
* 📂 [第 1 周真实数据体检包 (`weeks/week01_sensor_checkup/`)](weeks/week01_sensor_checkup/README.md)
* 📂 [第 2 周 MLP 模型结果与消融分析包 (`weeks/week02_dataset_preprocess/`)](weeks/week02_dataset_preprocess/README.md)

</details>
