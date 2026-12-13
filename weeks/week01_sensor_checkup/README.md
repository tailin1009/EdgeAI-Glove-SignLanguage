# 第 1 周实操指南：数据手套多传感器“体检”工具包

> **本周目标（零门槛起步）**：**先不训练任何 AI 模型！** 用这个工具包把我们手套现有的 CSV 数据彻底“照一遍 X 光”，看懂电压、加速度、速度、转向角长什么样，找到噪声、漂移和量纲问题，为后面训练 **MLP → 导出 ONNX → 部署到 STM32** 打下扎实基础。

---

## 第一步：安装 3 个最基础的 Python 库（只需做一次）

打开终端（PowerShell / Anaconda Prompt / VS Code 终端），运行：

```bash
pip install numpy pandas matplotlib -i https://pypi.tuna.tsinghua.edu.cn/simple
```

---

## 第二步：先用“演练数据” 10 秒跑通流程（建立信心）

在当前文件夹下依次运行两条命令：

```bash
python generate_demo_data.py
python sensor_checkup.py
```

运行成功后，打开新生成的 `output/` 文件夹，你会看到：
* `summary_stats.csv` —— 各通道统计表（均值、标准差、极差、毛刺数）
* `auto_diagnosis_hints.md` —— 自动体检红黄绿预警线索
* `fig1_gesture_overview.png` ~ `fig5_rewear_consistency.png` —— 5 张体检高清图

---

## 第三步：换成你们自己的真实手套 CSV 数据！

1. 把你们手套采集好的 CSV 文件放到当前目录（比如新建 `data_real/` 文件夹放进去）。
2. 用 Excel 或记事本打开你们的 CSV，看清**第一行的表头列名**（例如 `time, v1, v2, v3, v4, v5, ax, ay, az, speed, angle, gesture`）。
3. 打开 `sensor_checkup.py`，**只需要修改顶部 `CONFIG = { ... }` 区域**：
   * 把 `gesture_csv` 改成你们自己手势数据的路径（如 `"data_real/my_gestures.csv"`）；
   * 如果还没采集“静止 60 秒”或“重戴 5 次”数据，先把 `static_csv` / `rewear_csv` 设为 `None`（脚本会自动跳过，不会报错！）；
   * 把 `time_col`、`label_col` 和 `sensor_groups` 里的列名改成你们 CSV 第一行真实的名字。
4. 再次运行：
   ```bash
   python sensor_checkup.py
   ```

---

## 第四步：看图诊断速查表（怎么写进本周报告？）

| 图片文件 | 你要重点盯哪里？ | 和后面 STM32 + MLP 有什么关系？ |
| :--- | :--- | :--- |
| **图 1** (`fig1_gesture_overview.png`) | 各手势样本数是否严重不均？波形有没有突然飙飞的孤立尖峰毛刺？ | 样本不均会让 MLP 偏心；尖峰毛刺决定下周是否需要加中值滤波。 |
| **图 2** (`fig2_gesture_separability.png`) | 哪两类静态手势的“箱子”上下叠在一起？哪根手指区分度最好？ | 如果箱子已经分得很开，一个极小的 MLP（几 KB）就能在 STM32 跑到 95%+！叠在一起的手势就是未来最容易认混的 Bad Case。 |
| **图 3** (`fig3_scale_and_correlation.png`) | 图 3A 里最大和最小通道的数值跨度是不是差了十几倍甚至上百倍？ | 跨度悬殊会导致 MLP 训练跑偏，必须做标准化；**标准化参数将来要同步写进 STM32 代码里**。 |
| **图 4** (`fig4_static_drift_sampling.png`) | 丢帧率高不高？静止不动时，速度/转向角是不是一直在往一个方向飘？ | 静止都会飘的通道绝不能把绝对值直接喂给静态手语 MLP；高丢帧率会影响后期动态连续手语的滑动窗口长度。 |
| **图 5** (`fig5_rewear_consistency.png`) | 脱了再戴 5 次，每次曲线上下平移了多少？ | 如果重戴偏移很大，后期 STM32 上电时就需要加一个“3 秒自然张手零点校准”功能。 |

---

## 第五步：填写并提交微报告

打开同目录下的 `WEEK01_REPORT_TEMPLATE.md`（也可复制到 Word 中），对照 `output/` 里的图和 `auto_diagnosis_hints.md` 的线索逐空填写，周五例会前提交给老师。
