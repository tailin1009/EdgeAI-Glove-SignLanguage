# 🐣 零基础本科生 5 分钟 GitHub 交作业指南

> 别被 Git 吓到！本项目分两步上手：**第 1 周全程用浏览器网页交作业，0 行 Git 命令**；第 2 周起只需要学最简单的 4 步就能规范交代码。

---

## 阶段一（第 1 周）：纯网页零门槛交作业（推荐立刻上手）

1. **下载代码**：打开本仓库 GitHub 网页 → 点右上角绿色 **`<> Code`** 按钮 → 点 **`Download ZIP`** → 解压到你的 `D:\` 盘。
2. **本地跑脚本**：按 `weeks/week01_sensor_checkup/README.md` 运行 `sensor_checkup.py`，得到 `output/` 里的 5 张 PNG 图片和 `summary_stats.csv`。
3. **网页交分析报告**：
   * 回到本仓库 GitHub 页面，点顶部 **`Issues`** 标签 → 点绿色 **`New issue`** 按钮；
   * 选择 **`📊 [第1周] 传感器体检与数据摸底提交单`**；
   * 标题改成 `[Week01-传感器体检] 你的姓名 - 一句话核心发现`；
   * 在对应文本框里直接把 `output/` 里的 PNG 图片 **拖进去或 `Ctrl + V` 粘贴**，填完所有带 `*` 的空位，勾完底部自查框；
   * 点 **`Submit new issue`** 即可！老师会在你的 Issue 下面直接回复点评和追问。

---

## 阶段二（第 2 周起）：用 Git 提交个人报告与代码（极简 4 步）

> 推荐使用 **VS Code** 左侧的“源代码管理”图形化按钮，或者在终端里照抄下面 4 条命令：

### 1. 首次克隆仓库到 D 盘（只需做一次）
```bash
git clone <老师发给你的仓库URL>
cd EdgeAI-Glove-SignLanguage
```

### 2. 每次开始本周任务前：先拉取最新代码，并建一个自己的小分支
```bash
git checkout main
git pull origin main
git checkout -b week02-zhangsan    # 换成当前周数和你的拼音
```

### 3. 把你的个人报告和脚本放到 `submissions/你的姓名/` 文件夹下
> **切记**：不要把几十 MB 的大 CSV 原始数据放进仓库（`.gitignore` 也会自动拦截大部分缓存和输出目录）。只提交 `.py`、`.md`、精简结果图和更新后的 `EXPERIMENT_LOG.md`。

### 4. 提交并推送，在网页发起 Pull Request (PR)
```bash
git status                         # 检查要提交的文件列表，确认没有误放垃圾文件
git add .
git commit -m "week02: 张三完成基线校准与预处理对照分析"
git push -u origin week02-zhangsan
```
推送成功后，打开 GitHub 仓库网页，顶部会出现黄色提示条 **`Compare & pull request`**，点进去勾选自查清单、点提交，等待老师审阅合并即可！
