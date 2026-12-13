# 第 5~6 周预告：ONNX 导出与 STM32Cube.AI 端侧部署四维评测

> **待第 3~4 周静态 MLP 定型后上线配套脚本与 C 头文件导出器。**

## 本周核心任务
1. 使用 `torch.onnx.export` 将最优轻量 MLP 导出为静态输入尺寸的 `.onnx` 文件，并自动生成包含 Z-score 均值/标准差的 STM32 头文件 `scaler_params.h`。
2. 在 **STM32CubeMX / X-CUBE-AI** 中导入 `.onnx`，分别对比 **FP32** 与 **INT8 量化** 生成的 C 代码资源占用。
3. 上板实测并汇报端侧四维权衡表：**端侧准确率（对比 PC 离线误差）、Flash 占用 (KB)、RAM 占用 (KB)、单次推理耗时 (ms)**，验证连续佩戴 10 分钟稳定性。
