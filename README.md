# LieRect-Flow

使用单视角深度点云，在 \(SO(3)\times\mathbb R^3\) 上学习 \(SE(3)\) 等变的抓取位姿速度场。Reflow 将多步位姿积分蒸馏为一步前向。MuJoCo 中的 UR5e 通过逆运动学和关节伺服执行接近、闭合与抬升。

## 可视演示

```bash
.venv/bin/python -B -m sim.env --ur5e --policy reflow --show-points
```

在 WSLg 或 Linux 图形会话中运行。按 **R** 重放。用 `--x-mm`、`--y-mm`、`--yaw-deg` 修改杯子摆放；`--policy tuned` 切换到五步模型。青色点是开始抓取时的一帧深度观测。

## 一键复现

```bash
bash scripts/eval_all.sh
```

默认种子为 **42**。脚本串行实测延迟、运行可视化 UR5e 盲测、生成失败分桶、复用冻结点云做免重训消融、训练四个轻量对照并做配对评估，最后生成轨迹图与三次实际抬杯录像。物理评估窗口请保持打开直至自动结束。延迟采图与录像使用 EGL。脚本更新 `results/` 中的实测数据与图表，已有主策略权重独立保存。报告正文记录本次验收的数据与解释。

复现使用 Python 3.10、MuJoCo 3.17.0、PyTorch 2.6.0+cu124、NumPy 和 Pillow。统计图使用 Matplotlib 3.10.8，可用 `uv pip install --python .venv/bin/python matplotlib==3.10.8` 安装。录像有系统 FFmpeg 时写 MP4，否则输出 GIF。单帧延迟协议需要 CUDA。

## 实验与交付

- [最终研究报告](results/FINAL_REPORT.md)
- [延迟实测](results/latency_summary.md) · [失败归因](results/failure_analysis.md) · [积分器消融](results/ablation_no_retrain.md) · [匹配基线对照](results/baselines_summary.md)
- [遮挡统计图](results/occlusion_bucket_success.png) · [流轨迹对比](results/trajectory_straightness.png)
- [录像路径、帧数与摆放](results/visualization_metadata.json)
- `checkpoints/lierect_flow.pt` 为合成数据权重，`checkpoints/lierect_flow_depth.pt` 为深度微调权重，`checkpoints/lierect_flow_reflow.pt` 为一步蒸馏权重。基线权重写入 `results/baseline_checkpoints/`。
- UR5e 模型随仓库保存，上游版本与许可见 [UR5e 阶段日志](references/12-UR5e工业机械臂接入与可视化抓取.markdown)。

当前实验采用固定杯型、指定桌面区域、单视角深度及 MuJoCo 提供的物体掩码。完整方法、实验口径和适用边界见最终报告。
