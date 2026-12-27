# 从外部相似度选择回环候选

```bash
python -m utils.global_v2.loops --similarity scores.npz \
  --manifest views.json --output retrieval
python run_ba.py --pipeline global_v2 --scene input/lib --manifest views.json \
  --loops retrieval/pairs.txt --output output/lib_with_loops
```

`scores.npz` 包含一维唯一字符串数组 `image_names` 和同序、对称、有限的浮点矩阵 `similarity`，大小为 N×N，值域为 [−1,1]。可在标量字符串 `source` 中记录检索模型及版本。这里只消费外部提供的相似度，未内置 SALAD 推理。没有相似度时，仍可直接向 `--loops` 传入真实的外部候选对文件。

`views.json` 使用重建时的 manifest。每个 view 的 `name` 与矩阵中的文件名一一对应，`timestamp` 使用真实秒数。单相机使用独立策略，要求时间差大于 5 秒、相似度大于 0.75。为避免重复计算，按时间从早到晚生成无向候选，每幅查询图只考虑较晚图像。

固定 rig 还需提供 `device_id`、`body_id`、`sensor_id` 和标定的 `rig.T_CB`，并在 `rig.up_sensors` 列出所有上视传感器 ID，没有上视相机时显式给空列表。主匹配和佐证匹配都排除上视。对主匹配的两个同步组，要求有另一对不复用主物理相机且相似度大于 0.60 的视图。用主匹配的 `R_CB,jᵀ R_CB,i` 估计机身间方向变换，检验变换后的佐证光轴夹角。容差 `--direction_deg 30` 是可调的工程假设。

输出在新目录中，每张查询图分别筛选两份清单。

- `pairs.txt` 和 `visual.json` 保留分数最高的 39 个合格候选，无时间抑制。前者用于特征匹配，后者保留原始分数、时间和可用的佐证。回环可绕过局部选对上限，仍需验证真实匹配。
- `window_candidates.json` 在完整排序中独立选取至多 10 个候选。按分数降序，同设备的已选目标时刻前后 `--nms_seconds 1` 秒内不重复取样。抑制半径为可调整的适配参数。这些图像对用于确定待共同预测的窗口。相似图像不能直接视为同一像素网格。拼接仍需分窗预测提供实际同名图，见 [分窗拼接](global_windows.md)。
- `retrieval.json` 记录输入文件摘要、外部来源、筛选参数、策略和候选数量。预算用 `--memory_mb` 设置。
