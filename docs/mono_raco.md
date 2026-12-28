# mono_raco 运行、对照和验证

[README](../README.md) 给出最简入口、依赖及公开权重的安装方法。单目预设复用 [global_v2](global_v2.md) 的匹配后视觉 RA、稳定特征 ID、同图冲突检查、Tarjan 拆桥、共同射线验证、camera-Z 加权初始化、GP 前筛、BATA GP、两阶段 BA、严格关联、条件精化和最终拓扑复查。每次运行独立构造求解配置。固定旋转阶段只更新中心和 XYZ，完整 BA 和精化再优化旋转。Cauchy 1 px 会降低大残差的权重，保留原来的几何验收门限。

## 在同一输入上比较四组配置

以下 Bash 示例假定有 `images/`、`predictions.npz`、原图标定 `sparse/0`、评估参考 `sparse/1` 和 `manifest.json`。没有清单时可去掉 `--manifest`，但缺少可靠同流时间信息时不计算相邻帧 RPE。没有标定时去掉 `--intrinsics_model`。每次运行使用新目录。若已有固定候选清单，给两个前端及恢复命令统一添加 `--pairs_file`。

```bash
set -euo pipefail
S=input/SCENE
D=output/SCENE_controls
A=(--scene "$S" --profile mono_raco --manifest "$S/manifest.json" --intrinsics_model "$S/sparse/0")
for f in superpoint raco-dedode-loma-r; do
  python run_ba.py "${A[@]}" --features "$f" --stop_after fixed --output "$D/${f}_fixed"
  for k in original cauchy1; do
    python run_ba.py "${A[@]}" --features "$f" --ba_kernels "$k" \
      --resume "$D/${f}_fixed" --resume_after fixed --output "$D/${f}_$k"
  done
done
cmp "$D/superpoint_fixed/pairs.json" "$D/raco-dedode-loma-r_fixed/pairs.json"
```

`original` 使用完整 BA 的 Cauchy 8 px 和条件精化的 Huber 4 px。`cauchy1` 两者均为 Cauchy 1 px。GP 和 fixed 相同。切换组合可以复用 fixed 或更早的兼容断点。已执行的任一求解阶段参数不一致时拒绝恢复。指定不兼容的管线、关联策略或非几何选对会报错。RaCo 预设始终在原图检测，`--sp_res` 仅可用于 SuperPoint 对照。掩码过滤用于 RaCo。两组实测没有提供掩码。显式消融与覆盖写入 `config.overrides`。

### 缓存和无 GT 运行

```bash
python run_ba.py "${A[@]}" --match_cache "$D/raco-dedode-loma-r_fixed" \
  --no_gt --output "$D/no_gt"
python run_ba.py --profile mono_raco --scene "$S" --report_only "$D/no_gt" \
  --gt_model "$S/sparse/1" --output "$D/evaluation"
```

`--match_cache` 指向含 `matches.json` 和 `matches.npz` 的完整运行目录。v5 缓存校验前端参数、预期权重摘要、掩码、图像、预测、相机与像素变换、候选边、源码和数据校验和。更换核组合不改变特征缓存。旧格式或源码版本不兼容时需要重建。每个特征的行号是该图稳定 ID，过滤描述符后用原 ID 写匹配。保存原始分数、空对、有效标记、累计边界和双视图验证掩码。读取时验证每对索引和界限。只复用原始匹配会重新验证几何。复用 fixed 即可同时冻结验证结果。报告重放仅读快照和 GT。

`run.json` 保存四阶段核、单位、参数、停止状态、清理与约束统计。每个阶段的 `effective` 是该步实际配置。查看 `status`、`pose_updated`、`pose_source`、`restored` 和 `stats.skip` 区分未更新位姿、条件跳过与恢复。阶段 CSV、逐视图 CSV、相邻对 CSV 及完整 JSON 分别为 `stages.csv`、`views.csv`、`adjacent.csv` 和 `report.json`。秩亏或观测图断开时保留诊断，退出失败，不发布部分模型，不自动删帧重试。

## 实测

参考提交为 `6ea227b`。以下为本地公开 LoMa-R、RaCo 与 DeDoDe-G 组合的结果。外部 RaCo4096 的描述符、权重和预处理细节未得到同一性验证。公开 RaCo 的采样函数使用窗口宽度，本预设用 7×7 窗口实现半径 3，保留官方 3×3 亚像素定位。LoMa-R 的 ViT 输入在右、下补齐到 14 的倍数。该模型推理时取行列 softmax 乘积，阈值为严格大于 0.05。无外部同权重或 Genesis kitchen 物理前视 cam6 输入，本次未复现 40 帧参考数字。

- 7Scenes redkitchen 的 seq-01 使用已有 VGGT-Omega 预测，按原采样顺序保留 10 帧。原图 640×480，深度 592×448。采用基准提供的名义 K，转换到 COLMAP 后为 (585, 585, 320.5, 240.5)。原始置信度 1.01–72.28，按 Omega 映射一次。19 对，最大度 8。SP 有 4,437 条匹配，RaCo 有 15,959 条，每帧 1,650–2,421 点。缺可靠时间戳，未构造时序指标。
- TUM fr1/xyz 使用已有的 LoopMap 24 帧预测作补充对照，原图 640×480，深度 512×384，固定 K 为 (517.3, 516.5, 319.1, 255.8)。恒为 1 的置信度按概率保留。261 对，最大度 23。SP 有 57,189 条匹配，RaCo 有 238,449 条，每帧 1,916–2,378 点。使用真实 RGB 时间戳评估 23 对同流相邻采样帧。
- 各场景的四组候选、预测、标定、图像和 GT 一致。同前端的两组逐项核对了 matches.npz、matches.json、two_view.json 和 fixed.npz 的 SHA256。八组均全帧注册并独立读回 COLMAP，检查了 K、位姿、XYZ 和双向观测索引。

平移和 ATE 单位为 mm，角度单位为度。旋转使用 Sim(3) 对齐，时序位移报告 RMSE，时序旋转报告中位数。SP 为 SuperPoint + LightGlue。下表仅比较同场景同口径的快照。

| 场景 | 前端 | 核 | Sim(3) ATE | SE(3) ATE | 比例 | 旋转中位 / P90 | 位移 / 旋转 RPE | 点数 / 观测 |
|---|---|---|---:|---:|---:|---|---|---|
| redkitchen | SP | 原始 | 40.496 | 268.25 | 1.64690 | 2.754 / 4.239 | — | 376 / 1505 |
| redkitchen | SP | 双 Cauchy 1 | 38.526 | 273.24 | 1.66843 | 2.808 / 4.211 | — | 357 / 1405 |
| redkitchen | RaCo | 原始 | 46.225 | 271.16 | 1.65562 | 3.490 / 5.142 | — | 997 / 3713 |
| redkitchen | RaCo | 双 Cauchy 1 | 44.088 | 273.19 | 1.66524 | 3.122 / 4.989 | — | 860 / 3178 |
| TUM xyz | SP | 原始 | 10.215 | 40.11 | 0.84764 | 2.553 / 3.565 | 10.630 / 0.527 | 999 / 7894 |
| TUM xyz | SP | 双 Cauchy 1 | 12.130 | 41.88 | 0.84327 | 2.882 / 3.779 | 12.454 / 0.541 | 995 / 7679 |
| TUM xyz | RaCo | 原始 | 8.212 | 40.02 | 0.84645 | 1.645 / 2.403 | 9.879 / 0.641 | 3499 / 22957 |
| TUM xyz | RaCo | 双 Cauchy 1 | 8.868 | 38.71 | 0.85137 | 1.689 / 2.182 | 9.777 / 0.567 | 3427 / 22386 |

| 场景和前端 | 到 fixed 共用秒数 | 原始 / 双 Cauchy 1 分支秒数 | 峰值 RSS / PyTorch 显存 MiB |
|---|---:|---|---|
| redkitchen SP | 3.82 | 1.23 / 1.80 | 998 / 208 |
| redkitchen RaCo | 19.90 | 2.06 / 2.66 | 3119 / 1293 |
| TUM SP | 19.27 | 3.49 / 4.75 | 1043 / 208 |
| TUM RaCo | 36.51 | 12.74 / 23.26 | 3133 / 1293 |

分支时间包括恢复，峰值取共享前缀和后续进程的较大值。耗时没有计入额外的报告重放。TUM 的前端在不同 GPU 上并行，时间仅供本次运行参考。逐阶段和逐帧结果保存在本地 `output/mono_raco/` 下，`comparison.csv` 和 `comparison.json` 保存总表，`omega10/` 和 `tum24/` 的各运行子目录保存完整快照和日志。

**结论**　RaCo 使用双 Cauchy 1 后，redkitchen 的 Sim(3) ATE 下降约 4.6%，TUM 升高约 8.0%。两者重投影中位数均下降，最终观测数也均下降。前馈预测的 Sim(3) ATE 分别为 14.873 和 4.394 mm，均低于该场景的四组 BA 结果。当前样本不足以支持普遍精度提升的结论。

## 与 LoopMap 的同帧对照

**在这两组样本上，原始 LoopMap 的 Sim(3) ATE 和旋转中位误差都低于 `mono_raco` 的最终结果。** 只有 TUM 直接检验了对 LoopMap 预测加 BA 的效果。每组使用相同图像顺序、GT 和[位姿评估函数](../utils/global_v2/report.py)，覆盖全部评估帧。Sim(3) 拟合统一尺度，SE(3) 保留预测尺度。ATE 为轨迹平移误差的 RMSE，表中误差均越小越好。

### TUM fr1/xyz · 24 帧

固定同一份 LoopMap 预测、原图 K 和 261 对几何候选。下表按 RaCo 路径逐阶段比较，两个分支共用至 fixed 的全部结果。RPE 取同一相机的 23 对相邻采样帧，分别报告平移 RMSE 和旋转中位数。

| 阶段 | Sim(3) ATE (mm) | SE(3) ATE (mm) | 旋转中位 / P90 (°) | 平移 RPE (mm) | 旋转 RPE (°) |
|---|---:|---:|---:|---:|---:|
| 原始 LoopMap | **4.394** | 39.870 | **0.565 / 0.901** | **4.980** | **0.334** |
| RA | 4.394 | 39.870 | 0.805 / 1.573 | 5.081 | 0.457 |
| GP | 9.898 | 45.499 | 1.138 / 1.928 | 9.651 | 0.457 |
| 固定旋转 BA | 9.810 | 45.855 | 1.165 / 1.919 | 9.520 | 0.457 |
| 原始核 · 完整 BA | 7.550 | 39.759 | 1.621 / 2.747 | 9.615 | 0.811 |
| 原始核 · 精化后导出 | 8.212 | 40.015 | 1.645 / 2.403 | 9.879 | 0.641 |
| 双 Cauchy 1 · 完整 BA | 8.483 | **38.373** | 1.636 / 2.030 | 9.667 | 0.565 |
| 双 Cauchy 1 · 精化后导出 | 8.868 | 38.713 | 1.689 / 2.182 | 9.777 | 0.567 |

RA 后旋转中位误差已增大。Sim(3) ATE 首次明显升高出现在 GP，早于两种核的分支点。完整 BA 降低了部分误差，两个分支经精化后 ATE 又有所升高。相比原始 LoopMap，默认预设的 SE(3) ATE 从 39.870 降到 38.713 mm，但 Sim(3) ATE、旋转误差和两项 RPE 均增大。

### 7Scenes redkitchen · seq-01 的 10 帧

将 LoopMap 自适应推理的外参转换为相机中心和旋转，逐一核对图像名和顺序后，使用与 Omega 相同的 GT 评估。主对照使用相同的 592×448 balanced 预处理，另列 LoopMap 自带的 512×384 缩放结果。两条 BA 路径均以 VGGT-Omega 预测初始化。缺少可靠时间戳，省略 RPE。

| 预测与后处理 | Sim(3) ATE (mm) | SE(3) ATE (mm) | 旋转中位 / P90 (°) |
|---|---:|---:|---:|
| 原始 VGGT-Omega | **14.873** | 263.122 | **1.186 / 1.751** |
| 原始 LoopMap，592×448 | 41.068 | **151.071** | 2.335 / 3.746 |
| 原始 LoopMap，512×384 | 41.471 | 167.148 | 2.532 / 3.942 |
| Omega + SP，双 Cauchy 1 | 38.526 | 273.245 | 2.808 / 4.211 |
| Omega + `mono_raco` | 44.088 | 273.185 | 3.122 / 4.989 |

这组数据中原始 Omega 的 Sim(3) ATE 最低。由于两条 BA 路径的起点均为 Omega，无法据此判断对 redkitchen 的 LoopMap 预测直接加 BA 会有多少收益。

## 额外验证

额外实测中，TUM 只指定场景、预设和输出目录，使用分组预测中位 K 成功导出。redkitchen 在未提供标定时选出 18 对，进入 GP 时第 10 帧无支撑，观测图有两个分量，已保留失败诊断。该次未发布模型。redkitchen 的四组 BA 对照均使用相同的显式标定。另以完整 RaCo 缓存关闭 GT 运行，成功导出 860 点，随后通过只读报告重放得到相同的 44.088 mm。

```bash
python -m pytest -q tests/test_mono*.py
python -m pytest -q tests
```

从本次提交的文件独立导出后，在 CPU 环境中加载公开 LoMa 依赖运行测试，240 项和 9 个子测试全部通过。覆盖预设与旧默认、真实损失与停止参数、缓存损坏、固定断点分支、无 GT 导出、单桥回流和秩亏诊断。已有 LightGlue 代码产生一条 PyTorch AMP API 弃用警告。
