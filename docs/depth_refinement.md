# 固定位姿的单目深度优化

已有单目预测和稀疏 BA 模型时，可以单独校正每帧的相机 Z 深度。优化只读取求解后的位姿、内参和稀疏点，不重跑匹配或 BA，不读取 GT 深度，也不更新法线。普通 BA 和稠密点云入口保持原行为。

## 运行

在仓库根目录使用现有环境。每次运行选择一个尚不存在的输出目录。

```bash
python -m utils.global_v2.depth_refinement \
  --scene input/SCENE --sparse_model output/SCENE_mono_raco \
  --method affine --output output/SCENE_depth_affine

python -m utils.global_v2.depth_refinement \
  --scene input/SCENE --sparse_model output/SCENE_mono_raco \
  --method grid --grid 16 --steps 240 --output output/SCENE_depth_grid
```

- `--scene` 按 [global_v2 输入约定](global_v2.md)提供 `images/` 和 `predictions.npz`。如果 BA 使用了 manifest，传入同一份 `--manifest FILE`，保留像素变换、掩码和单位。只支持独立位姿、无畸变针孔投影和相机 Z 深度。
- `--sparse_model` 直接指向含 `cameras.bin`、`images.bin`、`points3D.bin` 的目录。有 `run.json` 时会检查其中可用的输入和模型校验值。按图像名关联视图，按预测顺序输出已注册且定标成功的子集。
- `--confidence auto` 沿用单目置信度处理，也可指定 `probability`、`omega`、`score` 或 `none`。已是概率的输入保持原值。`--memory_mb` 默认 8192，用于输入内存估算。网格优化使用全批量计算，需另外预留计算内存或显存。

## 方法与回退

所有方法先复用稠密导出中的逐帧尺度拟合。在真实稀疏观测处取模型 Z 与预测 Z 的对数比，经中位数和 MAD 筛选后恢复每帧倍率。每帧至少需要 3 个尺度内点，至少 2 帧定标成功。下表的 D 是已经定标的深度。

| `--method` | 校正方式 | 可选参数 |
|---|---|---|
| `scale` | 只输出 D，作为基线 | 无 |
| `affine`（独立入口默认） | 每帧拟合 aD + b | `--regularize` |
| `inverse` | 在逆深度上拟合仿射，输出 D / (a + bD) | `--regularize` |
| `grid` | 用稀疏锚点拟合每帧的对数倍率网格 | 默认 `--grid 16` |
| `joint` | 在网格目标中加入跨视图深度一致性和出界惩罚 | 默认 `--grid 32 --neighbors 5` |

进一步拟合使用经过筛选的 SfM 锚点。要求正深度、点平均误差 ≤2 原图 px、观测重投影误差 ≤2.5 原图 px、至少 4 个合格观测、最大视差 ≥5°。剔除掩码无效、置信度低于 0.5、靠近预测深度跳变和逐帧深度比异常的观测。若全场景没有合格锚点，只有 `scale` 可用。

仿射拟合使用对数深度残差和 Smooth L1 损失。限制斜率为正，所有有效像素相对 D 的对数修正幅度不超过 0.5。`--regularize` 对 16×16 采样位置的对数改变量增加平方惩罚。单帧锚点不足 3 个、缺乏深度变化或求解失败时，该帧回退到 D，原因写入 `views[].affine_status`。

网格边长可选 1、16 或 32。控制量双线性插值后取指数并乘以 D，使用 `align_corners=False`。Adam 学习率 0.025，默认 `--steps 240`，控制量限制在 ±0.5。`--device cpu` 和 `--device cuda` 仅适用于网格方法，默认优先使用可用的 CUDA。目标项权重为锚点 0.25、幅度先验 1、边缘加权平滑 5。联合模式另加多视图项 1 和出界项 0.3。按共享稀疏点数选邻居，每个有向图像对采样 64×64 条射线，固定初始候选和权重，每步重新投影并采样校正后的目标深度。全部图像对都缺乏有效对应时，联合模式报错。

## 读取输出

`depth.npz` 中的 `depth` 已完成定标和校正，**不要再乘 scales**。深度为预测栅格上的 float32 数组，形状为 `[N,H,W]`，无效值为 0。以 `image_names` 关联原图，以 `valid` 选择有效像素。`units` 默认为模型单位，只有物理尺度已知且 manifest 声明为 `m` 时才按米解释。

```python
import numpy as np

with np.load("output/SCENE_depth_affine/depth.npz", allow_pickle=False) as result:
    for name, depth, valid in zip(result["image_names"], result["depth"], result["valid"]):
        print(name, depth.shape, int(valid.sum()), result["units"].item())
```

`Rcw` 为世界到相机旋转，`centers` 为世界坐标光心。`A_depth` 在像素边界坐标中将原图映射至深度图。`K_grid` 已减去半像素，使用数组整数下标作为像素中心。另存每帧初始 `scales` 和方法对应的 `affine_ab` 或 `log_grid`。该文件供下游直接读取，现有点云入口仍读取原场景预测。

`depth.json` 记录输入和输出校验值、缺失和定标失败的视图、逐帧锚点统计、方法参数、耗时及进程资源峰值。网格方法还记录损失分项及多视图支持数。

## TUM RGB-D 对照

使用已有 LoopMap 预测和固定的强先验 BA 模型，逐场景共用同一份相机、内参、稀疏点和有效像素。fr1 的 xyz、desk、desk2、floor、plant、teddy、rpy、room、360 各取 24 帧，共 216 帧，200 帧注册，198 帧有合格的 Kinect 参考深度。GT 仅用于离线评分。每条序列在共同有效像素上计算 SILog = 100 × std(log Z − log GT)，再对 9 条序列等权平均。共 44,181,409 个像素，数值越低越好。

| 方法 | 平均 SILog | 优于原始预测的序列数 |
|---|---:|---:|
| 原始预测 | 7.9697 | — |
| 逐帧定标 | 7.9609 | 7/9 |
| 深度仿射 | 7.9517 | 6/9 |
| 逆深度仿射 | 7.9980 | 4/9 |
| 深度仿射加正则 | 7.9576 | 7/9 |
| 逆深度仿射加正则 | 7.9578 | 6/9 |
| 16×16 锚点网格 | 7.9530 | 8/9 |
| 32×32 锚点网格 | 7.9537 | 8/9 |
| 32×32 多视图联合 | 7.9775 | 5/9 |

深度仿射和 16×16 锚点网格的平均改善都只有约 0.2%。单独换成 `mono_raco` 的 xyz 稀疏模型，原始、逐帧定标、深度仿射、16×16 锚点网格和 32×32 联合的 SILog 依次为 6.5834、6.6489、6.6497、6.6669 和 6.6906。该组未计入主表。效果随稀疏模型变化，建议保留原始预测作对照。

## 测试

```bash
python -m pytest -q tests/test_depth_refinement.py tests/test_refine_inputs.py tests/test_refine_grid.py
```
