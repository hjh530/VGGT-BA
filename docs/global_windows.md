# 从已有分窗预测拼接全局预测

已有全局 `predictions.npz` 时直接运行 `global_v2`。仅有分窗预测时，可按时间顺序传入两个或更多 NPZ。上游可每窗取 40 个时间组，相邻窗共享 20 组。本工具不推理图像，不猜测同步关系。

```bash
python -m utils.global_v2.windows \
  --windows win0.npz win1.npz win2.npz \
  --links links.json --output input/stitched
```

输出必须是新目录。完成后将同名原图放到 `input/stitched/images/`，即可运行

```bash
python run_ba.py --pipeline global_v2 --scene input/stitched --output output/stitched_global_v2
```

## 输入契约

- 所有窗使用相同的原始文件名、像素网格及裁剪和补边规则。同名图必须有严格的逐像素对应。不同帧之间只有检索相似度时不能作为 3D–3D 对应。
- 各窗的 `image_names` 为长度 N 的唯一字符串数组，`extrinsics` 为 W2C 的 `[1,N,3,4]`，`intrinsics` 为深度网格的无畸变 K，形状 `[1,N,3,3]`。深度 `depth` 为相机 Z，形状 `[1,N,H,W,1]`，与该窗相机中心同尺度。像素中心为 `(x+0.5,y+0.5)`。
- 可选的 `depth_conf` 和布尔型 `valid_mask` 形状均为 `[1,N,H,W]`。提供置信度时所有窗都需提供。仅当明确了解分值含义时才设置 `--min_conf`。
- 默认检查相邻窗的全部同名图。`--links` 用 JSON 列表添加非相邻重叠和回环，或限制相邻边使用的共同图像。窗口编号从 0 开始，`images` 可省略。下例要求窗 0、2 都实际包含 `common.png`。

```json
[
  {"i": 0, "j": 1, "kind": "adjacent"},
  {"i": 0, "j": 2, "kind": "loop", "images": ["common.png"]}
]
```

## 几何与报告

取两窗掩码、正有限深度与有效置信度的交集，再从每张同名图采样最多 256 个像素。反投影使用该窗自己的 K 和 W2C。每条边用三点 RANSAC 及 Umeyama 重估窗 j 到窗 i 的 Sim(3)。默认内点阈值为窗 i 采样 Z 中位数的 2%，要求至少 12 个内点且占比至少 30%。以支持率优先的生成树初始化，固定首窗，联合优化全部有效相邻和回环边。每条边的相对旋转向量、对数尺度差和归一化平移误差共用一个 Cauchy 核。窗图断开或求解失败时拒绝发布。

对每个窗的变换 `(s,Q,t)`，同步执行 `C' = s Q C + t`、`R' = R Qᵀ`、`z' = s z`，重新计算 `t_CW' = −R' C'`。重复图像采用首次出现窗的整套位姿、K 和深度，避免混用不同窗的尺度。无效深度写零。

输出 `predictions.npz` 和 `stitch.json`。报告包含输入摘要、每条边的共同像素与内点数、拟合与联合优化后的 3D RMS、各窗变换、重复图归属、求解器、代价和耗时。RMS 使用每条边目标窗自身的模型单位。可用 `--memory_mb` 限制估计工作集，深度输出用磁盘临时数组，需为临时数组及压缩结果预留空间。
