# VGGT Global Bundle Adjustment

VGGT 预测位姿 + 深度的全局 Bundle Adjustment 优化。

## 可选全局后端

默认入口保留 `legacy`。用 `global_v2` 启用匹配后旋转平均、闭环拆桥、BATA 全局定位和分阶段 BA。

```bash
python run_ba.py --scene input/lib --pipeline global_v2 --output output/lib_global_v2
python run_ba_dense.py --scene input/lib --sparse_model output/lib_global_v2 --output output/lib_dense_only
```

请为新运行选择未使用的输出目录。第二条命令读取已有模型，只写补充点云。新后端需要原图及全局预测文件，无 GT 也能运行。
详见[输入、参数、断点和报告](docs/global_v2.md)及[固定匹配的累积对照](docs/global_comparison.md)。
[TUM xyz 24 帧实测及复现命令](docs/global_v2_tum_xyz.md)列出了各阶段精度、资源用量和消融结果。
下文的 1° 角滤、每对 500 个观测与历史结果属于旧流程。

## 可选的固定位姿深度优化

已有单目 BA 模型时，可单独校正预测深度，保持相机和稀疏点不变。独立入口默认使用逐帧深度仿射。第二条命令先拟合每帧的四参数保射线深度，再优化 32×32 多视图校正场。详见[四参数与网格优化、输出格式和 TUM 对照结果](docs/depth_refinement.md)。

```bash
python -m utils.global_v2.depth_refinement --scene input/lib --sparse_model output/lib_global_v2 --method affine --output output/lib_depth
python -m utils.global_v2.depth_refinement --scene input/lib --sparse_model output/lib_global_v2 \
  --method joint --four_param_init --grid 32 --output output/lib_depth_four_joint
```

## 单目预设 mono_raco

安装下文的公开 RaCo、DeDoDe-G 和 LoMa-R 依赖及权重后，可用已有的 VGGT 或 Omega 预测运行。使用新输出目录。

```bash
python run_ba.py --scene input/SCENE --profile mono_raco --output output/SCENE_mono_raco
```

预设自动选择 `global_v2`、`geometry`、`raco-dedode-loma-r`、`strict` 和 `--ba_kernels cauchy1`。不指定预设时仍默认运行 legacy，单独指定 `--pipeline global_v2` 仍使用 SuperPoint + LightGlue 和原核组合。缺少可选模型时会报错。公开 LoMa-R 的权重和预处理与外部 RaCo4096 实验并未确认相同。

- 每帧有独立位姿，拒绝 rig 和异步重定位配置。优先通过 `--intrinsics_model` 提供原图标定，否则按组取预测内参中位数，固定到导出。GT 位姿只供评估。无 GT 可加 `--no_gt`。
- `--confidence auto` 优先读取 manifest 的 `confidence` 或 NPZ 的 `confidence_mode`。无标记时，[0,1] 直接用作概率，全部 ≥1 且有值大于 1 时按 Omega 原始分数处理，其余按 score。显式选择 `omega` 使用 `1−1/max(conf,1)`，已在 [0,1] 的概率图保持原值。其他分数可指定 `--confidence score --score_scale 1`。缺失置信度时 auto 使用等权概率。
- 普通场景用 16×16 双向深度共视采样，强候选每方向共视率 ≥10%、至少 8 点、夹角 ≥1.5°、基线比 ≥0.02。保留连通性补边、方向多样性和跨时间候选。每图无向总度数上限 39，`--pairs_file` 和额外回环也要满足上限。
- RaCo 在原图上检测最多 20,000 个真实极大值，NMS 半径 3，开启亚像素定位。过滤非法点、4 px 边界及可选 `views[].mask` 的无效区域。掩码为相对场景目录的原图尺寸单通道图片，非零有效。短边划 32 格，各格按 ranker 降序轮询至最多 4,096 点。LoMa-R 使用 256 维 DeDoDe-G，描述符输入右下补齐到 14 的倍数，匹配使用补边前坐标。保留双向 softmax 乘积严格大于 0.05 的互为最佳匹配。无随机补点、每对 Top-K 截断或 1° 深度硬过滤。

| 阶段 | 预设损失 | 核尺度 | 最多迭代 | 函数容差 |
|---|---|---|---:|---:|
| GP | Huber | 0.1 方向残差 | 100 | 1e-5 |
| 固定旋转 BA | Cauchy | 8 原图 px | 10 | 2e-3 |
| 完整 BA | Cauchy | 1 原图 px | 100 | 1e-5 |
| 条件精化 | Cauchy | 1 原图 px | 100 | 1e-5 |

BA 在二维残差平方范数上施加鲁棒核。删点与补全沿用 6 px@512，Merge 为 4 原图 px，最终清理为 3 px@512，保留正深度、至少三观测、双重 2° 视差与严格拓扑复查。`run.json` 的 `config` 和各阶段 `effective` 记录实际配置。失败时检查相邻的 `<输出名>.failed-*.json` 和终端异常。

对照可显式选 `--features superpoint` 或 `--ba_kernels original`。每个前端先运行到 fixed，再从同一份断点分出两种核。详见[四组配置、断点恢复与 LoopMap 同帧对照](docs/mono_raco.md)。

## 环境配置

```bash
conda create -n VGGT-GA python=3.10 -y
conda activate VGGT-GA
conda install -c pytorch pytorch torchvision -y
python -m pip install -r requirements.txt
```

## 使用方法

### 1. 准备输入

```
input/<scene_name>/
├── images/              # 原始图像
├── predictions.npz      # 含 depth、depth_conf、extrinsics、intrinsics、image_names
└── sparse/
    ├── 0/               # COLMAP 模型 (相机模型、原始分辨率)
    └── 1/               # GT 位姿 (评估用)
```

### 2. 运行

```bash
conda activate VGGT-GA
export CUDA_VISIBLE_DEVICES=0

bash run.sh lib            # 稀疏 BA + eval + plot
bash run.sh lib dense      # 稠密 BA (稀疏 track + 深度反投影)
```

`run.sh` 依次运行 BA、定量评估和轨迹绘制。默认 SuperPoint + LightGlue 权重
`weights/sp_lg_100h.ckpt` 随仓库提供。

`--sp_res` 控制特征提取的长边上限，默认 1600 像素。长边超过上限时等比例缩小，
其余图像保持原始像素。TUM 以 640 × 480、EuRoC 以 752 × 480 提取。
稀疏入口要求各图原始尺寸相同，宽高比介于 0.5 和 2 之间，EXIF 方向为正常或未设置。
图像、深度与相机内参需使用一致的像素坐标系。匹配数据库保存原图坐标。

稀疏入口默认按相机组使用预测内参的中位数。需要固定标定内参时，
`--intrinsics_model` 按图像名读取 COLMAP 二进制模型中的 PINHOLE 内参，
要求同组参数一致且与原图尺寸相符。选对、几何验证、角度过滤、三维初始化和 BA
均使用同一组内参，按各阶段分辨率换算。该选项只读取标定参数，初始位姿来自预测文件。

```bash
python run_ba.py --scene input/lib --intrinsics_model input/lib/sparse/1 \
  --output output/lib_fixed_k
```

上例使用 GT 标定，评估时应注明这一条件。若只比较位姿，可加 `--skip_point_coloring`。
稠密入口保留独立的深度置信度阈值 `--dense_conf 6.0`。对置信度恒为 1 的输入，可设
`--dense_conf 0` 以启用有效深度的反投影。

### 可选匹配前端 RaCo + DeDoDe-G + LoMa-R

稀疏入口默认使用 SuperPoint + LightGlue。未指定预设、仅选择 `--features raco-dedode-loma-r` 时，
RaCo 最多检测 16,384 个候选点，按短边 32 格划分网格，每格按分数排序，轮流选取最多
8,192 个点。LoMa-R 内置的 DeDoDe-G 为这些点计算 256 维描述符，再由 LoMa-R 匹配。
描述符网络在右边和下边补齐 14 像素的 ViT 网格，匹配和内参换算仍使用补边前的尺寸。

以下步骤在项目根目录执行一次。使用 Python 3.10 及以上版本和与 PyTorch 配套的 torchvision。
已验证的组合为 PyTorch 2.4.0、torchvision 0.19.0、kornia 0.8.2、einops 0.8.2。
代码直接导入两个固定版本的源码。

```bash
python -m pip install 'einops>=0.8.1' opencv-python
git clone https://github.com/cvg/RaCo.git third_party/raco_aliked_lightglue/RaCo
git -C third_party/raco_aliked_lightglue/RaCo checkout 35790eb48074ed14839d0fb496b8806caa4e766b
git clone https://github.com/davnords/LoMa.git third_party/LoMa
git -C third_party/LoMa checkout 415caedde23a9ed479172ed174fe4ff7b4514d4b
```

下载官方权重。LoMa-R 初始化时还会加载 DINOv2 和 DaD。已缓存的文件可以跳过，
程序加载前会校验四个文件的 SHA256。也可用 `LOMA_R_WEIGHTS` 指定已有的 `loma_R.pth`。

```bash
hub="$(python -c 'import torch; print(torch.hub.get_dir())')/checkpoints"
mkdir -p weights/raco_aliked_lightglue weights/loma_dedode "$hub"
curl -fL https://github.com/cvg/RaCo/releases/download/v1.0.0/raco.pth -o weights/raco_aliked_lightglue/raco.pth
curl -fL https://github.com/davnords/storage/releases/download/loma/loma_R.pth -o weights/loma_dedode/loma_R.pth
curl -fL https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth -o "$hub/dinov2_vitl14_pretrain.pth"
curl -fL https://github.com/Parskatt/dad/releases/download/v0.1.0/dad.pth -o "$hub/dad.pth"
```

为 RaCo + LoMa-R 指定单独的输出目录。比较前端时，可加
`--pairs_file output/lib/sparse/0/candidate_pairs.txt` 复用默认前端生成的候选图像对。

```bash
python run_ba.py --scene input/lib --features raco-dedode-loma-r \
  --output output/lib_loma_r
```

### 稀疏 BA 常用参数

```
--tau_aa 1.0     AA/GG 角度过滤阈值 (°)
--tau_ga 1.0     Air-Ground 角度过滤阈值 (°)
--topk 500       每对图像最大观测数，设为 0 保留全部
--max_iter 150   BA 最大迭代次数
```

### 3. 输出

稀疏模式 (`output/<scene>/sparse/0/`)，稠密模式 (`output/<scene>/dense/0/`)。

```
├── cameras.bin          # 固定的相机内参 (EXIF 分组)
├── images.bin           # 优化后相机外参
├── points3D.bin         # 优化后 3D 点 (带颜色)
├── results.txt          # 定量评估结果
├── traj_gt_vggt.png     # GT vs VGGT
├── traj_gt_ours.png     # GT vs BA
├── traj_vggt_ours.png   # VGGT vs BA
└── traj_all.png         # GT vs VGGT vs BA
```

## 默认稀疏管线

```
VGGT 预测 (poses, depth, intrinsics)
    │
    ├─ EXIF 相机分组 → 每类独立内参
    ├─ SuperPoint 特征提取 (max 8192)
    ├─ 几何选对（每张图最多 39 对）→ LightGlue 匹配
    ├─ RANSAC 验证 (AA/GG 4px, Air-Ground 跳过)
    ├─ 角度滤波 (AA/GG→1°, Air-Ground→1°)
    ├─ Camera-Disjoint UF → 建 track
    ├─ Top-K 滤波 (K=500/pair)
    ├─ 深度加权 3D 初始化
    ├─ Ceres BA (Huber loss, 16px threshold, 150 iter)
    └─ 点云着色
```

## 关键设计

- 按 EXIF 相机信息分组，每组固定一套内参，避免不同相机共用标定。
- 建轨采用 Camera-Disjoint Union-Find，保证每条轨迹中每张图最多贡献一个观测。
- 同类图像对先做 COLMAP 几何验证，再做双向角度过滤。空地对默认直接做角度过滤。稀疏入口可用 `--ga_geometry essential` 为两种前端开启空地 E-RANSAC。

## 匹配策略

`utils/pairs.py` 的默认选对使用预测深度、外参和对应尺度的内参。每对无向边同时消耗两张图各一个名额，每张图最多 **39** 对，包括补连边。`max_pairs_per_image` 可设置为 1 到 39。与此独立，`--topk 500` 控制每对图像保留的匹配观测数。

1. 在每张深度图采样 16×16 个点，向其他视图做深度一致性检查。普通场景要求双向共视率均至少 10%，每个方向至少 8 个有效投影。混合空地场景按 `Terr_` 前缀分组，同类用 20% 和 8 点，跨类用 5% 和 3 点。
2. 对通过深度检查的点，分别计算两个投影方向的三角化夹角中位数，取较小值。普通候选需要夹角 ≥ 1.5°，相机中心距离 ≥ 两帧典型场景距离均值的 2%。典型场景距离取有效采样点到相机中心的距离中位数。
3. 按共视率、夹角和归一化基线评分，优先连接独立分量。必要时放宽几何条件补连，优先使用有共视证据的边。额外选对时优先考虑邻居少的帧，降低与已有邻居基线方向和光轴都相近的候选权重。默认候选图连通，匹配、建轨和移除低观测帧后仍可能断开。
4. `run_ba.py` 将实际送去匹配的清单写入输出目录的 `candidate_pairs.txt`，包括没有匹配点的图像对。显式 `--pairs_file` 清单若有反向重复、自配对或任一图超过 39 对会报错。`features.json` 记录所用前端、特征分辨率和合并半径。

旧的 `rules`、`distance` 和 `exhaustive` 模式只提供备选边，超过上限时也会裁减。下方历史实验数据来自旧版管线。

## 结果

### test（349 帧，146 空中 + 203 地面）

| 指标 | VGGT | BA | 提升 |
|------|------|-----|------|
| ATE | 0.176m | **0.021m** | +87.9% |
| RRE | 3.46° | 0.69° | +80.1% |
| RTE | 8.64° | 0.98° | +88.7% |
| AUC5 rot | 0.50 | 0.96 | +0.46 |
| AUC5 trans | 0.30 | 0.90 | +0.60 |

![test: GT vs VGGT](assets/test_traj_gt_vggt.png)
![test: GT vs BA](assets/test_traj_gt_ours.png)
![test: VGGT vs BA](assets/test_traj_vggt_ours.png)
![test: 三合一](assets/test_traj_all.png)

### lib（201 帧，123 空中 + 78 地面）

| 指标 | VGGT | BA | 提升 |
|------|------|-----|------|
| ATE | 0.192m | **0.087m** | +54.8% |
| RRE | 2.45° | 1.88° | +23.4% |
| RTE | 2.96° | 1.58° | +46.6% |
| AUC5 rot | 0.61 | 0.72 | +0.11 |
| AUC5 trans | 0.56 | 0.79 | +0.23 |

![lib: GT vs VGGT](assets/lib_traj_gt_vggt.png)
![lib: GT vs BA](assets/lib_traj_gt_ours.png)
![lib: VGGT vs BA](assets/lib_traj_vggt_ours.png)
![lib: 三合一](assets/lib_traj_all.png)

## utils 模块

| 文件 | 功能 |
|------|------|
| `pairs.py` | 基于共视、基线和三角化夹角的匹配对生成 |
| `colmap.py` | COLMAP 二进制读写 |
| `database.py` | COLMAP SQLite 数据库 |
| `metrics.py` | ATE, RPE 评估指标 |

## 测试

```bash
python -m pip install pytest
python -m pytest -q tests
```

测试无需下载额外权重。缺少 LoMa 源码时，依赖其官方匹配过滤函数的测试会跳过。
