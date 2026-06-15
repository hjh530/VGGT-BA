# VGGT Global Bundle Adjustment

VGGT 预测位姿 + 深度的全局 Bundle Adjustment 优化。

## 环境配置

```bash
conda create -n VGGT-GA python=3.10 -y
conda activate VGGT-GA
conda install -c pytorch pytorch torchvision -y
pip install numpy pycolmap roma kornia tqdm pillow matplotlib scipy

# 依赖 vggt-omega 图像加载模块
git clone https://github.com/Linketic/vggt-omega.git /path/to/vggt-omega
# 修改 run_ba.py 中路径: sys.path.insert(0, '/path/to/vggt-omega')
```

## 使用方法

### 1. 准备输入

```
input/<scene_name>/
├── images/              # 原始图像
├── predictions.npz      # VGGT 预测 (depth, extrinsics, intrinsics)
└── sparse/
    ├── 0/               # COLMAP 模型 (相机模型、原始分辨率)
    └── 1/               # GT 位姿 (评估用)
```

### 2. 运行

```bash
conda activate VGGT-GA
export CUDA_VISIBLE_DEVICES=2

bash run.sh test           # 稀疏 BA + eval + plot
bash run.sh lib            # 稀疏 BA + eval + plot
bash run.sh test dense     # 稠密 BA (稀疏 track + 深度反投影)
```

`run.sh` 自动完成 BA 优化、定量评估（结果同步保存到 `results.txt`）、轨迹绘制。

参数（可覆盖，修改 `run.sh` 中命令即可）:
```
--tau_aa 1.0     AA/GG 角度过滤阈值 (°)
--tau_ga 1.0     Air-Ground 角度过滤阈值 (°)
--topk 500       每对图像最大观测数
--max_iter 150   BA 最大迭代次数
```

o6 图像（orientation=6）自动使用 τ=10°。

### 3. 输出

稀疏模式 (`output/<scene>/sparse/0/`)，稠密模式 (`output/<scene>/dense/0/`)：

```
├── cameras.bin          # 优化后相机内参 (EXIF 分组)
├── images.bin           # 优化后相机外参
├── points3D.bin         # 优化后 3D 点 (带颜色)
├── results.txt          # 定量评估结果
├── traj_gt_vggt.png     # GT vs VGGT
├── traj_gt_ours.png     # GT vs BA
├── traj_vggt_ours.png   # VGGT vs BA
└── traj_all.png         # GT vs VGGT vs BA
```

## 管线

```
VGGT 预测 (poses, depth, intrinsics)
    │
    ├─ EXIF 相机分组 → 每类独立内参
    ├─ SuperPoint 特征提取 (max 8192)
    ├─ LightGlue 匹配 → 空地规则配对
    ├─ RANSAC 验证 (AA/GG 4px, Air-Ground 跳过)
    ├─ 角度滤波 (o6→10°, AA/GG→1°, Air-Ground→1°)
    ├─ Camera-Disjoint UF → 建 track
    ├─ Top-K 滤波 (K=500/pair)
    ├─ 深度加权 3D 初始化
    ├─ Ceres BA (Cauchy loss, 150 iter)
    └─ 点云着色
```

## 关键设计

- **EXIF 相机分组**: 不同相机独立内参，避免空地内参冲突导致 BA 退化
- **Camera-Disjoint UF**: 保证同一 track 内无重复相机
- **Air-Ground 跳过 RANSAC**: 空地视角差异大，对极几何不一致，直接使用 LG 原始匹配 + 角度滤波
- **o6 优先**: orientation=6 的图像角度阈值自动放宽到 10°

## 匹配策略

`utils/pairs.py` — 自动检测空地混合场景（`Terr_` 前缀）:

| 配对类型 | 规则 |
|---------|------|
| Air-Air | 15 最近邻 |
| Ground-Ground | 20 帧滑动窗口 |
| Air-Ground | 10 最近邻 (对称，去重) |

## 结果

### test (349 帧: 146 空中 + 203 地面)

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

### lib (201 帧: 123 空中 + 78 地面)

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
| `pairs.py` | 匹配对生成 (空地规则) |
| `colmap.py` | COLMAP 二进制读写 |
| `database.py` | COLMAP SQLite 数据库 |
| `metrics.py` | ATE, RPE 评估指标 |

## 依赖

PyTorch, pycolmap, roma, kornia, numpy, scipy, pillow, tqdm, matplotlib

模型权重: `weights/sp_lg_100h.ckpt` (首次运行自动下载)
