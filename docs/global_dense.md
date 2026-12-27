# 固定稀疏模型补点

在项目根目录运行以下命令。`--sparse_model` 指向含 `cameras.bin`、`images.bin`、`points3D.bin` 的同一目录。`--scene` 提供原图和生成该稀疏结果时使用的 `predictions.npz`。若有裁剪、补边或自定义尺度信息，附加同一份 `--manifest`。

```bash
python -m utils.global_v2.dense \
  --scene input/lib \
  --sparse_model output/lib_global_v2 \
  --output output/lib_global_v2_dense \
  --stride 4 --neighbors 5 --relative_tol 0.05
```

该入口只读稀疏模型。所有视图按图像名与预测关联，稀疏模型提供投影模型、内参、畸变和位姿。支持 PINHOLE、SIMPLE_PINHOLE、SIMPLE_RADIAL。原图尺寸必须匹配。可用稀疏模型中的已注册视图子集做补点。若 manifest 含固定 rig，需提供完整标定与同步映射。

1. 先核对稀疏观测双向引用。每帧在稀疏观测位置采样有效预测相机 Z，计算 `log(Z_sparse / Z_pred)`。对偏离中位数超过 `max(0.03, 3.5 × 1.4826 × MAD)` 的样本做一次剔除。剩余至少三个样本时，以其中位数的指数作为该帧乘性尺度。
2. 按共用稀疏点数为每个源视图选取至多 `--neighbors` 个有尺度、基线非零的邻居。按 `--stride` 指定的深度图像素步长采样，首个中心为 `(0.5, 0.5)`。用 `A_depth` 的逆变换返回原图像素，去畸变后按 `z q / q.z` 反投影。越界或缺失的深度不参与。
3. 将新增点投到邻居原图并取校正后的邻居深度。在有效投影处计算 `Z_projected / Z_neighbor - 1`。绝对值在容差内算作支持。高于容差表示邻居中该点被遮挡，忽略这张图的投票。低于负容差表示点落在测得表面之前的空闲区域，拒绝该样本。每个样本至少需要一张邻图支持。

输出目录必须为空或尚未创建。程序先在同级临时目录写入数据，核对 PLY 头、字节数和稀疏文件校验值后再发布。没有可用邻居或样本时退出码非零。默认内存预算为 8192 MiB，可用 `--memory_mb` 调整。CPU 逐图分块计算，每块至多 32768 个深度像素。

- `dense.ply` 仅含补充的带色样本。每个顶点记录 XYZ、RGB、原始 COLMAP 图像 ID、源深度像素坐标和支持邻居数。不同图像的样本可能重叠。它们没有加入稀疏点的多视图轨迹。
- `dense.json` 记录逐帧尺度、有效样本、邻居、遮挡、冲突、保留样本、稀疏文件与 PLY 的 SHA256、内存和耗时。单位沿用场景声明，默认是模型单位。
