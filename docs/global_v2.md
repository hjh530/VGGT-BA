# Global V2 稀疏求解与验证

默认 `--pipeline legacy` 保留旧算法。新流程显式启用。运行需要 Python 3.10+ 和项目依赖，验证环境为 PyTorch 2.4.0、SciPy 1.15.3、PyCOLMAP 4.0.4。默认前端使用仓库中的 SuperPoint + LightGlue。可选 RaCo + DeDoDe-G + LoMa-R 的源码及权重安装见 [README](../README.md)。无需重新推理 VGGT 或 LoopMap。

```bash
python run_ba.py --scene input/lib --pipeline global_v2 --output output/lib_global_v2
# 可用 bash run.sh lib global_v2 --dense 一次求解并单独补点
python run_ba.py --scene input/lib --pipeline global_v2 --features raco-dedode-loma-r \
    --pairs_file output/lib_global_v2/candidate_pairs.txt --output output/lib_loma
python -m pytest -q tests
```

输出应是新目录。求解、引用检查、模型读回和报告在临时目录完成，成功后同文件系统改名发布。旧目录、损坏缓存、预算不足、空轨迹、断图、不可观测或失败步返回非零。达到迭代上限且代价有下降的结果保留，日志标记 `converged=false`。希望在后续阶段失败时也保留前序成果，可先单独运行到该阶段。

## 输入与坐标

`images/` 与 `predictions.npz` 是 global_v2 的最小输入。预测包含一维唯一字符串数组 `image_names`、`extrinsics[1,N,3,4]`、`intrinsics[1,N,3,3]`、`depth[1,N,H,W,1]`、可选 `depth_conf[1,N,H,W]`。全局位姿和相机 Z 要在同一尺度。深度图按 (H,W) 索引，像素坐标为 (x,y)，图像大小写为 (W,H)。列向量 W2C 满足 `Xc=R(X-C)`，`t=-RC`。图像中心约定为左上像素中心 (0.5,0.5)。特征图按实际取整尺寸计算缩放，长边不超过 `--sp_res 1600`，小图保持原尺寸。LoMa 的 ViT 右下补齐只在描述符网络内使用。匹配后用逆变换映回原图。深度用 floor 取最近像素中心，出界不补值。

固定内参的两种来源如下。

- 默认将每个预测 K 从深度网格逆映到原图，按 EXIF 厂商、机型及图像尺寸分组取中位数。可显式指定分组。运行日志记录每组离散度。
- `--intrinsics_model DIR` 从 COLMAP 二进制模型按名称取相机，支持 PINHOLE 的 fx,fy,cx,cy，SIMPLE_PINHOLE 的 f,cx,cy 和 SIMPLE_RADIAL 的 f,cx,cy,k。径向畸变在反投影时求逆，投影时正向应用。使用 GT 标定须明确声明。参考位姿只在导出后的评估中读取。默认查找 `sparse/1/images.bin`，可用 `--gt_model DIR` 或 `--no_gt`。缺 GT 时照常导出。

`--manifest file.json` 可选。下例仅说明单个 view 的字段，实际清单必须完整覆盖预测。

```json
{
  "units": "model", "depth_type": "z",
  "views": [
    {"name":"frame.png","view_id":31,"camera_id":7,
     "sensor_id":"left","device_id":"cameraA","group":"seq1",
     "body_id":9,"timestamp":10.25,
     "A_depth":[[0.8,0,0],[0,0.8,0],[0,0,1]]}
  ]
}
```

内部行号始终对应预测顺序，`view_id` 是导出图像 ID，`camera_id` 是内参组，`sensor_id` 是物理相机，时间戳以秒计。未提供图像 ID 时优先沿用显式标定的图像 ID，否则使用 1 起始的预测行号。`A_depth` 为原图到深度网格的轴对齐缩放和平移，允许表达裁剪和补边。缺省假定整图缩放，宽高比差异超出 16 像素的网格取整或极端长宽比需要显式矩阵。已有未知裁剪不能靠尺寸自动恢复。EXIF 旋转、镜像、剪切或未支持相机模型会被拒绝。`K_grid=A K_native`。

默认每张图独立，`Terr_` 只用于类别。真实固定 rig 另需顶层 `rig.units` 与显式 `units` 一致（`model` 或 `m`），`rig.T_CB` 按 sensor_id 指定实测 4×4 机身到相机外参，且需提供标定目录。只有相同设备、机身 ID、时间戳的观测共享位姿。同一机身的初始中心取各相机反推值的均值，旋转取 SO(3) 均值。RA 固定机身中心。GP 使用固定世界杆臂。完整 BA 由更新后的机身旋转重新合成各相机。COLMAP 输出为逐相机位姿，机身和外参关系见 run.json 及快照。

## 候选、关联与几何

- `--pair_mode geometry` 使用双向共视、基线与视差，每图总度数不超过 39。`prior` 按传感器、组、时间、view_id 排序，只在后继中取距离合格且光轴夹角小于 60° 的最近 39 张，再去掉同机身时刻。`union` 合并两种候选。米制上限 10 m，模型单位须指定 `--prior_distance`。用 `--pairs_file` 时直接使用固定清单，geometry 仍检查度数。另用 `--loops` 输入外部回环清单，每行两个空白分隔的名字，跨上限去重。没有回环清单时不假定检索成功。
- `pairs.json` 记录每对来源，`matches.json` 校验实现、模型、参数、图像、预测、内参、变换及候选。`matches.npz` 中 xy、valid、kp_end 按视图存原图关键点和有效掩码。rows、match_end 按候选顺序存两端特征 ID 与置信度，以累计结束下标切片。空对也有记录。旧 database.db 不能代替这份缓存。
- `two_view.json` 存每对 E 恢复的 i→j 位姿、几何内点位图和独立质量统计。2 原图像素的验证阈值按两端平均逆焦距归一化。2° 极平面角内点、5° 中位数、正深度和可三角化比例决定视觉可用性。计入视差、8° 预测冲突及平面退化降权。回退只在旋转图出现，权重 15。`angular_diagnostic.json` 重算原始预测的双向 1° 通过数，仅作诊断。
- RA 使用最大权树、加权 L1 ADMM 和 SO(3) 块 IRLS，统一右乘四元数对齐，标记 10° 坏边。轨迹只从可用视觉边建立。按图像冲突合并、Tarjan 拆桥、保留环并用共同射线分组，初始三角化只验证分组。新流程没有半径合并或每对 Top-K 截断。
- 深度融合用 `C + Rᵀ(z q/q.z)` 和 `clip(p,0.05,1)/(0.05z)^2`。先要求两个有效深度，基于初算点一次性做 5° 和正深度检查，再要求三个有效深度重算。`--confidence auto` 对缺失或全 1 使用等权概率，其他输入按未校准分数处理。`score` 对非负分数采用 `p=x/(x+score_scale)`，默认 `--score_scale 1`。已知概率显式用 `probability`，`none` 强制 p=1。这里的等权仅指概率，仍有 Z 的平方反比。
- GP 固定旋转，解析消元每条观测的尺度，三维 BATA 残差整体使用 Huber 0.1，无中心或深度软约束。固定一个受支撑中心和另一个基线最大分量，完整 BA 另固定一个旋转。实际可观测米制 rig 免尺度锁。图不连通或秩不足会失败。GP 后现存点至少两个观测，5° 方向门限和 2° 视差门限。投影几何深度不确定度按轨迹长度分桶删 P98 以上样本，每桶在有效样本中取第 `floor(0.98*(n−1)+0.5)` 项（从零计），保留等于门限的点。统计排除超过 10 m 的值，模型尺度用 10 倍中位场景距离替代。
- GP 和 BA 使用 FP64、稀疏 Schur 消元、SuperLU 和块鲁棒 LM。固定旋转 BA 仅调中心和点，Cauchy 8 px、10 步、容差 0.002。完整 BA 加旋转，Cauchy 8 px、100 步。首轮清理 6 px@512，禁入直接被拒绝特征。在过滤后的原始验证图上补全、合并（4 原图 px）。默认严格验收要求新增观测与完整核心在同一去桥分量内，且通过共同三角化检查。首次实际清理、验收净变化、有效位姿筛选或成功重定位触发 Huber 4 px 精化。常规 BA 的位姿更新不单独触发精化。最终清理始终执行，使用 3 px@512，至少三个观测，观测射线和几何射线各自视差至少 2°。px@512 按原图短边 / 512 换算。GP、完整 BA 和精化均最多 100 步、容差 1e-5。

## 断点、报告和资源

```bash
python run_ba.py --pipeline global_v2 --scene input/lib --stop_after matches --output output/cache
python run_ba.py --pipeline global_v2 --scene input/lib --match_cache output/cache --output output/base
python run_ba.py --pipeline global_v2 --scene input/lib --resume output/base --resume_after prefilter \
  --no_gp --output output/no_gp
python run_ba.py --pipeline global_v2 --scene input/lib --resume output/base --resume_after full \
  --no_completion --output output/no_completion
python run_ba.py --pipeline global_v2 --scene input/lib --report_only output/base --output output/report
```

`--stop_after` 和 `--resume_after` 支持逐阶段保存与恢复，阶段顺序如下。

```
prediction pairs matches verification ra tracks initialization prefilter gp post_gp
fixed full first complete closure relocation refine final export
```

`first.npz` 冻结核心分组、XYZ 和禁入集合。`complete` 是尚未验收的候选，`closure` 才提交结果。`--association_policy strict` 为默认策略，`legacy` 仅用于在 global_v2 内复现旧验收，和 `--pipeline legacy` 相互独立。切换关联策略或 `--no_completion` 须从 `first` 或之前的兼容阶段恢复。最终清理后若跨组支持消失，仅从存活观测按最终位姿重建有核心支持的分组。详见[关联修复及验证](global_association_fix.md)。

保留一致的预测、前端、清单、标定、变换、置信度和代码版本。原始匹配可跨后端实验复用。快照保存 R、C、相机 Rc、Cc、XYZ、观测和累计结束下标、禁入与核心 ID。仅补报告读取快照和参考模型。每个阶段在 run.json 中标记位姿来源、跳过原因、优化及固定状态、代价、耗时、进程峰值 RSS 和 PyTorch 分配峰值，未测为 null。未运行的后续阶段另列 missing_stages。内存预算 `--memory_mb` 默认 16384 MiB，按工作集保守估算，并在特征、图、求解、模型读回前检查。显存检查基于当前可用量和网络临时数组估计，实测不包含其他进程与 CUDA 驱动开销。

报告文件为 stages.csv、views.csv、adjacent.csv、report.json。ATE 使用同名公共图像。Sim(3) 和 SE(3) 都从中心拟合，仅用于分析。旋转中位数及 P90 在 Sim(3) 对齐后计算，因此固定 R 的 GP 也可能改变报告角误差。全对 W2C 使用 T_j inv(T_i)，零基线平移方向单列跳过。连续帧按 manifest 同设备同传感器时间排序，用 C2W 的 inv(T_WCi) T_WCj。缺时间时可通过同流唯一的整数 `frame_index` 指定原始顺序，先建立邻接，再剔除端点缺时间、时间重复或无 GT 的对。顺序不可确定的流跳过。共线中心只报告可观测指标。普通报告与 `--report_only` 均按 `--memory_mb` 估算工作集并对有向全对分块汇总，预算不包含运行时和依赖的常驻内存。

- [累积对照及独立消融](global_comparison.md)
- [固定稀疏结果单独补点](global_dense.md)
- [外部相似度回环](global_loops.md)
- [分窗预测拼接](global_windows.md)
- [异步 rig 重定位](global_relocation.md)
