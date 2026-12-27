# TUM xyz 的 24 帧 Global V2 实测

这段序列上，前馈预测的轨迹和总体旋转精度最高。Global V2 在 RA 后保留中心，旋转中位数小幅降低，P90 上升。最大的中心误差增量出现在 GP。后续完整 BA 回收了部分误差。条件精化降低了旋转中位数，同时使 ATE 上升。

输入为工作区已有的 TUM xyz 片段和已保存的 LoopMap 预测。原图和特征图均为 640×480，预测深度为 512×384。使用预测文件内的内参分组中位数，整个求解过程固定。没有额外指定 GT 内参文件，未追溯预测生成时上游是否使用标定。depth_conf 恒为 1。无真实时间戳 manifest，未计算同相机时序 RPE。所有结果使用同一组 24 个参考视图。长度采用参考坐标单位。

## 同一次求解的快照

| 阶段 | Sim(3) ATE | 对齐后旋转中位数 / P90（°） | 轨迹 | 观测 |
|---|---:|---:|---:|---:|
| 预测 | 0.004394 | 0.565 / 0.901 | — | — |
| RA | 0.004394 | 0.502 / 1.487 | — | — |
| GP | 0.013398 | 2.357 / 3.465 | 1075 | 10058 |
| 固定旋转 BA | 0.013278 | 2.380 / 3.522 | 1051 | 9865 |
| 完整 BA | 0.009621 | 2.736 / 3.698 | 1051 | 9865 |
| 精化 | 0.010132 | 2.643 / 3.609 | 1041 | 9490 |
| 最终清理 | 0.010132 | 2.643 / 3.609 | 1007 | 7962 |

对齐由每个阶段的相机中心独立拟合，GP 及固定旋转 BA 的相机旋转变量完全固定，但对齐后的角误差会改变。全对相对旋转误差不受这一整体旋转影响。最终 SE(3) ATE 为 0.040786，Sim(3) 比例 0.845258。

- 261 个候选，57,188 个原始匹配，3 个零匹配对，51,890 个几何内点，51,880 个可用于建轨的内点。256 对视觉边，5 对回退。1° 深度角滤若作用在原始匹配上会保留 50,925 条，此处只做诊断。
- 建轨删除 1,439 条桥。首轮清理禁入 622 个特征，补全 452 个观测，合并 4 对点，新增闭环检查再删 193 个观测。
- GP、固定旋转、完整 BA、精化分别在第 4、4、14、5 次迭代达到函数容差。默认前端含补点的运行日志耗时 14.45 秒，进程峰值 RSS 1,036 MiB，PyTorch 分配峰值 208 MiB。LoMa 路径未补点，耗时 49.92 秒，RSS 3,133 MiB，PyTorch 分配峰值 1,710 MiB。未计入其他进程及驱动本身的显存。
- 使用独立补点入口重读模型，得到 277,998 个经邻图支持的 PLY 样本，与联合入口的文件逐字节相同。保持模型内的多视图点数量为 1,007。没有对稠密深度精度作结论。

## 累积对照和消融

复现后生成的公共视图对照 `comparison/stages.csv` 与逐视图结果 `comparison/views.csv`来自同一份预测、候选、原始匹配和内参。累积各步会改变观测和目标，不能解释为严格的单变量因果效应。旧流程的 COLMAP 验证和 BA 在重复运行间有小幅波动。

| 重建方案 | Sim(3) ATE | 旋转中位数（°） |
|---|---:|---:|
| 旧流程 | 0.008706 | 2.201 |
| 旧流程的角滤前加入视觉 RA | 0.011029 | 2.333 |
| 闭环几何分轨 + 旧初始化和 BA | 0.009341 | 2.744 |
| 深度加权与 GP + 旧 BA | 0.009150 | 2.797 |
| 分阶段 BA 到首轮完整求解 | 0.009621 | 2.736 |
| 含补全与 refine 的全流程 | 0.010132 | 2.643 |
| 关闭 GP，复用 prefilter | 0.010174 | 2.563 |
| 关闭补全，复用 full | 0.010178 | 2.709 |
| 关闭 RA，复用 verification | 0.010093 | 2.628 |
| 仅关闭 refine，复用 full | 0.009621 | 2.736 |

GP 和补全各自对应的最终 ATE 差异都小于 0.00005，单条短片段不足以判断稳定收益。关闭 refine 后清理仍执行，位姿沿用 full。换成 RaCo + DeDoDe-G + LoMa-R 并冻结相同的 261 对后，ATE 0.010366，旋转中位数 1.937°，P90 2.767°，5,291 个最终点。另在 SuperPoint 上增加模型单位距离 2 的先验候选，得到 276 对，ATE 0.010200，旋转中位数 2.637°。

## 运行记录

以下是项目根目录下的实际调用，合并了重复参数。原有结果目录只读，复现时给 D 选择新路径。

```bash
conda activate VGGT-GA
# 输入格式及可选前端的安装步骤见 README 和 docs/global_v2.md
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -m pytest -q tests
S=input/tum_xyz24  # 替换为已准备好相同预测和参考位姿的场景目录
D=output/global_v2_xyz24
global_args=(--pipeline global_v2 --scene "$S")
python run_ba.py "${global_args[@]}" --output "$D/sp" --dense
python run_ba.py "${global_args[@]}" --output "$D/nogp" --resume "$D/sp" --resume_after prefilter --no_gp
python run_ba.py "${global_args[@]}" --output "$D/nocomplete" --resume "$D/sp" --resume_after full --no_completion
python run_ba.py "${global_args[@]}" --output "$D/nora" --resume "$D/sp" --resume_after verification --no_ra
python run_ba.py "${global_args[@]}" --output "$D/norefine" --resume "$D/sp" --resume_after full --no_refine
python run_ba.py "${global_args[@]}" --output "$D/report" --report_only "$D/sp"
python run_ba.py --scene "$S" --match_cache "$D/sp" --output "$D/legacy"
python run_ba.py --scene "$S" --match_cache "$D/sp" --output "$D/legacy_ra" --legacy_visual_ra
python compare_global.py --scene "$S" --run "$D/sp" --legacy "$D/legacy" --legacy_ra "$D/legacy_ra" \
    --output "$D/comparison" --variant no_gp="$D/nogp" --variant no_completion="$D/nocomplete" \
    --variant no_ra="$D/nora" --variant no_refine="$D/norefine"
python run_ba.py "${global_args[@]}" --output "$D/prior" --pair_mode union --prior_distance 2
python run_ba.py "${global_args[@]}" --output "$D/loma" --features raco-dedode-loma-r --pairs_file "$D/sp/candidate_pairs.txt"
python run_ba_dense.py --scene "$S" --sparse_model "$D/sp" --output "$D/dense_replay"
python run_ba.py "${global_args[@]}" --match_cache "$D/sp" --no_gt --output "$D/no_gt"
```

开发工作区自动测试 158 项通过，另有 13 个通过的子测试。此计数包含本地旧实验的测试。仅补报告的 JSON 与原文件一致。关闭 GT 后导出的三个 COLMAP 二进制文件与启用评估时逐字节相同。PyCOLMAP 读回检查通过。双空图、缓存损坏、断图、秩不足、无基线和旧输出保护均有失败测试。真实多相机标定、分窗和异步重定位没有对应的实测输入，仅做了合成检查。未运行 SALAD 推理，回环入口消费外部相似度或清单。
