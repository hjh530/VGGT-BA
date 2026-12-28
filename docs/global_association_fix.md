# global_v2 关联修复与实测

基线为 `master` 上的 `2f296b0ccc1af285434cbe6f8dfb3d1524d14fd6`。本文记录基线、合成验证和一个真实片段的结果。原始日志、模型和数据集保留在实验机器的 `output/` 下，仓库提供回归测试与报告基准脚本。

**结论**　六视图反例中，严格策略阻止了两种单桥回流，又保留了两种双跨边正例。在 TUM fr1/xyz 的 24 个采样帧中，旧策略通过的新增观测有 13 个缺少完整核心支持，严格策略为 0。严格策略对旧策略的 Sim(3) ATE 降幅约 0.11%，两项时序 RPE 均略差，最终少 17 个观测。该片段无法证明有稳定的位姿收益。

## 修复路径

| 文件 | 实际改动 |
|---|---|
| `utils/global_v2/tracks.py` | Complete 先批量扩张，Merge 记录真实见证边和拼接边界。用 `(view_row, feature_id)` 反查原始核心，按候选诱导子图删除所有桥边。只接受与完整核心共处一个分量的观测和合并。去掉禁入、自环、非法引用和重复边。 |
| `utils/global_v2/pipeline.py` | 默认 `--association_policy strict`。冻结 `first.npz`，标识候选与已提交阶段，核验快照 SHA、实现、标定、策略、版本、行与 view ID 映射、禁入表、来源核心、合并见证、坐标及位姿。沿用原 `--pipeline legacy`。 |
| `utils/global_v2/relocation.py` | 以每次提案前已提交的分组为局部核心，按提案位姿严格闭环，保留每帧至少 20 个合法新观测和整段回滚。 |
| `utils/global_v2/solver.py` | 物理尺度与求解器冻结变量分开判断。重定位日志保存依据、规范、固定机身和跳过原因。 |
| `utils/metrics.py`、`utils/global_v2/report.py`、`compare_global.py`、`run_ba.py` | 保留全对数组接口，报告按双向分块汇总。修正时序缺口、无效对齐和共线旋转的处理。旧管线遇到退化对齐时跳过 ATE，保留导出结果。 |
| `utils/global_v2/matching.py` | 只在 global_v2 的 SuperPoint 适配器转换 LightGlue 所需维序。匹配缓存升级到 v4。 |
| `tests/test_global_tracks.py`、`tests/test_global_association_cases.py`、`tests/test_global_association_pipeline.py`、`tests/test_global_relocation.py` | 六个原始反例与正例，部分回滚、争用、门限、几何、重定位、恢复、快照损坏、最终断环与 COLMAP 双向引用。 |
| `tests/test_global_solver.py`、`tests/test_global_report.py`、`tests/test_global_lightglue.py`、`experiments/benchmark_global_report.py` | 尺度反例、报告预算、时序、退化与特征坐标，另有新旧内存基准。 |
| `docs/global_v2.md`、`docs/global_relocation.md`、本文 | 运行入口、断点语义、策略与验证记录。 |

旧 Complete 只检查新节点是否接非桥边，独立环能沿唯一错误边挂到 A 上。旧 Merge 把两组核心压平保护，丢失了各自的初始坐标和归属。现在 `complete` 只输出临时提案，`closure` 从冻结的原顺序和 XYZ 开始，按真实验证边验收。原始验证图只读，没有补成完全图，也没有使用 RA 回退边。无核心新环释放。单核保留原 XYZ，新增观测须满足 6 px@512。多核按当前有效观测数加权，所有观测须满足 4 原图 px。共同三角化仅用于验证，检查有限值、正深度、至少三视图、条件数、1.5° 视差和 5° 射线一致性。

跨分量只保留各自完整的核心及有支持的扩张。共同几何失败时缩小候选，必要时撤销最后一次相关合并并分别重验。已接受的 A+B 可独立保留。释放占用后对受影响的点和合并对按固定顺序各重试一轮，保证终止。该策略不搜索所有特征组合。未经验证的候选不会进入后续 BA。首次真实清理、获准的净变化、有效位姿筛选或成功重定位触发精化。纯 fixed/full 更新或全部撤回不独立触发。关闭精化仍执行最终清理。

最终清理保留 3 px@512、正深度及观测与几何射线各 2° 视差。对关联改变过的存活点再次拆桥。失去支撑的分组根据最终位姿和存活观测重新三角化，再过最终门限。缺少原核心支持、几何无法验证的部分丢弃并计入 `final.stats.association_audit`。没有复活已删观测或套用旧 XYZ。

## 先验证关联，再改变其他策略

下文日志与报告路径均相对于实验目录 `output/association_fix/`。

原始六项日志（`baseline.txt`）记录了改实现之前的 **4 失败、2 通过**。反向复制错误边和单行错误边均能复现。600×512 六相机、80 个公共背景点、A 与 B 相距 0.04，Merge 另加组内点 81。只有神经匹配被合成数据替代。0–4 对的错误边通过真实验证，81/81 个匹配保留。旧版实跑分别得到 Complete 的 0.003420540 和 Merge 的 0.003420479 ATE，两个错误点平均误差都约 2.107514 px。

独立关联对照（`association_only/summary.json`）在修改 P98、尺度判定和前端之前运行。每个场景从同一 `first`、验证图、禁入表、相机参数分支。负例显式冻结 A 或 A、B，正例将同一点按两组拆开以实际触发 Complete 或 Merge。表中的覆盖依次为导出点数、观测数、跨两组三视图的点数。跨组统计使用合成图像名称分类。ATE 单位为合成坐标单位。

| 输入 | 旧策略覆盖 | 严格覆盖 | 关闭补全覆盖 | 严格验收 | 旧 → 严格目标误差 px | 旧 → 严格 Sim(3) ATE |
|---|---|---|---|---|---|---|
| 单桥，只剩 A | 79/474/79 | 79/471/78 | 79/471/78 | 拒绝 3 个新增，丢弃 1 个无核心环 | 2.107514 → 0 | 0.00342054 → 3.80e−16 |
| 单桥，A、B | 80/477/79 | 81/477/78 | 81/477/78 | 撤销 1 个误合并，各还原 3 个观测 | 2.107514 → ≤1.90e−14 | 0.00342048 → 2.98e−16 |
| 双跨边，只剩 A | 79/474/79 | 79/474/79 | 79/471/78 | 保留 3 个合法新增 | 0 → 0 | 均 ≤1.31e−15 |
| 双跨边，A、B 同点 | 80/477/79 | 80/477/79 | 81/477/78 | 保留 1 次合法合并 | 0 → 0 | 均 ≤3.38e−16 |

全部修改后的复验（`synthetic_after/summary.json`）仍得到同样的四种目标分组。新 P98 在 Merge 类场景多保留 1 条三观测背景轨迹。两个单桥负例在严格策略下的 ATE 分别为 3.98e−16 和 2.96e−16。随机性不作为判定条件。合成实验只用 CPU，最终复验各分支运行约 0.20–0.24 秒，同一进程累计峰值 RSS 约 451–457 MiB。各分支记录实际读回的目标点误差、耗时和资源。

恢复从 `first`、`complete`、`closure` 三处分别运行，逐项对比观测、索引、XYZ、位姿和 COLMAP 图像与点的相互引用。两类单桥全部回滚时精化跳过，final 仍运行。额外让第 4 行特征偏移 (4.8, 1.2) px，合法六视图点在最终门限丢失 1 个观测，断环后再释放 2 个，按最终位姿重拟合 A。合成还覆盖两组均能拆出、争用释放、低分辨率重试门限、C 失败保留 A+B 和重定位整段回滚。

## TUM fr1/xyz 实测

使用工作区已有 `output/loopmap_nas_refine/holdout/tum/xyz/n24` 的 LoopMap 预测与图像。固定 `sparse/0` 标定，原图和特征图 640×480，预测深度 512×384。全程内参为 (517.3, 516.5, 319.1, 255.8)，读回也一致。评估用 `sparse/1` 同名 GT 位姿。由已有 `indices.json` 和父目录 `inputs.json` 的时间戳构造清单（`tum.json`），逐一与原 RGB 文件名核对。24 个公共视图、23 对同相机相邻采样帧，间隔约 0.25 秒。该序列没有空地混合观测，跨空地数为 0。平移单位为 GT 米，旋转单位为度。

共用 261 个候选对、57,189 条原始匹配、636 个禁入特征。三个分支 `first.npz` 的 SHA256 均为 `d95aed65d0c6e6f199e189ea1cf3f8a19299b232574240ebd7c5c5c79acb504f`。匹配文件、候选、验证结果和 GT 的校验和也逐一相同。原始预测 Sim(3) ATE 为 0.004394，首轮 BA 后为 0.009381。三个分支首轮都有实际剔除，故均执行了精化。

| 分支 | Sim(3) ATE | SE(3) ATE | 尺度 | 旋转中位/P90 | 位移 RPE RMSE | 旋转 RPE 中位 | 导出点/观测 | 重投影中位/P90 px |
|---|---:|---:|---:|---|---:|---:|---|---|
| 严格 | 0.0102153 | 0.0401119 | 0.847641 | 2.553/3.565 | 0.010630 | 0.527 | 999/7894 | 1.159/2.255 |
| 旧策略 | 0.0102264 | 0.0401042 | 0.847677 | 2.553/3.560 | 0.010615 | 0.519 | 1003/7911 | 1.167/2.262 |
| 关闭补全 | 0.0102644 | 0.0407767 | 0.845400 | 2.635/3.593 | 0.010509 | 0.495 | 1007/7754 | 1.151/2.259 |

| 验收统计 | 严格 | 旧策略 | 关闭补全 |
|---|---:|---:|---:|
| 新增提案 / 保留 / 撤回 | 475 / 261 / 214 | 432 / 242 / 190 | 跳过 |
| 合并尝试 / 接受 / 未通过 | 712 / 5 / 707 | 694 / 3 / 691 | 跳过 |
| 去桥复查未通过次数 / 无核心环回流 | 166 / 0 | 未做严格验收 / 0 | 跳过 |
| 缺少完整核心支持的新增 / 合并 | 0 / 0 | 13 / 0 | 跳过 |
| 候选几何拒绝次数 | 38 | 22 | 跳过 |
| 核心观测覆盖 / 重复占用 / 禁入回流 | 9237 / 0 / 0 | 9237 / 0 / 0 | 原样保留 |
| 分支耗时 s / 进程峰值 RSS MiB | 2.41 / 480.5 | 1.89 / 479.8 | 1.34 / 479.0 |

尝试数含同图冲突和有限重试。初次 provisional 有 669 个合并同图冲突、22 个几何拒绝、3 个暂合并。严格验收保留这 3 个，释放争用后再接受 2 个。补点重试 43 个，接受 32 个。最终严格复查 176 个改变过的存活点，20 个失去支持，重拟合 17 组，额外移除 31 个观测。首轮覆盖保护只适用于验收。真实数据没有特征级真值，缺支持数量不能当作真实误匹配数。各分支共享的前缀另耗时 11.52 秒，RSS 峰值 1028.1 MiB，PyTorch 分配峰值 208.0 MiB。分支未调用 GPU。运行耗时取 run.json，未含单独生成报告的时间。

对比 CSV（`xyz24/comparison.csv`）及各分支的 strict（`xyz24/strict/report.json`）、legacy（`xyz24/legacy/report.json`）、disabled（`xyz24/disabled/report.json`） 完整 JSON 均可复查。每个目录另存 `stages.csv`、`views.csv`、`adjacent.csv`、`run.json`、各阶段 NPZ 和导出的 COLMAP 文件。阶段的 status、pose_source、stats.skip、triggers 和 missing_stages 区分未更新、跳过和缺失。使用 32 MiB 只读重放严格分支，逐图、逐对和各阶段主要指标一致。

## 独立核查

**P1 物理尺度。** 仅在有效观测中寻找同机身时刻不同光心的非零基线。用正深度且关联结构得到支撑的子图进行检验，弱机身及其所有观测共同移除，再检验连通性、点块秩、只去掉参考位姿的无阻尼 Schur 系统和尺度方向。数值求解另选固定变量与规范。交替视图 [0,3,4,7] 在第四机身有 50 或 2 个点时都判不可观，绕首光心放大 2.7 倍、扣除固定杆臂后像素差小于 1e−12 px。旧实现对弱机身情况误判可观。充分同步双目正例通过。多时刻场景中只在一个时刻出现的孤立双目点不足以证明运动尺度。不能确认物理尺度时跳过米制重定位。真实异步 rig 未实测。

**P2 报告。** 内存实测（`memory/summary.json`）对同一快照、随机中心、预测等于 GT、32 MiB 预算分别启动新旧进程。仅生成报告，未使用 GPU。旧版有效数由有向对总数和零基线数核算，新版在线累计。每一行的新旧 RRE、RTE、零基线数均为 0。tracemalloc 记录报告运行期间额外追踪分配，进程峰值 RSS 还含 PyTorch 等依赖、解释器和启动成本。预算是报告工作集估计，没有限制整个进程的 RSS。

| 视图 | 有效旋转和方向对数 | 追踪峰值 MiB 旧 → 新 | RSS 峰值 MiB 旧 → 新 | 秒 旧 → 新 |
|---:|---:|---:|---:|---:|
| 400 | 159600 | 8.21 → 6.23 | 420.20 → 418.30 | 0.31 → 0.26 |
| 800 | 639200 | 27.00 → 12.39 | 449.42 → 427.39 | 0.92 → 0.92 |
| 1600 | 2558400 | 95.46 → 12.63 | 532.32 → 430.20 | 3.23 → 3.18 |

时序先按设备和传感器分流。有可靠整数 `frame_index` 时按原始顺序建立邻接，再校验时间与 GT。没有帧序且时间缺失时该流不可评估。重复时间两端的对跳过。对齐检查输入有限性、双侧方差、互协方差秩和正尺度。零互协方差禁止拟合零尺度。共线轨迹保留中心 ATE 和相对量，省略不可唯一确定的全局旋转精度。

**P98 与精化策略。** 长度 2 至 9 分桶，10 以上合桶，取 `k=floor(0.98*(n−1)+0.5)` 的实际样本。原插值阈值使三点桶的最大值被删，新策略保留 0.10、0.11 和 0.12，空桶和被单位门限排除的样本单列。模型单位缩放 0.003、2.7、1500 倍的掩码一致。精化只根据验收净变化等触发。两个改动属于策略选择，不用来解释单桥修复的效果。

**LightGlue 坐标。** 仓库内的 `LightGlue.forward` 对 `resize` 和 `image_size` 都做索引 [1,0]，归一化按 XY 取中心。global_v2 的 SuperPoint 适配器现在将实际取整的 WH 转成 HW，模型内部恢复 WH。LoMa 自有接口、`lightglue/matching.py` 的包装和 `run_ba.py` 旧调用保持原样。权重文件只含 state_dict，未能从中独立确认训练时的数据加载约定。测试通过真实模型位置编码前的输入检查横、竖、方图中心、角点、1291×973 到 640×482 取整和逆变换。

冻结特征实验（`frontend.log`）在一次提取的 13,885 个关键点和描述符上用同一权重匹配 261 对。旧维序 57,188 条，修正后 57,189 条，共有 57,107 条，减少 81 条、新增 82 条，91 个图像对的匹配集合有变化。共有匹配的绝对分数差中位 0.000840，最大 0.028703。旋转位置编码可能抵消共同平移。这些数字只能说明该实现的匹配变化。

## 复现

按照 [README](../README.md) 安装依赖后从仓库根目录运行。内存基准需要本地 Git 历史包含上述基线提交。以下命令向新目录写入结果。独立合成脚本保存三种策略和三个断点的每阶段快照及报告。原始基线及独立关联实验产物只读保留，不用于新版本恢复。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
mkdir -p output
D=$(mktemp -d output/association-repeat-XXXXXX)
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_global_association_pipeline.py tests/test_global_relocation.py
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tests/test_global_association_pipeline.py "$D/synthetic"
python experiments/benchmark_global_report.py "$D/memory"
```

以下真实数据对照使用实验机器上的图像、预测、标定、参考位姿和时间戳清单。使用其他场景时，按 [global_v2 输入约定](global_v2.md) 设置场景和清单路径，沿用上面的新输出目录。

```bash
S=output/loopmap_nas_refine/holdout/tum/xyz/n24
A=(--scene "$S" --pipeline global_v2 --manifest output/association_fix/tum.json --intrinsics_model "$S/sparse/0")
python run_ba.py "${A[@]}" --stop_after first --output "$D/base"
for policy in strict legacy; do
  python run_ba.py "${A[@]}" --resume "$D/base" --resume_after first \
    --association_policy "$policy" --output "$D/$policy"
done
python run_ba.py "${A[@]}" --resume "$D/base" --resume_after first --no_completion --output "$D/disabled"
python run_ba.py "${A[@]}" --report_only "$D/strict" --memory_mb 32 --output "$D/replay"
```

集成及重定位测试（`integration.log`） 22 项通过。原工作区全套测试（`tests_final.log`）218 项与 13 个子测试通过，包含本地额外测试。唯一警告来自仓库 LightGlue 的 PyTorch AMP 旧 API。Ruff 和 `git diff --check` 通过。本次没有运行真实多机身、空地混合或更长轨迹重建，没有重训模型，也没有将真实单序列结果推广到其他场景。
