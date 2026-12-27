# 同一份匹配上的累积对照

每个路径指向一次独立运行。固定同一预测、原图、内参、前端和选对参数。下面用已有的全局预测目录作为 `$scene`，在项目根目录运行。若指定标定或 manifest，三条重建命令都要传入相同参数。

```bash
scene=input/lib
out=output/lib_compare
python run_ba.py --scene "$scene" --pipeline global_v2 --output "$out/global"
python run_ba.py --scene "$scene" --pipeline legacy --match_cache "$out/global" --output "$out/legacy"
python run_ba.py --scene "$scene" --pipeline legacy --match_cache "$out/global" \
    --legacy_visual_ra --output "$out/legacy_ra"
python compare_global.py --scene "$scene" --run "$out/global" --legacy "$out/legacy" \
    --legacy_ra "$out/legacy_ra" --output "$out/cumulative"
```

比较脚本读取冻结的匹配缓存和求解快照，不调用特征网络。默认参考模型位于 `$scene/sparse/1`，可通过 `--gt_model` 显式指定其他目录。只在评估时读取参考位姿。比较脚本要求至少 3 个公共视图。若仅做无 GT 重建，使用 `run_ba.py`。

| 结果行 | 计算内容 |
|---|---|
| prediction | 初始位姿 |
| legacy | 同一原始匹配下的旧管线 |
| legacy_visual_ra | 旧管线的角滤前先做视觉 RA |
| cycles_legacy_ba | 从 tracks 快照读取 RA 后的位姿及闭环和共同几何分轨结果，按旧版在特征网格上融合深度，执行一次旧配置 BA |
| gp_legacy_ba | 从 post_gp 快照直接读取 GP 过滤后的 XYZ 和观测，执行一次旧配置 BA |
| full | 读取固定旋转 BA 后第一轮完整 BA 结果 |
| refine | 从首轮清理、补全、合并、新增闭环及条件精化后的快照读取位姿。跳过精化时查看 status 和 pose_source |
| export | 读取最终清理后的导出快照 |

两个中间对照各在新的子目录写入模型。它们复用旧版每图少于 50 个观测的剔除规则，固定 K，使用 PyCOLMAP 的默认 Ceres bundle adjuster，显式采用双相机规范，Huber 核尺度 16 原图像素，最多 150 次，函数容差 1e−6。该对照限于原始尺寸一致、无裁剪的独立 PINHOLE 相机。分轨替换还改变了几何验证、观测保留和轨迹关联方式，累积差异不能解释为严格单变量增益。

## 冻结输入的消融与补报告

```bash
python run_ba.py --scene "$scene" --pipeline global_v2 --resume "$out/global" \
    --resume_after prefilter --no_gp --output "$out/nogp"
python run_ba.py --scene "$scene" --pipeline global_v2 --resume "$out/global" \
    --resume_after first --no_completion --output "$out/nocomplete"
python compare_global.py --scene "$scene" --run "$out/global" --legacy "$out/legacy" \
    --legacy_ra "$out/legacy_ra" --report_only "$out/cumulative" \
    --variant no_gp="$out/nogp" --variant no_completion="$out/nocomplete" \
    --output "$out/controls"
```

`--report_only` 复用先前比较目录里的两个中间模型，不调用 BA 或匹配器。可重复使用 `--variant 标签=目录`，读取指定运行的 export 快照。脚本核对输入和匹配文件的 SHA256、校准参数、候选图像对及各快照。对 `--no_gp` 实验额外比对 prefilter 快照，对 `--no_completion` 实验额外比对首轮清理后的 first 快照。换前端和选对策略时应另行对照，避免混入同一匹配缓存下的比较。

`stages.csv`、`views.csv`、`adjacent.csv` 和 `comparison.json` 采用所有结果与 GT 的同一组公共图像。平移按参考坐标单位报告。时间关系来自真实 manifest。没有传感器标识和时间戳时相邻对表只有表头。所有输出目录都必须是新目录。
