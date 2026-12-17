# Module III v1 · 五模式 RKHS 人群场

[实验结论与适用范围](evidence/RESULT.md) · [原始指标](evidence/module3_rkhs_results.json) · [对照表](evidence/tables/table2_module3_rkhs_field_comparison.csv) · [人群场实现](src/arena_human_model/module_iii/rkhs_crowd_field.py)

本目录从 `arena5_module3_ws` 的 `3c7419cb44986591e4ae1d0c5e3be7f1316e7394` 提取。v1 是本次发布版本，原实验中的方法名保留为 `v2_hybrid_rkhs`。包含人群场、两种对照方法、观测过滤、五模式估计、Stage2 动作条件 SDE 及所需权重与测试。Module IV 的双车干预和演示不在本次发布范围内。

`COLCON_IGNORE` 将这些代码与平台默认构建隔离。专用入口只在子进程内选择本目录的 Python 包，不改变平台默认启动或 Module II v8。C++ 内核按需从源码编译到本目录的 `.cache/`，不依赖开发机的动态库。发布时调整了内核查找、实验路径、输出位置及样本数量检查，保留原始人群场算法和评分公式。

## 构建与验证

从仓库根目录运行。校验已归档证据只需 Bash、sha256sum 和 Python 3。运行测试与实验还需 NumPy、SciPy、pytest、支持 C++17 和 OpenMP 的 g++。本次使用 Python 3.11、NumPy 1.26.4、SciPy 1.14.1 和 g++ 11.4，可通过 `M3_PYTHON`、`CXX` 指定程序路径。

```bash
./module3_v1/run.sh verify
./module3_v1/run.sh test
./module3_v1/run.sh experiment
./module3_v1/run.sh verify --synthetic --replay module3_v1/.cache/synthetic.json
```

测试覆盖人群场和依赖，其中包含受主机负载影响的 SDE 中位耗时检查。默认实验运行闭式积分、交叉流和遮挡三组合成试验。复核程序对照已归档数值，忽略耗时，浮点相对容差为 1e-7，绝对容差为 1e-12。

完整回放另需原始 R4 的 `run_001` 目录。将 `R4` 设为含 `test.json`、`reserve.json` 和 `aligned/` 的目录路径。仓库仅附输入摘要，两个索引的哈希包含原始路径文本。回放按文件名在指定目录内查找 NPZ。

```bash
manifest="$PWD/module3_v1/evidence/R4_SHA256SUMS"
(cd "$R4" && sha256sum --check "$manifest")
./module3_v1/run.sh experiment --r4 "$R4"
./module3_v1/run.sh verify --replay module3_v1/.cache/r4.json
```

## 最小调用

`HybridRKHSCrowdField` 接收位置粒子，维度依次为动作、模式、行人、粒子、预测步、二维坐标。每名行人的后验按 Pass、Surprised、Curious、Scared、Threatening 排列。下例在每步计算一个矩形内的期望人数。

```bash
./module3_v1/run.sh python - <<'PY'
import numpy as np
from arena_human_model.module_iii import CorridorBox, HybridRKHSCrowdField

paths = np.zeros((1, 5, 1, 8, 20, 2))
paths[..., 0] = np.arange(1, 21) * 0.1
beliefs = np.array([[0.7, 0.1, 0.2, 0., 0.]])
box = CorridorBox(1., 3., -1., 1.)
out = HybridRKHSCrowdField().closed_form_box_occupancy(box, paths, beliefs)
print(out["total_occupancy"][0])
PY
```
