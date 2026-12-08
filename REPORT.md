# 验收报告：藏品图文检索双塔单步训练 API（含可选双工作者并行打分）

日期：2026-12-08　工作区：`/workspace`（git 分支 `main`，基线提交 `f0f1013`）

本报告覆盖两个阶段：(1) 分块有界 `score_cap` 的单步训练基线；(2) 本次新增的
**可选双 CPU 工作者并行前向/反向打分**，并给出对照、夹具、耗时与余项的实测数据。

## 1. 本次需求逐条落实（双工作者并行）

| 需求 | 落实情况 |
|---|---|
| `POST /v1/train/step` 可选两个 CPU 工作者并行做前向打分，默认沿用单路 | 请求体新增可选 `workers`（pydantic 限定 1 或 2，越界 422）；缺省取 `DEFAULT_WORKERS=1`，不传时行为与旧版完全一致。`workers=2` 时前向与反向都在两个 CPU 线程上并行（`app/parallel.py`） |
| 两路合计暂存的点积分数受 `score_cap` 限制，已算完仍在内存的也算 | 两路共享一个 `ScoreBudget(cap)`：块算分前 `acquire(块元素数)`，块的全部派生统计做完才 `release`。任意时刻两路 `live` 之和 ≤ cap；线程在票不足时阻塞等待。响应 `live_score_budget` 给出前向/反向实测峰值 |
| 限额为 1 时前向和反向也要能算完 | `cap=1` 时预算一次只发一张票，另一路在 `acquire` 阻塞；前向 48 个单分数块、反向 48 个单分数块均完整跑完，留存峰值实测为 1（`parallel_align_check.py`、API 测试） |
| 正例分到不同工作者时仍按整批归一化 | round-robin 切流后同一藏品正例常规落在两路（`test_positives_are_split_across_workers` 显式断言每个藏品在两路都有正例）；每路只累加自己的行/列 LSE 与正例 LSE，结束后按工作者 0→1 确定顺序做稳定 LSE 合并，归一化常数始终覆盖整批候选，不做任何局部 softmax |
| 成功只做一次两塔 SGD | 反向两路各写私有 `grad_P/grad_Q`，汇合后求和得到唯一一组梯度；两塔在锁内仅执行一次联合 `W -= lr·g`（`test_parallel_step_applies_one_joint_sgd`） |
| 一路出错就退回整步，权重和步号不动 | 工作者异常 → 另路在下一块边界中止、预算 `try/finally` 释放、两线程 join → `ParallelWorkerError` 包成 `ParallelStepError` → 路由返回 `500 PARALLEL_WORKER_FAILED`；此刻尚未触碰权重/步号，`zero_grad` 清理，下一次合法调用仍从原权重训练（内核与 HTTP 两层测试） |
| 用仓内跨块样例从同一组权重对照 CPU float64 PyTorch 整批训练，双向损失、两塔梯度、更新后权重最大绝对差 ≤ 1e-6 | `scripts/parallel_align_check.py`：每次先 reset 到同一固定初值，独立全矩阵参考（完整 M×N、`logsumexp`+autograd）对照 8 个 cap × 两种 workers，含 lr=0.05 的真实 SGD 更新权重，最差差值见 §3.2，全部 ≪ 1e-6 |
| Python 夹具：限额 3，暂停已留存 1 个分数的一路，验证另一路能先出分 | `tests/test_parallel.py::test_paused_worker_holding_one_score_lets_other_worker_score_first`：cap=3 + 单分数块（测试钩子 `tile_override`，生产仍用 `iter_tiles`），工作者 0 持 1 票暂停时，工作者 1 跑完其整条 24 块流先出分，且全程合计留存 ≤ 3 |
| 预热后同机比较两种模式单步耗时，报告前向同时留存分数最多有多少 | `scripts/bench_modes.py`（预热 3、计时 15 取中位，torch 线程 1 与默认 4 两种配置）；结果见 §3.5，留存峰值两模式都严格 ≤ cap |
| Docker Compose 启动 API，附可调用样例 | `docker-compose.yml` 增加 `DEFAULT_WORKERS`；新增 `samples/parallel_request.json`，`curl_demo.sh` 增加双路 cap=3 与 cap=1 调用 |
| 交付前自测并核对改动，写清完成了什么、实测结果和余项 | 本报告；`run_checks.sh` 扩为 5 步并实跑通过（见 §3） |

## 2. 交付文件（本次新增/修改）

```
app/parallel.py            【新增】ScoreBudget、ParallelControl、round-robin 切流、
                           双路并行前向统计 parallel_chunked_statistics、并行反向 parallel_backward
app/chunked_loss.py        【改】ChunkedBidirLoss.forward/backward 增加 workers/stats/control 分发；
                           单路统计/反向接入 ScoreBudget 记录留存峰值（算法不变）
app/tower.py               【改】train_step 增加 workers/control；kernel_stats 峰值；
                           ParallelStepError 与并行失败整步回滚；StepOutcome 增 workers/峰值字段
app/schemas.py             【改】workers 字段（1..2，默认 settings.default_workers）
app/config.py              【改】DEFAULT_WORKERS 环境变量（默认 1）
app/main.py                【改】路由透传 workers；ParallelStepError → HTTP 500（注意须先于基类分支）
scripts/parallel_align_check.py 【新增】双路 vs CPU float64 整批参考（损失/双向/梯度/更新权重 ≤1e-6）
scripts/bench_modes.py     【新增】预热后单/双路单步耗时 + 前向留存分数峰值
scripts/live_check.py      【改】HTTP 增加 workers=2 的 cap=1/2/3/8 对照与预算峰值断言
tests/test_parallel.py     【新增】33 个测试：预算阻塞/峰值、切流分区、正例跨路、整批对齐、
                           cap=1、暂停夹具、故障注入 join、tile_override 校验
tests/test_api.py          【改】+10 个 API 测试（双路对齐、cap=1、一次 SGD、回滚、500/422、默认值）
samples/parallel_request.json 【新增】workers=2, cap=3 的可直接调用样例
samples/curl_demo.sh       【改】增加双路演示
samples/README.md、README.md、docker-compose.yml、run_checks.sh 【改】文档与编排
```

## 3. 实测记录（本机 CPU，float64）

环境：Linux x86_64，8 CPU，Python 3.11.2，PyTorch **2.5.1+cpu**，FastAPI 0.115.6，
Pydantic 2.10.4，pytest 8.3.4，httpx 0.28.1，requests 2.32.3。系统 Python 无 pip/venv，
经 `get-pip.py` + `virtualenv` 在 `/tmp/venv` 建隔离环境，torch CPU wheel 从阿里云镜像
下载（与 `requirements.txt`/Dockerfile 同版本 2.5.1+cpu）。

### 3.1 单元/API 测试

```
PYTHONPATH=/workspace /tmp/venv/bin/python -m pytest tests/ -q
99 passed, 1 warning in ~6s
```

其中双工作者相关 43 项（`test_parallel.py` 33 + `test_api.py` 新增 10），覆盖：
预算获取阻塞与高水位、超票/超额释放报错；round-robin 两块流互不相交且恰好覆盖全矩阵；
每个藏品正例同时出现在两路；4 形状 × 6 cap 的双路核对独立全矩阵参考（收紧到 1e-10）；
cap=1 大批次双路；双路与单路互差 ≤1e-12；暂停夹具；两路分别注入故障均抛
`ParallelWorkerError` 且无线程残留；`tile_override` 非法划分被拒；API 双路对齐、
cap=1 完成、一次联合 SGD、内部故障整步回滚、HTTP 500 映射、`workers` 取值 422、省略默认 1。

### 3.2 双路整批对照（任务硬性指标，`scripts/parallel_align_check.py`）

跨块样例 M=6、N=8、16 正例；每次 reset 到同一固定初值；参考为独立全 M×N 矩阵实现。
`workers∈{1,2}` × `cap∈{1,2,3,4,5,8,16,48}` 共 16 组，最差最大绝对差：

| 量 | 最差 max abs diff | 阈值 |
|---|---:|---:|
| 总损失 loss | **4.44e-16** | 1e-6 |
| i2t / t2i 双向损失 | 2.22e-16 | 1e-6 |
| 图塔梯度 | **1.39e-17** | 1e-6 |
| 文塔梯度 | **2.78e-17** | 1e-6 |
| 更新后图塔权重 `W0−lr·g`（lr=0.05） | 1.08e-19 | 1e-6 |
| 更新后文塔权重 | **2.78e-17** | 1e-6 |

双路与单路逐 cap 互差：损失 ≤2.22e-16、梯度 ≤2.78e-17（< 1e-12 断言通过）。
`cap=1` 双路：48 个单分数块，前向/反向留存峰值都为 1，前向反向均算完。

### 3.3 暂停夹具（cap=3，持 1 票暂停，另路先出分）

`test_paused_worker_holding_one_score_lets_other_worker_score_first` 实测：
工作者 0 在第一个单分数块持票暂停（`live` 含其 1 个分数）；工作者 1 在此期间持续获票，
**完成自己整条 24 个块流的全部打分**（24/24）后工作者 0 才被放行；暂停期间工作者 0
始终只占 1 块、工作者 1 自身最多持 cap−1=2 票，合计 `live` 峰值 ≤ 3。放行后整步损失/梯度
仍与全矩阵参考差 < 1e-10。故障注入测试中，对工作者 0 或 1 分别注入异常，都在 join 后
抛 `ParallelWorkerError`，无 `score-worker-*` 线程残留，预算全部释放。

### 3.4 真实 HTTP 服务（uvicorn，容器 CMD 同款）

`PY=/tmp/venv/bin/python PORT=8011 bash run_checks.sh` 五步全部通过，末步
`LIVE CHECK RESULT: ALL CHECKS PASSED`、脚本结束后 8011 端口已释放。HTTP 下：

- 单路 cap=1/2/8、双路 cap=1/2/3/8 对全矩阵参考差 ~1e-16/1e-17；
- 双路每个响应 `live_score_budget.forward/backward_peak_live_scores ≤ cap`；
- 缺正例 → 422 `MISSING_POSITIVE`，权重/步号不变；并行故障 → 500
  `PARALLEL_WORKER_FAILED`，权重/步号不变，随后合法请求正常；
- 联合 SGD（lr=0.05）后权重与 `W_prev−lr·g` 差 0 / 3.47e-18，`step_count` 同步。

### 3.5 同机单步耗时与前向留存分数峰值（`scripts/bench_modes.py`）

预热 3 次、每格计时 15 次取中位（秒）。两种 torch 线程配置：

| 场景 | cap | torch 线程 | 单路中位 | 双路中位 | 双路/单路 | 前向留存峰值(单/双) |
|---|---:|---:|---:|---:|---:|---:|
| 6×8 跨块 | 2 | 1 | 0.01652 | 0.02853 | 0.58× | 2 / 2 |
| 6×8 跨块 | 8 | 1 | 0.00531 | 0.01313 | 0.41× | 8 / 8 |
| 80×100 合成 | 64 | 1 | 0.15156 | 0.25416 | 0.60× | 64 / 64 |
| 80×100 合成 | 256 | 1 | 0.05305 | 0.08357 | 0.64× | 200 / 200 |
| 6×8 跨块 | 2 | 4(默认) | 0.01895 | 0.03810 | 0.50× | 2 / 2 |
| 6×8 跨块 | 8 | 4(默认) | 0.01110 | 0.01357 | 0.82× | 8 / 8 |
| 80×100 合成 | 64 | 4(默认) | 0.29002 | 0.31488 | 0.92× | 64 / 64 |
| 80×100 合成 | 256 | 4(默认) | 0.23152 | **0.13231** | **1.75×** | 200 / 200 |

**前向同时留存分数最多有多少个**：等于“该 cap 下最大块的元素数”，即
`min(cap, 最大整块)`——cap 不超过行宽 N 时峰值就是 cap（如 cap=64 → 峰值 64）；
cap ≥ N 时块为多行整行、单块 `r·N`（80×100、cap=256 时行宽 100，块为 2×100，峰值 200
< cap）。单路与双路峰值相同且都 ≤ cap；区别只是双路由两路分担这些票。

耗时解读（如实说明）：小块/极小 cap 下，每块张量运算只有几个 float64 元素，CPython GIL
使两线程无法真正并行执行 Python 侧算子，叠加 `ScoreBudget` 条件变量同步，双路反而更慢；
当块足够大（80×100、cap=256，40 个 200 元素块）且允许 torch 内部多线程（默认 4 线程）时，
matmul/`exp` 等 C++ 区段释放 GIL，两工作者得以重叠，双路中位提速约 1.75×。本特性的价值在
**有界内存下的并行能力与语义正确性**，不是对小批次的无条件提速；默认仍为单路，调用方按需开启。

## 4. 设计要点与核对中发现/修正的问题

1. **共享预算而非每路各一份**：初版若给每路独立 cap 会让总留存翻倍到 2·cap，违背“两路合计
   受 score_cap 限制”。最终用单一 `ScoreBudget` 信号量，并把租约持有点包住“算分→全部统计/
   梯度派生”的整段，确保已算完但仍持有的分数继续占票。
2. **暂停语义的一次性触发**：`ParallelControl.maybe_pause` 改为“字典中登记即武装、首次到达
   块边界触发一次”，避免用 Event 的 set 状态当武装标记导致永不暂停；暂停发生在租约内部，
   持票阻塞，符合“仍在内存里的也算”。
3. **生产块划分与测试夹具分离**：cap=3 的生产块是 1×3（一次占 3 票），无法构造“持 1 票
   暂停”。新增仅测试用的 `tile_override`（带“不超 cap + 完整划分”校验），夹具用单分数块、
   预算仍为 3；生产代码路径始终使用 `iter_tiles`，不受影响。
4. **HTTP 500 被基类分支吞掉**：`ParallelStepError` 继承 `TrainingStepError`，初版路由的
   `except (…, TrainingStepError)` 先命中而返回 422；已把 `ParallelStepError` 的 except
   前置并加回归测试，现正确返回 500。
5. **浮点结合顺序**：双路按工作者 0→1 确定顺序合并部分和，结果与单路仅差最后一两位 ULP
   （~1e-16），SGD 权重互差断言用 1e-15 而非字面相等。
6. 保留并复跑了基线全部 56 项测试，无回归。

## 5. 余项 / 限制（如实说明）

1. **本沙箱无 Docker CLI/守护进程**（`docker: command not found`、无 `/var/run/docker.sock`、
   无 sudo），未实际执行 `docker compose up --build`。替代验证：compose YAML 与 Dockerfile
   静态校验、容器 CMD 即本机实跑通过的 `uvicorn app.main:app`、镜像依赖版本与 `/tmp/venv`
   完全一致且 99 项测试 + HTTP 核验全过。有 Docker 的环境执行
   `docker compose up --build && bash samples/curl_demo.sh` 即可复现。
2. 并行用的是**线程**（CPU、小块 GIL 限制如 §3.5）；未引入多进程以避免跨进程共享权重/预算的
   序列化成本。若未来批次普遍很大且追求稳定并行收益，可评估进程池 + 共享内存预算。
3. `workers` 仅支持 1、2（任务约定两个 CPU 工作者）；其它取值在 schema 层 422。
4. 测试钩子 `ParallelControl`（暂停/故障/`tile_override`）仅供进程内测试，HTTP 请求体不暴露；
   生产请求无法改变块划分或注入故障。
5. 内存上限仍是“同时存活的成对分数张量元素数 ≤ cap”的结构性保证（带峰值实测），未做基于
   RSS 的强制上限（PyTorch 分配器缓存使 RSS 与成对分数元素数不等价）。
6. 依赖装在 `/tmp/venv`（沙箱临时环境），仓库只含 `requirements.txt`，不含虚拟环境/torch wheel；
   按约定未执行 git commit（用户未要求），改动均在工作区。

## 6. 一键复现

```bash
# 本机（Python 3.11 + 依赖）
python -m pip install torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
bash run_checks.sh                       # 5 步：pytest→单路对照→双路对照→uvicorn→HTTP 核验
PYTHONPATH=. python scripts/parallel_align_check.py
PYTHONPATH=. python scripts/bench_modes.py

# Docker（有守护进程的环境）
docker compose up --build
bash samples/curl_demo.sh
curl -sS -X POST http://localhost:8000/v1/train/step \
  -H 'Content-Type: application/json' --data @samples/parallel_request.json | jq .
BASE_URL=http://localhost:8000 python scripts/live_check.py
```
