# 藏品图文检索双塔 · 单步训练 API

FastAPI + PyTorch（CPU / float64）实现的图文检索双塔**单步训练接口**。一件藏品
可有多张照片、多份说明；**所有藏品号相同的图文组合都是正例**（多对多笛卡尔）。
每次调用返回本步损失与两塔线性投影的参数梯度，并用这组梯度对两个塔**一起做一次
SGD 更新**。支持调用方设置同时保留的成对分数上限 `score_cap`，前向与反向都按限额
分块算完（`cap=1`、甚至放不下一行也正确）。任何样本缺正例则**整步退回**，权重不变。

**可选双工作者并行打分**：`POST /v1/train/step` 传 `"workers": 2` 即让两个 CPU 工作者
线程并行做前向（与反向）块打分；缺省 `workers=1` 完全沿用原单路实现。两路**共享一个
总量为 `score_cap` 的分数预算**——两路合计同时留存的点积分数（含已算完但仍在内存中的）
始终不超过 cap；正例即便被分到不同工作者，归一化仍按**整批**进行，成功时两塔只做
**一次** SGD。任一工作者出错则**整步退回**，权重与步号不动。

## 目录

```
app/
  config.py          环境变量配置（维度、固定种子、lr、默认 cap、默认 workers）
  schemas.py        请求体 pydantic 模型与校验（score_cap>=1、workers∈{1,2}）
  chunked_loss.py   分块有界的双向 softmax 损失 + 自定义 autograd Function（单路/双路分发）
  parallel.py       共享 ScoreBudget、两路块切分、并行前向统计与并行反向（含测试钩子）
  tower.py           固定初值双塔、TrainingState（锁、SGD、整步退回、并行失败回滚）
  main.py            FastAPI 路由
scripts/
  gen_samples.py        生成 samples/ 下确定性样例（stdlib）
  align_check.py        小样例整批对照：真实 API vs 独立全矩阵参考（≤1e-6）
  parallel_align_check.py 双工作者对照 CPU float64 整批参考（损失/双向/两塔梯度/更新权重 ≤1e-6）
  bench_modes.py        预热后同机比较单路 vs 双路单步耗时，报告前向留存分数峰值
  live_check.py         对运行中的 HTTP 服务做对照 + 退回 + SGD + 双路断言
  run_checks.sh 在上层仓库根目录
tests/               pytest：内核随机对照/分块性质 + 双路预算/暂停夹具/失败回滚 + FastAPI 端到端
samples/
  cross_block_request.json      正例跨块样例（6 图 × 8 文，cap=2）
  parallel_request.json         双工作者样例（workers=2, cap=3）
  missing_positive_request.json 缺正例退回样例
  curl_demo.sh                  curl + jq 全流程演示（含双路与 cap=1 双路）
  README.md                     样例结构说明
Dockerfile
docker-compose.yml
requirements.txt
run_checks.sh
REPORT.md            本次实现/测试结果/余项（实测数据）
```

## 损失定义（与任务逐条对应）

设图塔投影 `P = X W_imgᵀ`（M×D）、文塔投影 `Q = Y W_txtᵀ`（N×D），相似度
`S = P Qᵀ` 为点积。`PosT(i)` 是与第 i 张图同藏品号的全部文本，`PosI(j)` 对称。

```
L_i2t = mean_i [ -log( Σ_{j∈PosT(i)} exp(s_ij) / Σ_{j=0..N-1} exp(s_ij) ) ]
      = mean_i [ log Σ_j exp(s_ij) − log Σ_{j∈PosT(i)} exp(s_ij) ]
L_t2i = mean_j [ log Σ_i exp(s_ij) − log Σ_{i∈PosI(j)} exp(s_ij) ]
L     = 0.5 · (L_i2t + L_t2i)
```

即两个方向都对**全批候选**做 softmax，逐条取“正例概率之和”的负对数，两侧各求均值，
再等权合并。梯度由自定义 `torch.autograd.Function` 的精确解析反向给出，再经
`F.linear` 链式法则落到两个 `nn.Linear.weight`（形状 `(D, in_dim)`）。

## 成对分数限额 `score_cap`

`score_cap` 是“同一时刻内存中保留的成对分数元素数”上限（请求体字段，`>=1`）。
`chunked_loss.iter_tiles` 把 M×N 矩阵切成互不重叠的矩形块，每块元素数
`r·c ≤ cap`：

- `cap >= N`：每块跨全部列、含若干整行（`r_block = cap // N`）；
- `cap < N`（放不下一行）：每行切成宽度 `cap` 的 `1×cap` 段。

前向在每个块上做稳定的在线 log-sum-exp 合并（行/列全局归一化常数与正例常数都只
保留 O(M+N) 标量累加器）；反向**逐块重算分数**，按块计算 `dL/dS` 并分块累加
`grad_P`、`grad_Q`，因此全程不会出现完整 M×N 分数矩阵或梯度矩阵，`cap=1` 时每个
块只有一个分数，前向反向均能算完。

## 可选双工作者并行打分（`workers`）

请求体可选 `"workers": 2`（默认 `1`，也可用环境变量 `DEFAULT_WORKERS` 改默认值）。
实现见 `app/parallel.py`：

- **块流切分**：`iter_tiles` 产出的确定性块序列按序号奇偶轮转（round-robin）切成两个
  互不相交的子流，两个 CPU 线程各跑一个；两块流合起来仍恰好把全矩阵每对覆盖一次。
  同一藏品的正例常规会落到**两个不同工作者**，因此 softmax 归一化常数始终在**整批**
  范围合并（每路各自累加行/列 LSE，结束后按工作者 0→1 的确定顺序合并），不做任何
  按工作者的局部归一化。
- **共享分数预算（关键约束）**：两路共用一个 `ScoreBudget(cap=score_cap)` 信号量式
  预算。某块算分前先 `acquire(块元素数)`，算完且所有派生统计都完成后才 `release`；
  因此任意时刻 `工作者1留存分数 + 工作者2留存分数 ≤ score_cap`，**已算完但仍在内存里
  暂存的分数同样占用预算**。响应的 `live_score_budget.forward_peak_live_scores` /
  `backward_peak_live_scores` 给出两程实测的同时留存峰值（均 ≤ cap）。
- **cap=1 也能算完**：预算为 1 时两路退化为一次只允许一个块（一个分数）持票，另一路
  在 `acquire` 处阻塞等待，前向、反向都能完整跑完。
- **一次 SGD**：反向时两路各自累加到私有的 `grad_P/grad_Q`，汇合后求和得到**唯一一组**
  梯度，两塔仍只执行一次联合 `W -= lr·g`。
- **整步退回**：任一路抛错，另一路在下一个块边界中止，预算经 `try/finally` 释放、两
  线程 join 后由 `ParallelWorkerError → ParallelStepError` 上抛，HTTP 返回
  `500 PARALLEL_WORKER_FAILED`；此时尚未发生任何权重/步号修改，`zero_grad` 清理后
  下一次合法调用仍从原权重训练。缺正例等前置校验在并行启动之前，仍是 `422`。
- **数值等价**：两路结果与单路、与独立全矩阵参考只差浮点结合顺序（float64 下实测
  ~1e-16，见 `REPORT.md`），远小于 1e-6。

测试钩子 `ParallelControl`（仅测试用，生产请求不传）支持：把某工作者在持有指定分数时
暂停（`pause_after_scores`，暂停期间该分数仍计预算）、注入工作者故障（`fail_worker`）、
替换块划分（`tile_override`，校验仍须是不超 cap 的完整划分）。`tests/test_parallel.py`
里的暂停夹具即用 `cap=3` + 单分数块，暂停已留存 1 个分数的一路，验证另一路能先出分。

## 固定初值与状态语义

- 两个无偏置线性投影用确定性 CPU 生成器
  `torch.Generator().manual_seed(FIXED_INIT_SEED=20241208)` 生成
  `N(0, INIT_SCALE=0.1)` 的 float64 矩阵：图塔 `(EMBED_DIM=4, IMAGE_FEATURE_DIM=6)`、
  文塔 `(4, TEXT_FEATURE_DIM=5)`。每次进程启动 / `POST /v1/reset` 都回到同一组权重；
  `GET /v1/initial-weights` 可取出该固定初值供外部参考实现对齐。
- 每次成功调用：前向→反向→取两塔 `.grad`（响应返回）→**用这组梯度**执行
  `W_img ← W_img − lr·g_img`、`W_txt ← W_txt − lr·g_txt`（一起更新，锁串行化）。
  `lr` 取请求体 `learning_rate`，缺省为环境变量 `LEARNING_RATE=0.05`；传 `0` 只算
  梯度不改权重（便于对照）。响应还返回 `weights_after_update`。
- 缺正例（或维度不符/非有限值）在任何权重与梯度状态改动之前校验并拒绝：
  `422 {"error":{"code":"MISSING_POSITIVE", ..., "details":[...]}}`，权重与步数不变；
  下一次合法调用仍从原权重训练。

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查（CPU/float64/torch 版本） |
| GET | `/v1/config` | 当前维度、种子、lr、默认 cap |
| GET | `/v1/state` | 步数与**当前**两塔权重 |
| GET | `/v1/initial-weights` | 固定初始权重（对齐基准） |
| POST | `/v1/reset` | 恢复固定初值、步数清零 |
| POST | `/v1/train/step` | 单步训练（核心接口） |
| GET | `/docs` | Swagger UI |

`POST /v1/train/step` 请求体：

```json
{
  "image_features": [[0.1, ... 共 6 维], "..."],
  "image_ids": ["ART-A", "ART-A", "ART-B", "ART-B", "ART-C", "ART-C"],
  "text_features": [[... 共 5 维], "..."],
  "text_ids": ["ART-A","ART-A","ART-A","ART-B","ART-B","ART-C","ART-C","ART-C"],
  "score_cap": 2,
  "workers": 1,
  "learning_rate": 0.05
}
```

`workers` 可省略（默认 `1`）；传 `2` 启用双工作者并行（取值仅允许 1 或 2，否则 422）。

响应关键字段：`loss`、`loss_image_to_text`、`loss_text_to_image`、
`image_tower.weight_grad`（4×6）、`text_tower.weight_grad`（4×5）、
`tile_count`、`workers`、`batch.positive_pair_count`、`sgd_applied`、
`live_score_budget`（`cap`/`workers` 与前向、反向同时留存分数峰值）、
`weights_after_update`。并行工作者失败时返回
`500 {"error":{"code":"PARALLEL_WORKER_FAILED", ...}}`，权重与步号不变。

## 启动方式

### Docker Compose（任务要求的启动方式）

```bash
docker compose up --build          # http://localhost:8000
bash samples/curl_demo.sh          # 正例跨块样例 + cap=1 + 退回演示
BASE_URL=http://localhost:8000 python scripts/live_check.py
```

构建默认从官方源装 CPU 版 torch；网络慢时可用构建参数/环境变量换镜像：

```bash
TORCH_INDEX_URL=https://mirrors.aliyun.com/pytorch-wheels/cpu \
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
  docker compose up --build
```

可通过环境变量覆盖维度与超参：`HOST_PORT`、`IMAGE_FEATURE_DIM`、`TEXT_FEATURE_DIM`、
`EMBED_DIM`、`LEARNING_RATE`、`FIXED_INIT_SEED`、`INIT_SCALE`、`DEFAULT_SCORE_CAP`、
`DEFAULT_WORKERS`（默认 1；设 2 可让省略 `workers` 的请求默认走双路）。
注意：样例与对照脚本按默认 6/5/4 维度生成；改维度后请重新生成/自备对应维度样例。

### 本地直接运行（无 Docker）

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
PYTHONPATH=. python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 一键核验

```bash
bash run_checks.sh                 # pytest + 单/双路整批对照 + 起 uvicorn 跑 live_check
# 若 python3 没装依赖： PY=/path/to/venv/bin/python bash run_checks.sh
```

### 双路整批对照与同机耗时

```bash
PYTHONPATH=. python scripts/parallel_align_check.py   # 双路 vs CPU float64 整批参考 ≤1e-6
PYTHONPATH=. python scripts/bench_modes.py            # 预热后单步耗时 + 前向留存分数峰值
```

## 验证结论（摘要，完整实测见 REPORT.md）

- `pytest tests/`：**99 passed**（原 56 项内核/API 测试 + 43 项双工作者预算、暂停夹具、
  失败回滚、双路整批对齐、HTTP 500/422、联合 SGD 等）。
- 小样例整批对照（cap = 1,2,3,4,5,6,7,8,9,16,48）：损失最大绝对差
  **4.44e-16**，图塔梯度 **1.39e-17**，文塔梯度 **2.78e-17**，均 ≪ 1e-6。
- **双工作者**（`workers=2`，cap = 1,2,3,4,5,8,16,48）对独立 CPU float64 整批参考：
  双向损失、两塔梯度及更新后权重的最大绝对差最差 **4.44e-16 / 1.39e-17 / 2.78e-17 /
  2.78e-17**（权重差 ≤ 2.78e-17），全部 ≤ 1e-6；`cap=1` 前向反向均跑完（48 个单分数块，
  留存峰值=1）。
- 暂停夹具（cap=3、单分数块）：一路持有 1 个分数被暂停时，另一路能跑完自己的整条块流
  先出分，且两路合计留存始终 ≤ 3。
- 真实 HTTP 服务 `live_check.py`：单路 cap=1/2/8 与双路 cap=1/2/3/8 对照同样
  ~1e-16/1e-17；缺正例 422、并行故障 500 均权重/步数不变；SGD 后权重与 `W0 − lr·g`
  差 ≤ 3.5e-18。
- 同机耗时（8 CPU，预热 3 次、计时 15 次取中位）：双路在小块（小矩阵/极小 cap）下因
  GIL 与预算同步开销偏慢；在 80×100、cap=256（大块、40 块）且 torch 默认 4 线程时
  双路中位提速约 **1.75×**。前向同时留存分数峰值两模式都严格 ≤ cap。
