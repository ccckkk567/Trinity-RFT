# ALFWorld · Kimi Pure OPD

两条独立作业分别从 Qwen3.5-0.8B、Qwen3.5-4B 的 Base 开始。每个尺寸使用 seed 42，按 42、43、44 三个顺序各做同一组 128 题。每 16 题更新一次，共 384 个位置和 24 次更新。训练只消费 teaching 清单。正常输题、格式错误、超时和截断均消耗一次机会。

## Orion 工作区

在 Trinity-RFT 工作树运行命令。提交脚本自动定位当前仓库。已有工作副本可在作业开始前用 `git pull --ff-only` 同步。以下为默认路径，`path` 只打印目录，无需站点配置或 Slurm。

```bash
export WORK=/scratch/prjsnnn0000269/Students/shuming/cjk
export OPD_ROOT="$WORK/outputs/opd"
export OPD_LOG="$WORK/logs/opd"
cd "$WORK/code/Trinity-RFT"
bash scripts/orion_opd/submit.sh path alf08
bash scripts/orion_opd/submit.sh path alf4
```

每个尺寸固定一个 Run，路径为 `$OPD_ROOT/main/alfworld/qwen3.5-<SIZE>/pure_opd/seed-42`。续跑和补评沿用该目录。新根不搜索或迁移旧实验。

### 首次准备与训练

默认从 `$RSI_REPO`（`$WORK/code/RSIforTeaching`）读取站点配置。检查 `configs/local/runtime.sh`、`ACCOUNT`、`ALF_CONTROL`、模型和已准备的 ALFWorld 数据。每个新根先提交一次准备作业。实际训练和续训前由站点环境注入 `TINKER_API_KEY`。

```bash
bash scripts/orion_opd/submit.sh prepare
bash scripts/orion_opd/submit.sh train alf08 alf4
```

`prepare` 在 ioqueue 中安装独立的 `$OPD_ENV`（默认 `$WORK/envs/trinity-kimi-opd`），以 editable 模式加载此工作树。Python 默认 python3.12，可用 `CONTROL_PYTHON` 指定。脚本复用已就绪环境，用主仓 ALF 解释器生成 `$OPD_ROOT/tasks/train.jsonl` 与两份 `inputs/<SIZE>.json`。同一根目录的清单或协议变化会中止，变更实验协议时另设输出根和日志根。作业运行期间保持工作树和模型不变。

两个尺寸可紧接准备作业提交，各自等待准备成功。每条训练有一个独立的 afterok 评测。准备、评测与汇总均清除 Tinker 密钥。正式训练会将学生可见对话和当前生成提交给 Tinker 评分，需确认站点出站、模型权限及付费授权。请勿将凭据写进脚本、命令行或 Git。

首次评测默认由 OPD 自评 R0。若 4B 要复用已有 Base Run，将 `BASE4` 设为该 Run 的现有绝对目录，用下面两行替换双尺寸训练命令。每次指定来源只接受一个尺寸，路径只传给后续评测作业。

```bash
bash scripts/orion_opd/submit.sh train alf08
bash scripts/orion_opd/submit.sh train alf4 --r0-run "$BASE4"
```

### 查看作业与日志

```bash
cat "$OPD_LOG/jobs.tsv"
JOB_IDS=$(cut -f1 "$OPD_LOG/jobs.tsv" | paste -sd, -)
sacct -X -j "$JOB_IDS" --format=JobID,JobName%25,State,Elapsed,ExitCode
tail -n 60 "$OPD_LOG/opd-train-alf08-$(cat "$OPD_LOG/train-alf08.id").out"
tail -n 60 "$OPD_LOG/opd-train-alf4-$(cat "$OPD_LOG/train-alf4.id").out"
tail -n 60 "$OPD_LOG/opd-evaluate-alf4-$(cat "$OPD_LOG/evaluate-alf4.id").out"
```

`jobs.tsv` 依次记录作业号、阶段、目标、目录、标准输出路径。准备和汇总登记输出根，训练和评测登记 Run 目录。每个作业使用独立的临时目录。Ray 日志追加至 `$OPD_LOG/opd-ray-<job_id>.log`。

### 恢复和补评

按需单独选用。两尺寸可一起 `train` 或 `resume`，`eval` 每次只操作一个尺寸。未完成的训练用 `resume`。训练已完成时，`train` 只提交评测，显式 `resume` 仍可修复 HF 导出。

```bash
cat "$OPD_LOG/jobs.tsv"
RUN4=$(bash scripts/orion_opd/submit.sh path alf4)
cat "$RUN4/checkpoints.json"

# 训练中断，或 FSDP 已完整保存但要补齐 HF 导出
bash scripts/orion_opd/submit.sh resume alf08

# 只补缺失点，保留已经登记的有效 R0
bash scripts/orion_opd/submit.sh eval alf4

# 单独补 R2 的独立 Dev
bash scripts/orion_opd/submit.sh eval alf4 --step 16 --split official_dev

# 显式从指定来源处理 R0
bash scripts/orion_opd/submit.sh eval alf4 --step 0 --r0-run "$BASE4"

# 仅当希望 R0 切回 OPD 自评时使用，可再加 --split 限定范围
bash scripts/orion_opd/submit.sh eval alf4 --step 0
```

普通补评保留有效的自评或共享记录。`--r0-run` 逐分集核对指定来源、模型、数据和成绩，缺失或不兼容时优先复用有效自评，否则在本 Run 自评。切换失败时保留原有效记录。仅指定 `--step 0` 可切回自评。`--r0-run` 不能与非零步共用。

### 汇总

两种方式任选其一。登录节点直接汇总使用 Python 标准库，需要能读到原始路径。缺少 `sacct` 时保留计费状态，GPU 时长留空。提前汇总只反映已有记录，正式结果请在评测结束后重建。

```bash
# 通过现有 CPU 队列
bash scripts/orion_opd/submit.sh collect

# 或在能读到原始路径的登录节点直接汇总
bash scripts/orion_opd/submit.sh collect --local
```

## 资源与训练口径

- GPU 作业默认 `testqueue,h200p`、单节点单卡、16 CPU。可在提交前导出 `GPU_QUEUE`、`GPU_CPUS`、`GPU_MEM`、`GPU_TIME`、`EVAL_TIME`。训练和评测墙钟上限默认分别为 18 和 12 小时，需符合当前分区。准备和汇总使用 `CPU_QUEUE`、`CPU_CPUS`、`CPU_TIME`。
- 训练脚本在启动独立 Ray head 前保留 Slurm 的单卡编号或 GPU UUID。Trainer 申请整张卡，colocate vLLM 的 Ray actor 申请 0 张，通过显式可见标识共享同卡，显存比例上限 0.25。缺少唯一设备标识时中止。两个尺寸分别使用独立地址、进程组及命名空间。
- veRL 0.8.0 新引擎，FSDP2、BF16 混合精度、全参数、AdamW、恒定学习率 1e-6、梯度范数上限 1.0。默认 `ALF08_TARGET_TOKENS=65536`、`ALF4_TARGET_TOKENS=16384`，实际分块目标取配置和最长真实行的较大值。未确认 CPU 内存时关闭卸载。内存充足时可在提交前 `export ALF4_OFFLOAD_POLICY=true`。分块预算无法保证 H200 峰值显存。
- 每题用独立 ALF 进程，最多 50 步。每次生成前重建实际可见历史，清空历史思考，原始动作保留。上下文 65536，单次生成 4096，温度和 top-p 均为 1，关闭 top-k。每一步保留实际学生 token 和采样概率。vLLM 返回路径按采样 ID 取概率，并透传终止原因。
- `ScoreBatch` 按 slot 和 turn 整理 16 个终止记录并校验实际版本。一个作业复用一个 Kimi 客户端，默认 `OPD_KIMI_CONCURRENCY=4`。每步只对实际生成的文本做一次后缀评分，在同一因果序列中分别对齐思考和动作。DPCA 按共同字节边界分块，按学生 logprob 比例分配教师块和，近零分母均分。屏蔽模板和无法还原的区间。目标是采样及跨词表投影得到的 Reverse-KL 代理。
- `WholeBatch` 从 FIFO 读首行及余下 M−1 行。M 是有监督 token 的生成步数，D 是这些步的有效 token 总数。全批奖励字段仅以零值满足数据接口。优势为教师投影减学生旧 logprob，裁剪到 ±10。PPO-clip 的 ε 为 0.2，各动态分块的损失分子均除以原生 `batch_num_tokens=D`。M 同时作为全局和 mini-batch 行数，仅一个 epoch、一次更新。Trainer 发布新权重后 Explorer 完成内存同步并核实真实版本，再发下一批。
- 通过算法能力标志启用整批更新、顺序首次同步和严格退出。保留 Trinity 原队列、模型补丁、同步器和检查点格式。发生缺题、版本漂移、评分错误、D 为零、训练或保存失败时，Explorer 关闭输出队列，Trainer 通知同步器停止。Launcher 读取两端结果并将失败传给 CLI。脚本非零退出会阻止本尺寸评测，另一尺寸独立运行。

## Run 记录与恢复

| 记录 | 用途 |
|---|---|
| `run.json` | 首次训练写入的 Run 身份、模型和训练协议 |
| `attempts.jsonl`、`started.jsonl` | 作业来源、日志、运行参数、恢复边界、实际启动的任务 |
| `episodes.jsonl`、`trajectories/` | 终止信息、原始响应、动作、观察、生成量 |
| `teacher_calls.jsonl`、`updates.jsonl` | session、请求状态、输入和后缀长度、M、D、裁剪率、loss、梯度范数和耗时 |
| `checkpoints.json`、`finished.json` | 轮末 HF 路径与训练完整性标记 |
| `eval_index.jsonl` | 真实步数、split、权重文件信息、主仓 run 与原始指标位置 |

恢复时结合原生 iteration 指针、连续更新记录、保存回执及模型、优化器、训练状态选择完整步 k。恢复训练状态后核对 veRL 实际步数，Explorer 从 slot 16k 开始，FIFO 重置。指针 11 无效且有效存盘为 8 时从 slot 128 恢复。无完整状态则从 Base 重新采集。历史尝试保留，统计按恢复边界拼接有效分支。第 8、16、24 步分别保存 `global_step_<k>/actor/huggingface`。缺权重时调用 veRL FSDP 转换器，缺 tokenizer 资产时取自同尺寸 Base。结束前核对 384 个位置、24 次更新和三份 HF 及训练状态。

## 评测与结果

评测使用主仓 ALF 控制解释器和 SGLang 的外部 checkpoint 入口。自评产物位于 Run 的 `eval/` 下。主仓外部结果保留 base / round-000 标记，实际轮次以 OPD 索引为准。每个尺寸共 10 个评测点，R0 共 370 题，R1–R3 共 842 题。R1、R2 无 Test。

| 训练步 | Feedback · dev | 独立 Dev · official_dev | Test · test |
|---|---:|---:|---:|
| 0 | 96 | 140 | 134 |
| 8 | 96 | 140 | — |
| 16 | 96 | 140 | — |
| 24 | 96 | 140 | 134 |

`$OPD_ROOT/results/` 下的四张表可重复生成。每个实际启动的 Run 都有非空的 `attempts.jsonl`。

| 表 | 核对内容 |
|---|---|
| `runs.csv` | 每 Run 一行，区分有效更新进度 `active_step`、可恢复步 `recovery_step`、训练完成和评测完成 |
| `rounds.csv` | 每 Run 四行，分列反馈、独立 Dev、Test 与缺项。未就绪的轮末导出不填路径和 attempt |
| `evaluations.csv` | 当前有效点的权重、训练来源、作业、原始指标和成绩。自评核对本地指标，共享 R0 使用已登记快照，汇总无需重读外部 Run |
| `costs.csv` | 每 Run 一行，分列实际、有效和额外开销，区分训练与评测 GPU 小时。同一作业重排的不同分配分别计入 |

教师后缀已包含在请求输入中。费用和缓存未获得时留空，可按作业及 session 与授权账单核对。共享 R0 的增量 GPU 成本为零，原始评测成本归主仓。单 seed 结果仅比较给定教学机会下的表现。

## 本地轻量检查

轻量检查需要 Python 3.11+、NumPy、PyYAML。缺少 veRL 时只核对实际批处理函数和 NumPy 数值梯度。缺少 Trinity 依赖时只静态读取 YAML。测试会打印未执行的路径。

```bash
python -B -m unittest discover -s tests -p test_rsi_opd.py
```
