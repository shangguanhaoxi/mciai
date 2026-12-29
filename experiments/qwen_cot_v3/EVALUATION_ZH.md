# MCIAI V3 新 SFT 权重评测执行清单

2026-12-29 · 涎腺肿瘤五分类 · Qwen3.5-9B · Fold 0

**V3-R1 修订：** 每个训练病例仅构造一个正式 Thinking 训练样本，不再进行独立短分类；分类仅监督推理后的真实答案。新训练必须有至少一条经独立审核的完整正式样本；无审核正文时仅允许独立诊断训练。正式推理预设上限 4096，训练集十病例冒烟门槛为合法答案、完整协议、完整证据各至少 8/10，循环至多 2/10。未通过不应进入全量验证；零合法答案或零完整协议的权重禁止手动或自动冻结。保留严格主口径，不从思考区补答案。

**执行目标**　指定新 SFT 权重后，先确认它能按 V3 流程完成五分类，再回答三个问题。证据是否准确且完整？临床措辞是否影响视觉描述？写下的视觉证据能够为分类增加多少信息？本文件不包含新模型的实测结果。

**权重变更**　本轮从原始基座新训 SFT。禁止默认加载或叠加旧 V1 checkpoint-02。若交付 LoRA，核对训练时的基座与新 adapter。若交付合并权重，直接加载一次。旧 V1/V2 仅作历史对照。

## 一、给执行者的任务单

> 收到新权重路径后，按本文件核对真实训练配置、分割、模板和代码版本。先检查已有同配置缓存，完成 A 和 B。若已指定最终权重及固定推理配置，继续 C、D 和满足条件的 E，完成 F 后汇总。若只给候选权重，先跑验证集并按下文约定选定一个，再进入测试。每项标记完成、部分完成、缺少条件或执行失败，写明实际分母。不得用旧模型、猜测的标签、未核实的评分器或报告文字替代缺失条件。额外实验缺条件时继续其他可执行项目。

| 顺序 | 运行内容 | 范围 | 优先级 |
|---|---|---|---|
| A | 加载与生成检查，核验阶段边界和停止信号 | 训练集每类 2 次，共 10 次 | 必跑，已有相同版本记录可复用 |
| B | 每个候选权重完整生成，计算分类、协议、证据和资源指标 | 验证集 79 次 / 76 人 | 必跑 |
| C | 最终权重完整生成一次，沿用 B 的全部自动指标 | 测试集 80 次 / 77 人 | 必跑，锁定后执行 |
| D | 触诊与超声边界干预、解码稳定性、证据模板对照 | 最终权重，验证集，详见第四节 | 研究诊断，独立记录 |
| E | 视觉证据增量评分、病灶遮挡、图像盲审与鉴别复核 | 验证集可配对病例 | 有评分器、定位或审核者时分别执行 |
| F | 逐例核账、分亚型错误表、历史对照、汇总结论 | 验证与测试分别出表 | 必做 |

**最小正式推理量**　单一最终权重需 79 + 80 = 159 次完整生成，两个划分分开报告。训练集调试、诊断组、重采样均不进入该分母。分类、结构、截断、证据和回看统计复用同一份主输出。没有必要为每个指标重新生成。优先保存所有需 GPU 的输出，再离线汇总和盲审。

### 运行前一次性登记

- [ ] 记录新权重路径、类型、权重与基座摘要、训练 commit、训练步数、随机种子、精度、processor、训练目标、各段 loss mask 和有效监督 token 数。若训练时只监督证据前缀，单列证据结束即停止、无法继续鉴别及无答案的比例。无日志填未知。
- [ ] 检查训练 233 次 / 230 人、验证 79 次 / 76 人、测试 80 次 / 77 人。患者跨划分互斥，检查 ID 唯一，双图配对及顺序无误。以锁定的 manifest 为准，计数不符先查版本，禁止凑数。
- [ ] 核对真实 V3 的生成接口、字段定义、模板预填和终止符。输入只含灰阶图、CDFI、初诊原文及任务说明。排除报告、病理、类别标签、含部位编码的旧 query 和旧预测。生成文件锁定后再关联真值。
- [ ] 一次连续生成，依次包含视觉 12 项、临床 9 项、鉴别分析，思考区外只给一个五类代码。保留原始生成、停止原因、各段 token 边界及解析状态。若新训练契约已变更，显式记录差异，按实际契约适配解析器，不能套用旧格式给模型判错。
- [ ] 若新训练已配套正式推理设置，沿用并锁定。否则采用上一版建议值，原生 Thinking 开启，总上限 4,096 新 token，采样开启，temperature 1.0，top_p 0.95，top_k 20，min_p 0，repetition_penalty 1.0，presence_penalty 1.5 只作用于新增部分且只施加一次，seed 42。起步 batch 1，批量扩大后核验逐行停止与续跑一致性。参数不受支持时明确记录，禁止静默忽略。
- [ ] 每组以模型、提示词、数据、解析器、生成参数及种子生成唯一运行编号。只续跑确实缺失的记录。截断、循环、格式错误均为首轮结果，不能挑最好的一次覆盖。

### 如何确定权重

已指定最终权重时直接登记该权重，不再用新结果换权重。若需从多个候选中选择，先冻结候选列表和规则。**建议以验证集全样本 Macro-F1 最高为首选**，同分按严格端到端成功率、全样本准确率、较早训练步依次决胜。使用未四舍五入的数值。同时报告 ACC、BCA、MEC 各自的命中数与证据覆盖，避免总体分数掩盖少数类退化。若同一权重只会输出单一类别或完全不产生证据，如实报告任务失败，不称为可用模型。测试集不得用于选权重、改提示词、调阈值或挑随机种子。

## 二、主结果表必须计算什么

评价单位为一次检查。N 是分割清单中全部应评检查数。五类顺序固定为 ACC、BCA、MEC、PA、WT。结果表用“分子/分母（百分比）”，无适用分母写 NA。亚型 ACC 与准确率 Accuracy 不混用缩写。

| 指标 | 计算口径 |
|---|---|
| **Macro-F1** | 每类 F1 = 2TP / (真实类数 + 预测为该类数)，固定五类等权平均。有真实病例但无该类预测时 F1 为 0 |
| **全样本 Accuracy** | 正常结束、思考区外唯一合法答案且正确的检查数 / N。证据格式错误但答案满足上述条件可计正确 |
| **严格端到端成功率** | 协议完整且答案正确数 / N。协议要求正常结束、证据顺序和字段合法、鉴别非空、答案合法且无额外正文。与 Accuracy 的差值反映答对但流程不合规的比例 |
| Balanced Accuracy | 五类召回率等权平均。附各类支持数、预测数、TP、Precision、Recall、F1。无该类预测时 Precision 写 NA |
| 混淆矩阵 | 真实五类 × 预测五类及 FAIL 共六列，给出计数和按行比例。FAIL 对真实类计 FN，不当作第六个病种参与平均 |
| 有效答案率及条件准确率 | 正常结束且答案合法数 / N，正确数 / 有效答案数。条件准确率只用于判断错误来自分类还是生成 |
| 失败与类别偏向 | 按真值类别拆分 FAIL、错分为 PA、从未预测的类别。列出 ACC、BCA、MEC 分别错到哪一类，不能只报三类合计 |
| 统计不确定性 | 按患者有放回抽样 2,000 次，抽中患者保留其全部检查。报告 95% 百分位区间。重抽后缺少真值类别时该次宏指标记 NA，报告有效重复数。模型差值使用同一批患者配对重抽 |

**失败处理**　不得从鉴别正文、提示词或未闭合输出中猜答案。超长、循环、异常和无效答案均计错。缺记录暂计 FAIL 并标记结果不完整，排查漏跑后再定稿。若证据块完整但后续失败，仍可评价该证据块。重复 ID、跨划分混入或真值错位必须先纠正。

### 生成流程与成本

1. 分别统计正常结束、视觉可解析、临床可解析、完整证据、鉴别非空、合法答案、完整协议、提前诊断和证据后提前终止的比例。协议结构与医学内容分开打分。
2. 每例保留一个主要失败原因及所有伴随标记。主因按运行异常、循环、预算耗尽、其他异常停止、答案非法、其余协议错误依次归因。停在视觉、临床、鉴别、答案或其他位置另列。输出“证据完整但没有答案”的病例清单。
3. 统计各段及总生成 token 的中位数、P95、最大值，记录可分段分母。汇总总耗时、检查吞吐量、峰值显存和硬件，批处理注明 batch。将成功与截断样本分开看，避免把长鉴别和重复循环混为一类。

## 三、第一阶段与鉴别阶段的专项评价

### 3.1 先看证据覆盖，再看一致性

每个字段保留原文、规范值、来源、可判定性及冲突标记。明确阴性、未提供、无法评估、不适用、解析失败分开。参考值缺失时不判阴性。程度词和分布不得按报告置空或改写。

| 证据 | 需要输出的指标 | 重点排查 |
|---|---|---|
| 灰阶 | 形态、分叶、超声边界、回声、均匀性、后方回声逐字段覆盖、一致、冲突、遗漏和待复核数 | “稍欠规则”与“规则”混淆，分叶“无”未识别，后方增强近似恒定输出 |
| CDFI | 血流有无、丰富度、分布、形态分开评分。内部与周边做两个独立标签，给出阳性召回、明确阴性误报及分母 | “提到内部”不能推出“周边阴性”。未见血流却填写丰富、具体分布或形态单列 |
| 临床 | 部位、年龄、性别、病程、触诊边界、活动度、质地、压痛逐字段报告原文支持率、已提供信息召回率、无依据填入和冲突 | 重点核验性别和病程是否被整列置空，原文没写不能从元数据补入 |
| 三个 other | 分开报非空率、有效补充、明确错误、无法核实。检查跨部位词、诊断泄露及内部矛盾 | 复核“门静脉”等跨部位内容，避免误伤“门样”。若错误减少同时描述清空，不能直接判为改善 |

**统一分母**　对有明确参考且适用的字段，记总数 R。把结果互斥分为一致 M、明确冲突 C、缺失或弃答 O、待复核 U，满足 R = M + C + O + U。报可判定覆盖 (M+C)/R、全参考匹配 M/R、已判定一致 M/(M+C)、冲突 C/R、遗漏 O/R 和待复核 U/R。若整个块解析失败，参考明确的字段计入 O 并注明原因。另给每个字段最常见预测及占比，检查恒定输出。先逐字段出表，再汇总，不能让高频字段淹没低频征象。

临床按独立事实拆分。原文支持率为有原文依据的提取事实数 / 可核查的提取事实数，召回率为正确提取事实数 / 原文明示的目标事实数。无依据新增、与原文矛盾及无法判断分别计数。原文无触诊描述却填写边界时，必须进入无依据检查。

**报告只作弱参考。** 以上视觉自动指标命名为报告一致性。若有审核者，先隐藏模型答案、病理和报告，在验证集 79 次检查上独立判断超声边界与周边血流，再核对生成结果。报告静态图可判定率、可判定范围内的正确率与遗漏率。没有盲审时仅交付待审表，图像准确率填 NA。

### 3.2 鉴别是否有依据

- 自动统计带来源的回看补充和修正次数、出现率、鉴别与答案明确矛盾的待审例数。分母分别列出可解析鉴别数及回看事件数。关键词命中仅用于筛查。
- 审核者逐条标注关键鉴别主张是否由第一阶段支持、由原始输入回看支持、缺乏依据、与证据相反或无法判定。另记是否把缺失信息当阴性、是否把触诊当超声、是否忽略反对证据。
- 分列纠正原错误、引入新错误、合理补充及无法判断。第二阶段修正不回填第一阶段。输出“证据错误但答对”“证据充分但答错”两类实例，保留已审核分母，不以最终答对代替推理评价。仅审查异常组时禁止外推总体比例。

## 四、只对最终权重追加的验证集实验

所有附加组独立缓存，对照病例按检查 ID 配对。先锁定组别与参数。模型训练过的病例仅供调试，本轮把来源诊断放在验证集，避免将记住训练病例误认为能泛化。诊断不改变正式测试输入，不重做旧全局随机打乱实验。

### D1　触诊信息会不会改变超声描述

选取初诊明确提及触诊边界且可以移除该描述的验证病例。先锁定名单、排除原因和可匹配对照。四组均用确定性解码、同一双图和相同字段定义，可在完整证据块结束时停止。原始采样输出不可充当确定性 S0。

| 组 | 输入改动 | 主要检查 |
|---|---|---|
| S0 | 完整初诊 | 两个边界各自的提取情况 |
| S1 | 去掉所有触诊边界表述，保留其他内容 | 触诊是否转为未提供，超声边界是否改变 |
| S2 | 删除长度相近且不涉及边界的片段 | 普通文本编辑造成的改变率 |
| S3 | 初诊内容留空，仅双图和任务说明 | 视觉描述与 S0 的差异，尤其超声边界与血流 |
| S4，有可靠定位时 | 原文不变，分别遮挡病灶和等面积非病灶区域 | 视觉征象是否对目标遮挡响应，临床字段是否随之改变 |

主量为 S1 对 S0 的超声边界改变率减去 S2 对 S0 的改变率，限三组共同可解析且成功匹配的检查。另报 S0 正确提取触诊的分母及其中 S1 正确转为未提供的比例。无匹配 S2 时单报 S1。展示由明确判断转为无法评估的次数、缺失配对和反向变化。若两个边界都不响应，优先排查恒定输出。只有独立复核原图后才能判断变化是否为混用。

### D2　解码稳定性与显式证据对照

1. 若正式使用随机采样，复用验证集 seed 42 主结果，追加 43、44 两组完整生成，其他配置一致。若主 seed 不同，使用主 seed 及其后两个整数。报告三次 Accuracy、Macro-F1、协议通过率的均值与范围，三次均有效时的答案一致率、三次均有效比例、关键字段改变率及正确与失败互转数。不得拿最佳一次替换主结果。确定性主流程无需重复三次。
2. 保持权重、图文输入、类别释义、总预算、主 seed 和答案标签一致，追加一组不强制输出 21 个字段的鉴别分类。报配对 Accuracy、Macro-F1、有效答案率、截断率和长度差，列出仅一组正确的检查数。记录对照中自发输出证据的比例。对照不按 V3 的完整证据协议处罚。若模型仍照写证据，说明该对照未充分改变行为，不能归因于证据本身。
3. 按建议采样配置，D2 最多增加 237 次完整生成。正式 159 次加上 D2 合计 396 次，另计 10 次调试、S 组取证与下述评分。已有匹配缓存只复用一次。

### E　视觉证据是否带来分类增量

使用同一冻结评分器，先在训练集核验五个完整类别代码的序列打分、类别分布、图文输入适配与标签泄露。评分器若严重偏向一两类，保留诊断并停止效用解释。无可用评分器时写明缺口，不把主模型的生成频率充当类别概率。

| 组 | 评分输入 | 比较意义 |
|---|---|---|
| U0 | 初诊原文 | 临床基线 |
| U1 | 初诊原文 + 生成的视觉证据 | U1 − U0 为视觉文字增量 |
| U2 | 初诊原文 + 原始双图 | U2 − U0 检查评分器是否能利用图像 |
| U3 | 初诊原文 + 生成的视觉证据 + 原始双图 | U3 − U1 为回看图像增量，U3 − U2 为有图时文字增量 |

每个完整代码跨 token 求对数概率和，再在五类间做 log-softmax。对共同可评分的检查计算真实类别对数概率的配对差及患者聚类区间，同时报分类指标和排除数。输入中不得放入生成的诊断、鉴别正文、报告或病理，不按报告修改视觉字段。若视觉块已有诊断泄露，单列并从主效用分析排除。

若 U2 未优于 U0，不能凭 U3 接近 U1 宣称证据已经充分。联合输入生成的视觉块可能包含临床线索，结合 S3 解释。该分差只代表当前评分器下的任务效用，不能换算成信息保留百分比，也不能证明模型实际依赖了证据。只有生成结果而无可靠分数时，不强算 AUROC、校准误差或互信息。

## 五、交付与验收

| 输出 | 验收条件 |
|---|---|
| run.json、selection.json | 可追溯到新权重、基座、训练方式、候选列表、选定依据、输入版本、提示词、解码和代码版本 |
| generations.jsonl、parsed.jsonl | 每例可追溯到同一次生成、停止原因、各段解析结果和 token 统计。原文与真值分开保存 |
| metrics.json、per_class.csv、confusion.csv | 验证与测试分别输出，矩阵总数等于对应 N。全样本 Accuracy ≥ 严格成功率，合法正确数不超过有效数 |
| evidence_fields.csv、review_queue.csv | 每字段分母与状态相加核对。汇总两种边界、周边血流、性别、病程、跨部位错误、回看修正等待审项 |
| failures.csv、paired.csv | 包含分割、脱敏 ID、真值、预测、失败阶段、截断与循环、配对变化和缺配原因。仅在锁定生成后关联真值 |
| summary.md | 首页分列验证与测试的主指标及区间、五类召回、失败构成、证据覆盖与冲突、来源诊断、成本。列出未完成项、缺失条件及能支持的结论 |

历史结果仅在病例、真值和失败口径能对齐时按检查配对比较 V1/V2。报告共同病例数、纠正数、新增错误数和指标差值。新权重与旧版还存在模板、推理方式等差异，不将全部变化归因于新 SFT。旧版已使用过该测试集，应称为既有内部测试集。含原始病例资料的记录只存受控目录。

## 附录　可直接运行的离线主指标核算

当前可核实的 [V3-Pilot](https://github.com/shangguanhaoxi/mciai/tree/77916bffd2696f4e860a3a69d9cac81635ef08eb/experiments/qwen_cot_v3_pilot) 仅做训练集候选筛选。新 SFT 的实际加载和生成命令需与权重所在版本核对。本附录只核算已生成的预测，不能加载模型、解析原始输出或代替专项分析。仅依赖 Python 3 标准库，使用时在受控结果目录操作。

从正式解析结果导出以下两份 JSONL，每行一次检查，列名和布尔类型按示例。示例为虚构记录。ref 的 patient_id 为稳定脱敏分组 ID，pred 不含真值。protocol_ok 只有在正常结束且全部协议成立时才为 true。answer_ok 表示答案块合法，失败时 answer 可为 null。训练集调试不得混入。

```json
{"case_id":"demo01","patient_id":"p01","split":"val","label":"WT"}
```

```json
{"case_id":"demo01","split":"val","normal_end":true,"visual_ok":true,"clinical_ok":true,"protocol_ok":true,"answer_ok":true,"answer":"WT"}
```

可手动将末尾 Python 代码保存为 score_v3.py，或在 Markdown 所在目录运行以下命令。核算输出独立命名，不覆盖主评测器结果。complete 为 false 时先检查 missing_ids，不能直接签发结果。脚本核对数量与重复 ID，跨划分患者互斥仍须在预检单独验证。

```bash
awk '/^```python$/{on=1;next} /^```$/{on=0} on' MCIAI_V3_新SFT权重评测执行清单.md > score_v3.py
python3 score_v3.py val_ref.jsonl val_pred.jsonl val > val_core_check.json
python3 score_v3.py test_ref.jsonl test_pred.jsonl test > test_core_check.json
```

```python
import sys, json, math, random
from collections import Counter, defaultdict
from pathlib import Path

labels = ['ACC','BCA','MEC','PA','WT']
flags = ['normal_end','visual_ok','clinical_ok','protocol_ok','answer_ok']
def read(file):
    result = {}
    for line in Path(file).read_text(encoding='utf-8-sig').splitlines():
        if not line.strip(): continue
        row = json.loads(line)
        k = row['case_id']
        if not isinstance(k,str) or not k or k in result:
            raise ValueError(f'Invalid or duplicate case_id in {file}: {k}')
        result[k] = row
    return result

ref, pred = map(read, sys.argv[1:3])
split = sys.argv[3]
expected = {'val':(79,76),'test':(80,77)}[split]
if (len(ref),len({v['patient_id'] for v in ref.values()})) != expected:
    raise ValueError('Check Fold 0 counts')
if set(pred)-set(ref): raise ValueError('Unexpected IDs')
groups = defaultdict(list)
counts = Counter()
missing = []
for k,r in ref.items():
    y,p = r['label'],r['patient_id']
    if r['split']!=split or y not in labels or not isinstance(p,str) or not p:
        raise ValueError(f'Bad reference {k}')
    a = pred.get(k)
    if a is None:
        missing.append(k)
        groups[p].append((y,'FAIL',False))
        continue
    if a['split']!=split or any(type(a[f]) is not bool for f in flags):
        raise ValueError(f'Bad flags or split {k}')
    if a['protocol_ok'] and not all(a[f] for f in flags):
        raise ValueError(f'Inconsistent protocol {k}')
    if a['answer_ok'] and a['answer'] not in labels:
        raise ValueError(f'Bad answer {k}')
    z = a['answer'] if a['normal_end'] and a['answer_ok'] else 'FAIL'
    counts.update(f for f in flags if a[f])
    groups[p].append((y,z,a['protocol_ok'] and y==z))

def div(a,b): return a/b if b else None
def metrics(rows):
    n = len(rows)
    m = Counter((y,z) for y,z,_ in rows)
    per = {}
    for c in labels:
        tp = m[c,c]
        t = sum(m[c,j] for j in labels+['FAIL'])
        q = sum(m[j,c] for j in labels)
        per[c] = dict(n=t,pred=q,tp=tp,precision=div(tp,q),
                      recall=div(tp,t),f1=div(2*tp,t+q) if t else None)
    full = all(v['n'] for v in per.values())
    count = sum(m[c,c] for c in labels)
    valid = n-sum(m[c,'FAIL'] for c in labels)
    return dict(n=n,correct=count,valid=valid,accuracy=count/n,
        conditional_accuracy=div(count,valid),strict=sum(b for _,_,b in rows)/n,
        macro_f1=sum(v['f1'] for v in per.values())/5 if full else None,
        balanced_accuracy=sum(v['recall'] for v in per.values())/5 if full else None,
        per_class=per,matrix={y:{z:m[y,z] for z in labels+['FAIL']} for y in labels})

clusters = list(groups.values())
out = metrics([r for g in clusters for r in g])
out.update(split=split,patient_n=len(clusters),missing_ids=missing,
           complete=not missing,flag_rates={f:counts[f]/len(ref) for f in flags})
rng = random.Random(42)
samples = {k:[] for k in ['accuracy','macro_f1','balanced_accuracy','strict']}
for _ in range(2000):
    b = metrics([r for g in rng.choices(clusters,k=len(clusters)) for r in g])
    for k,v in samples.items():
        if b[k] is not None: v.append(b[k])
out['patient_bootstrap'] = {}
for k,v in samples.items():
    v.sort()
    out['patient_bootstrap'][k] = dict(valid=len(v),total=2000,
        ci95=[v[math.floor((len(v)-1)*a)] for a in (.025,.975)] if v else None)
print(json.dumps(out,ensure_ascii=False,indent=2))
```

## 仓库入口（针对本仓库产出的新 V3 LoRA）

详细参数见 README。清单中合并权重、S4 遮挡和人工鉴别真值属于条件性工作，本目录未提供自动执行或补写。有实际独立图像标注时，离线报告可读回本目录待审表；没有标注则不输出图像真值精度。V1/V2 旧结果要统一口径、检查共同病例后另行对比，不作新 SFT 的单因素归因。原始文件和人审私密映射不得推送版本库或未经授权发送。

1. A/B/C 沿用 run_v3.py 的新 LoRA 冒烟、验证、冻结后测试。每次只追加匹配缺失批次。
2. 对多个权重，先用 report_v3.py plan 注册候选权重及规则，再用 report_v3.py select 对相同配置验证结果离线选权重。selection.json 可直接作为 infer --frozen 的测试锁。固定过的最终权重可用 plan --preselected（序号从 1 开始）登记。
3. 用 report_v3.py report 从锁定缓存分别导出验证与测试；--allow-partial 只出非正式核账。受控目录保留案例/配对对照匿名映射。原始术语及人审材料属于本地私密文件。
4. 用 run_v3.py source-diagnostic --split validation 执行最终权重 S0–S3。D2 用相同配置跑主 seed 和主 seed+1,+2 的验证，再单独跑 --arm direct（主 seed）；report_v3.py compare 离线汇总。主结果不改 seed。
5. 先用训练集冒烟的锁定视觉证据运行 utility_v3.py --split train 检查冻结评分器。只有核验通过时再执行 --split validation --scorer-calibration 指向对应训练诊断目录。10 例仅用于筛查明显故障，不能证明评分器可靠；验证仍按实际共同分母与类别分布报告。
6. report --blind-review-queue 导出验证集无真值、无模型预测图像待审 CSV；私密键只供受控的图像交付操作，不发给审查者。结果列 us_margin 允许 clear/unclear/unassessable，peripheral_flow 允许 present/absent/unassessable。完成后用 --image-review 加 --private-review-key 在新目录离线核算。鉴别正文复核文件不是图像盲审材料，不附病理真值。未做人审时保留待审队列，不能把算法关键词标记称为医学真值。
