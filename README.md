# DPO Alignment Demo 中文说明
本项目是一个用于讲解 Direct Preference Optimization（DPO，直接偏好优化）的教学型 demo。
项目采用清晰分工：
```text
WSL: 管理项目、准备数据、运行展示脚本、整理对比材料
Colab: 使用 GPU 执行 DPO 训练
```
本文重点不是追求显著训练效果，而是帮助理解 DPO 的核心思想、数据格式、训练流程，以及它和 SFT 的区别。
本文不展开 Colab 内部的具体操作步骤。Colab 只被视为 GPU 训练环境，用于运行本项目中的 DPO 训练脚本。
---
## 1. 项目目标
本 demo 展示：如何用一组偏好数据，让模型在同一个 prompt 下更倾向于 chosen 回答，而不是 rejected 回答。
偏好数据的基本形式：
```json
{
  "prompt": "写一封拒绝求职者的邮件，语气要客气。",
  "chosen": "感谢您对我们职位的关注。您的履历很优秀，但目前有更符合岗位的候选人。祝您未来顺利。",
  "rejected": "你没通过面试，不用来了。"
}
```
三个字段的含义：
```text
prompt: 用户问题或任务指令
chosen: 更符合人类偏好的回答
rejected: 较差、不合适或不符合偏好的回答
```
DPO 的目标不是让模型简单背下 chosen，而是让模型学会：在相同 prompt 下，chosen 这种回答风格比 rejected 更值得偏好。
---
## 2. 运行环境分工
本项目建议采用：
```text
WSL + Google Colab
```
WSL 是本地项目管理和 demo 展示环境。
WSL 主要负责：
```text
1. 创建和维护项目结构
2. 编写与整理 README、配置文件和脚本
3. 准备 preference_dataset.jsonl
4. 检查数据格式
5. 运行 baseline generation 脚本
6. 接收 Colab 训练完成后的模型文件
7. 运行 DPO 后输出生成脚本
8. 运行结果对比脚本
9. 整理 outputs/comparison.md 用于讲解
```
Colab 是 GPU 训练环境。
Colab 在本项目中只负责一件核心事情：
```text
运行 scripts/03_train_dpo.py 完成 DPO 训练
```
训练完成后，Colab 产出的模型文件会放回 WSL 项目中，用于后续对比和讲解。
本文不展开 Colab 内部操作，例如 notebook 创建、GPU 设置、clone repo、安装依赖、下载模型等步骤。这些属于执行细节，不是本文的知识重点。
---
## 3. 项目结构
建议项目结构如下：
```text
dpo_alignment_demo/
├── README.md
├── requirements.txt
├── data/
│   └── preference_dataset.jsonl
├── scripts/
│   ├── 01_prepare_dataset.py
│   ├── 02_baseline_generate.py
│   ├── 03_train_dpo.py
│   └── 04_compare_outputs.py
├── configs/
│   └── dpo_config.yaml
├── outputs/
│   ├── baseline_outputs.jsonl
│   ├── dpo_outputs.jsonl
│   └── comparison.md
└── models/
    └── dpo_aligned_model/
```
目录职责：
```text
data/: 存放 DPO 偏好数据
scripts/: 存放 demo 流程脚本
configs/: 存放训练配置
outputs/: 存放生成结果和对比报告
models/: 存放 DPO 训练后的模型或 adapter
```
---
## 4. WSL 中的推荐流程
进入项目目录：
```bash
cd ~/projects/dpo_alignment_demo
```
### 4.1 准备项目文件
确认项目中包含：
```text
requirements.txt
data/preference_dataset.jsonl
configs/dpo_config.yaml
scripts/01_prepare_dataset.py
scripts/02_baseline_generate.py
scripts/03_train_dpo.py
scripts/04_compare_outputs.py
```
### 4.2 准备偏好数据
核心数据文件：
```text
data/preference_dataset.jsonl
```
每一行是一条 JSON 数据，包含：
```text
prompt
chosen
rejected
```
建议 demo 数据先控制在几十条以内。教学 demo 的重点不是训练出一个强模型，而是让听众理解 DPO 的数据结构和优化目标。
### 4.3 检查数据格式
运行：
```bash
python scripts/01_prepare_dataset.py
```
这个脚本建议检查：
```text
1. 每条数据是否是合法 JSON
2. 是否包含 prompt/chosen/rejected 三个字段
3. 字段是否为空
4. chosen 和 rejected 是否明显不同
5. 数据是否能被训练脚本读取
```
### 4.4 生成 baseline 输出
在训练前，先对同一批 prompt 生成 baseline 输出：
```bash
python scripts/02_baseline_generate.py
```
输出保存到：
```text
outputs/baseline_outputs.jsonl
```
baseline 的作用是作为训练前的参考。
### 4.5 接收 Colab 训练结果
DPO 训练在 Colab 中完成。
训练完成后，将产物放回：
```text
models/dpo_aligned_model/
```
如果使用 LoRA，这个目录通常保存 adapter，而不是完整模型。
### 4.6 生成 DPO 后输出
当训练产物已经放回 WSL 后，用同一批 prompt 生成 DPO 后输出。
建议输出到：
```text
outputs/dpo_outputs.jsonl
```
实际项目中，建议让生成脚本支持两种模式：
```text
baseline mode: 使用训练前模型生成 baseline_outputs.jsonl
dpo mode: 使用 DPO 训练产物生成 dpo_outputs.jsonl
```
### 4.7 生成比较报告
运行：
```bash
python scripts/04_compare_outputs.py
```
输出：
```text
outputs/comparison.md
```
comparison.md 应突出：
```text
1. 同一个 prompt 下，训练前回答是什么
2. DPO 后回答是什么
3. chosen/rejected 偏好希望改变什么
4. 模型是否更接近 chosen 风格
5. 哪些变化只是轻微变化，不应过度解读
```
---
## 5. DPO 核心知识
DPO 的全称是：
```text
Direct Preference Optimization
```
中文可以理解为：
```text
直接偏好优化
```
它是一种用于大语言模型 alignment 的方法。
Alignment 的目标是让模型输出更符合人类偏好，例如：
```text
更有帮助
更准确
更礼貌
更安全
更少武断表达
更符合任务要求
```
DPO 使用的数据不是单一标准答案，而是偏好对。
每条数据告诉模型：
```text
对于这个 prompt，chosen 比 rejected 更好。
```
训练时，DPO 会鼓励模型提高 chosen 的相对概率，同时降低 rejected 的相对概率。
一句话概括：
```text
DPO 不是只教模型生成一个答案，而是教模型在两个回答中偏好更好的那个。
```
---
## 6. SFT 与 DPO 的区别
SFT 和 DPO 都是模型训练或对齐中常见的阶段，但它们解决的问题不同。
SFT 的全称是：
```text
Supervised Fine-Tuning
```
中文是：
```text
监督微调
```
SFT 数据通常长这样：
```json
{
  "prompt": "写一封拒绝求职者的邮件，语气要客气。",
  "response": "感谢您对我们职位的关注。您的履历很优秀，但目前有更符合岗位的候选人。祝您未来顺利。"
}
```
SFT 的训练目标是：
```text
给定 prompt，让模型尽量生成 response。
```
DPO 数据通常长这样：
```json
{
  "prompt": "写一封拒绝求职者的邮件，语气要客气。",
  "chosen": "感谢您对我们职位的关注。您的履历很优秀，但目前有更符合岗位的候选人。祝您未来顺利。",
  "rejected": "你没通过面试，不用来了。"
}
```
DPO 的训练目标是：
```text
给定 prompt，让模型更偏向 chosen，而不是 rejected。
```
核心区别：
```text
SFT: 学答案
DPO: 学偏好
```
更完整地说：
```text
SFT 学的是 prompt 到 response 的模仿关系。
DPO 学的是 chosen 相对于 rejected 的偏好关系。
```
对比表：
| 项目 | SFT | DPO |
|---|---|---|
| 英文 | Supervised Fine-Tuning | Direct Preference Optimization |
| 中文 | 监督微调 | 直接偏好优化 |
| 数据格式 | prompt + response | prompt + chosen + rejected |
| 训练目标 | 模仿标准答案 | 偏好更好的回答 |
| 关注重点 | 任务能力 | 人类偏好 |
| 常见位置 | 通常在前 | 通常在 SFT 后 |
| 直观理解 | 老师给标准答案 | 老师比较两个答案 |
为什么 DPO 通常在 SFT 后？
```text
SFT 解决“会不会答”。
DPO 解决“答得好不好、偏好是否合适”。
```
SFT 先让模型学会基本的指令跟随、回答格式和任务能力。DPO 再进一步让模型学习偏好：什么回答更礼貌、更稳健、更安全、更符合人类期待。
---
## 7. DPO 中的两个模型角色
DPO 训练中通常有两个模型角色：
```text
Policy model
Reference model
```
Policy model 是当前要训练的模型，会根据 DPO loss 更新参数。
Reference model 是参考模型，通常来自训练前的同一个基础模型，并在 DPO 训练中保持不变。
Reference model 的作用是作为对照，避免 policy model 为了迎合偏好数据而偏离原有语言能力太远。
一句话理解：
```text
Policy model 负责学习，Reference model 负责提供参照。
```
---
## 8. 本 demo 的训练流程
本 demo 的完整逻辑可以分为六步。
### Step 1: 准备偏好数据
准备：
```text
data/preference_dataset.jsonl
```
每条数据包含 prompt、chosen、rejected。
数据设计要尽量体现清晰偏好，例如礼貌与粗鲁、谨慎与武断、具体与空泛之间的差异。
### Step 2: 检查数据
运行：
```text
scripts/01_prepare_dataset.py
```
确认数据结构正确、字段完整、内容可读取。
### Step 3: 生成训练前输出
运行：
```text
scripts/02_baseline_generate.py
```
保存训练前输出到：
```text
outputs/baseline_outputs.jsonl
```
这一步的意义是建立对照组。
### Step 4: 在 Colab 中进行 DPO 训练
Colab 使用 GPU 运行：
```text
scripts/03_train_dpo.py
```
脚本读取：
```text
configs/dpo_config.yaml
data/preference_dataset.jsonl
```
训练产物保存到：
```text
models/dpo_aligned_model/
```
本文不展开 Colab 内部操作，因为 demo 重点是 DPO 概念和流程，而不是 notebook 使用教程。
### Step 5: 生成 DPO 后输出
将训练产物放回 WSL 后，用同一批 prompt 生成 DPO 后输出。
输出保存到：
```text
outputs/dpo_outputs.jsonl
```
这一步必须使用和 baseline 相同或高度一致的 prompt，否则比较不公平。
### Step 6: 生成对比报告
运行：
```text
scripts/04_compare_outputs.py
```
生成：
```text
outputs/comparison.md
```
报告重点是解释模型回答风格是否更接近 chosen 的偏好方向。
---
## 9. 关于 Qwen/Qwen2.5-0.5B-Instruct
本 demo 使用：
```text
Qwen/Qwen2.5-0.5B-Instruct
```
它在 demo 中作为基础模型来源。
DPO 训练时，它会用于构建：
```text
Policy model: 会被训练更新
Reference model: 保持不变，用作参照
```
训练后的产物保存在：
```text
models/dpo_aligned_model/
```
如果使用 LoRA，训练产物通常是 adapter，而不是完整模型。这意味着后续使用时，需要把 adapter 与基础模型组合起来进行生成。
本 README 的重点不是模型效果评测，而是说明：DPO 如何基于偏好数据改变模型的回答倾向。
---
## 10. 关于 LoRA 和 Adapter
LoRA 是一种参数高效微调方法。
它不是一种训练目标，而是一种训练方式。
可以这样区分：
```text
DPO: 训练目标，学习 chosen/rejected 偏好
LoRA: 训练方式，只更新少量额外参数
Adapter: 训练结果，保存 LoRA 学到的参数
```
因此，本 demo 中的训练可以理解为：
```text
用 DPO 作为目标，用 LoRA 作为方式，得到一个 DPO adapter。
```
这样做的好处是训练成本较低，适合 demo。
---
## 11. Demo 展示建议
展示时不建议把重点放在“结果提升了多少”。
更建议围绕知识讲解：
```text
1. 什么是 alignment
2. 为什么需要偏好数据
3. DPO 数据为什么包含 chosen 和 rejected
4. SFT 和 DPO 的训练目标有什么不同
5. policy model 和 reference model 分别做什么
6. WSL 和 Colab 为什么要分工
7. comparison.md 应该如何解读
```
对运行结果的讲解要克制。
小规模 demo 数据和少量训练步数，只能说明流程和方向，不适合声称模型能力已经显著提升。
更稳妥的表达是：
```text
这个 demo 展示了 DPO alignment 的训练机制和工程流程。
训练后输出可以作为偏好变化的观察材料，但不代表严格评测结论。
```
---
## 12. 如何解读 comparison.md
`outputs/comparison.md` 应该服务于讲解，而不是作为正式 benchmark。
推荐关注：
```text
1. 回答是否更礼貌
2. 回答是否更具体
3. 回答是否减少武断表达
4. 回答是否更符合 prompt 要求
5. 回答是否更接近 chosen 数据风格
```
不建议过度关注：
```text
1. 单个样本是否明显变好
2. 少量训练步数下 loss 是否大幅下降
3. 一次生成结果是否可以代表模型整体能力
```
DPO demo 的结果更适合被当作教学观察，而不是严肃评测。
---
## 13. 配置文件关注点
`configs/dpo_config.yaml` 中通常包含：
```text
model_name
output_dir
dataset_path
learning_rate
beta
max_steps
num_train_epochs
per_device_train_batch_size
gradient_accumulation_steps
max_length
max_prompt_length
fp16
bf16
use_lora
```
几个重要参数：
```text
beta: 控制 policy model 偏离 reference model 的程度。
learning_rate: 控制训练更新幅度。DPO 通常使用较小学习率。
max_steps: 控制 demo 训练步数。教学 demo 可以设置较小。
max_length: 控制 prompt + answer 的最大长度。
max_prompt_length: 控制 prompt 的最大长度。
```
配置文件的作用是让 demo 更容易复现和调整。
---
## 14. 数据设计建议
偏好数据质量比数量更重要。
好的 DPO 样本应该满足：
```text
1. prompt 清晰
2. chosen 明显优于 rejected
3. chosen 不只是更长，而是真的更好
4. rejected 体现明确问题，例如粗鲁、空泛、武断、不安全
5. 数据风格和 demo 目标一致
```
不建议构造太模糊的样本。如果 chosen 和 rejected 都差不多，模型很难从中学习稳定偏好。
---
## 15. 本 demo 的一句话总结
本项目用 WSL 管理代码、数据和展示材料，用 Colab GPU 运行 DPO 训练；通过 `prompt/chosen/rejected` 偏好数据，讲解 DPO 如何让模型更倾向于人类偏好的回答，并说明它和 SFT 在训练目标上的根本区别。
