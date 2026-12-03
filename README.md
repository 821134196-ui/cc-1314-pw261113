# 同一模型的两套推理入口适配层

一个真实可执行的 ONNX 小模型，配两套推理入口的适配层，覆盖：字段三态区分、
批内变长的顺序恢复、基于图形状约束的失败说明、双入口等价/单路输入、以及
带硬内存预算的流式预处理。

## 模型

`adapter_layer/model_builder.py` 构建序列分类器（opset 18）：

```
token_ids[B,T] int64   lengths[B] int64   features?[B,F] float32（ONNX optional）
      │                     │                      │
   Gather 嵌入表         掩码构造            OptionalHasElement
      └──────► 掩码均值池化 ◄┘                     │
                     │                         If 分支（缺失→全零 / 存在→取值）
                     └──────► Concat(F) → Gemm→ReLU→Gemm→Softmax → probs[B,3]
```

- `features` 是图里的 **optional 输入**：字段缺失走 `If` 的 else 全零分支，
  字段存在（含全零）走 then 的 `OptionalGetElement` 分支。缺失与全零在数值上
  恰好相等，但图分支不同——适配层必须把二者当成不同状态。
- 填充 id=0 的嵌入行强制全零，掩码外的填充对池化无数值贡献，保证同一行
  单独跑（T=行长）与批内跑（T=批内最大行长）逐元素一致。

## 两套入口（共用同一个 onnxruntime 会话）

| | 多张量入口 `MultiTensorEntry` | 固定缓冲入口 `FixedBufferEntry` |
|---|---|---|
| 张量 | 每次按批内最大长度动态构造命名张量 | 预分配 `[CAP_BATCH,CAP_LEN]` 等定长缓冲 |
| 可选字段 | 整批存在/整批缺失（对应图中单个 optional 张量） | 行级 presence 位图，混合时拆两个子批推理再合并 |
| 长度 | 动态 T，任意长度 | 受 CAP_LEN/CAP_BATCH 约束，超出带约束信息拒绝 |
| 顺序 | 原序 | 按长度稳定排序打包，逆置换恢复原顺序 |

## 字段四态（`states.py`）

`MISSING`（None，不喂 feed）/ `EMPTY`（含 0 维的空张量）/
`ZERO`（元素数>0 但全 0）/ `NONZERO`，由 `classify()` 显式区分。

## 形状约束与失败说明（`specs.py`）

约束全部从模型图提取，不硬编码业务数字：

- 输入 ValueInfo 的 elem_type、rank、静态 `dim_value`、符号 `dim_param`；
- 同名符号轴（B）跨输入的绑定关系；
- initializer（`embed_tbl[VOCAB,E]`）推出的取值域：token id 范围、`0 ≤ length ≤ T`。

校验失败抛 `AdaptError`，`explain()` 给出中文原因、图中约束提示与错误码
（`E_DTYPE / E_RANK / E_DIM_STATIC / E_SYMBOL_BIND / E_ID_RANGE /
E_LENGTH_RANGE / E_CAP_BATCH / E_CAP_LEN / E_MIXED_OPTIONAL` 等）。

## 流式与内存边界（`memory.py` + `StreamingInferencer`）

- 所有适配层缓冲经 `MemoryLedger` 登记，**分配前**预检预算，超预算抛
  `MemoryBudgetExceeded` 且不实际分配；
- 流式按 chunk 切分，固定缓冲跨块复用，输出区按总行数预分配；
- 实测 1000 行、32/块：峰值 15872 B / 预算 15936 B，较一次性物化省 86.9%；
  紧预算在输出区分配前即被拦截，进程 RSS 不随行数线性增长。

## 目录

```
adapter_layer/
  model_builder.py   构建 ONNX 模型（含 optional 输入与 If 分支）
  states.py          字段四态分类
  memory.py          内存账本与预算硬约束
  specs.py           图形状约束注册表 + 适配失败说明
  data.py            Row / BatchRequest
  entries.py         两套入口、固定缓冲、排序/逆置换、流式
tests/test_adapter.py  21 个 unittest
scripts/demo.py        端到端演示（打印每一项的实测证据）
models/                构建产物 tiny_seq_cls.onnx
```

## 运行

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m adapter_layer.model_builder     # 生成模型
.venv/bin/python -I scripts/demo.py                 # 端到端演示
.venv/bin/python -I -m unittest discover -s tests   # 测试（21 passed）
```
