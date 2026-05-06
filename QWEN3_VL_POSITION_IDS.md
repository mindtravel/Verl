# VidEgoThink GRPO 中的 Qwen3-VL position_ids 协议

本文只记录当前 `VidEgoThink -> images parquet -> verl GRPO overfit -> Qwen3-VL-4B-Thinking` 这条训练链路中实际涉及的 `position_ids` 形状。

## 最终协议

进入 HF Qwen3-VL `language_model` 前，`position_ids` 必须是：

```text
[3, batch, seq]
```

其中 3 个通道是 Qwen3-VL mRoPE 需要的：

```text
[t, h, w]
```

## 当前 RL 训练链路

| 形状 | 来源 | 处理 |
| --- | --- | --- |
| `[1, 4, seq]` | `AgentLoopWorker._compute_position_ids()` 在完整 prompt + response 上生成。4 通道固定为 `[text, t, h, w]`。 | 这是唯一源头布局，不符合直接抛错。 |
| `[batch, seq, 4]` | TensorDict / nested tensor 内部布局。ragged 维固定是 `seq`。 | `maybe_fix_3d_position_ids()` 固定设置 `_ragged_idx=1`，不做其它布局兼容。 |
| `[4, batch, seq]` | `transformer_impl.py` padded 路径传入 Qwen3-VL wrapper。 | Qwen3-VL wrapper 丢掉 text 通道，得到 `[3, batch, seq]`。 |

## 规则

当前图片路线中，`position_ids` 的源头是：

```text
AgentLoopWorker._compute_position_ids()
```

它在 processor 还持有完整多模态输入时调用 HF Qwen3-VL 的 `get_rope_index()`。进入模型 forward 后，不能再无条件重算，因为 logprob / FSDP 路径里的 `input_ids`、`attention_mask`、`image_grid_thw` 可能已经被切片或重新 padded，不再是 processor 阶段的完整语义输入。

Qwen3-VL wrapper 只做边界归一化：

```python
assert position_ids.shape == [4, batch, seq]
position_ids = position_ids[1:]  # [text, t, h, w] -> [t, h, w]
```

也就是说：**多模态 RL 训练中，只允许一条数据路径；任何其它布局都直接报错退出。**

## 为什么这样做

- Qwen3-VL 的 HF 实现已经提供 `get_rope_index()`，它最清楚 `[t, h, w]` 该如何生成。
- 但 `get_rope_index()` 要求 `input_ids`、`attention_mask`、视觉 token 和 `image_grid_thw` 仍然彼此完整一致。
- verl 的 logprob / FSDP forward 边界可能只拿到 padded 或切片后的训练张量，因此这里重算会制造新的 shape mismatch。
- 所以协议应把 mRoPE 计算放在 processor/agent_loop 侧，Qwen3-VL wrapper 只负责把 verl 的 `[text, t, h, w]` 变成 HF 需要的 `[t, h, w]`。
- 当前 baseline 先牺牲一点显存和速度，强制 Qwen3-VL 走 padded 路径，优先验证训练闭环。
