# The Reference is the released bfloat16 checkpoint

Damage is measured against the released Qwen2.5-0.5B-Instruct checkpoint. A 16-bit Unit is fp16 round-to-nearest of those weights, and the all-fp16 file's Damage is reported as the floor. Every value in that checkpoint is finite. The largest absolute value is 214, on `model.layers.8.self_attn.k_proj.bias`, which sits inside the fp16 range (up to 65504), so the cast cannot write an infinity.

## Considered options

- Use the fp16 file as the Reference, which would make the floor zero by construction and hide the cast.
