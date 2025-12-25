import time
from modelscope import Qwen3VLForConditionalGeneration, AutoProcessor
import torch

# # default: Load the model on the available device(s)
# model = Qwen3VLForConditionalGeneration.from_pretrained(
#     "Qwen/Qwen3-VL-32B-Thinking", dtype="auto", device_map="auto"
# )
model_name= "Qwen/Qwen3-VL-4B-Instruct"
# model_name = "Qwen/Qwen3-VL-8B-Thinking"
# We recommend enabling flash_attention_2 for better acceleration and memory saving, especially in multi-image and video scenarios.
model = Qwen3VLForConditionalGeneration.from_pretrained(
    model_name,
    dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
    device_map='auto'
)

processor = AutoProcessor.from_pretrained(model_name)
prompt = (
"""
你是一位精通高分辨率遥感影像解译的专家，擅长 LEVIR-CD+ 城市建筑变化检测分析。

# 任务
请对比图片内容，按照以下要求直接描述内容：
1. 定位：识别变化区域。
2. 分类：分析变化类型（如：原本是植被/空地的区域新建了住宅；原本的小型建筑扩建为工厂）。
3. 空间关系：描述变化建筑与周围环境（如道路、绿地、原有建筑群）的方位关系。
4. 量化描述：图像是1024*1024，根据 0.5m/pixel 的分辨率，估算变化建筑的长宽尺寸或其与最近道路的距离。
注意：直接输出换算后的米（m）数结果，无需展示计算过程。

用一段简洁专业的语言进行描述
"""
)
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image","image": "/home/charles/mycode/vlm/LEVIR-CD+/train/A/train_1.png"},
            {"type": "image","image": "/home/charles/mycode/vlm/LEVIR-CD+/train/B/train_1.png"},
            # {"type": "image","image": "/home/charles/mycode/vlm/LEVIR-CD+/train/label/train_1.png"},
            {"type": "text", "text": prompt},
        ],
    }
]

# Preparation for inference
inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
)
inputs = inputs.to(model.device)

# Inference: Generation of the output
# ---------- 只统计 generate 阶段 ----------
torch.cuda.synchronize()
start = time.time()

with torch.no_grad():
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=512
    )

torch.cuda.synchronize()
end = time.time()

# ---------- 切掉 prompt，只保留新生成 ----------
generated_ids_trimmed = [
    out_ids[len(in_ids):]
    for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]

# ---------- 解码成文本 ----------
output_text = processor.batch_decode(
    generated_ids_trimmed,
    skip_special_tokens=True,
    clean_up_tokenization_spaces=False
)

# ---------- 统计 tokens/s ----------
new_tokens = sum(len(ids) for ids in generated_ids_trimmed)
elapsed = end - start
tokens_per_second = new_tokens / elapsed

# ---------- 打印 ----------
print("模型输出：")
print(output_text[0])  # 只打印第一条更直观

print("\n性能统计：")
print(f"生成 token 数: {new_tokens}")
print(f"耗时: {elapsed:.2f} 秒")
print(f"速度: {tokens_per_second:.2f} tokens/s")
