import re
import time
import base64
from openai import OpenAI

# 1. 初始化客户端 (指向你启动的 vLLM 8001 端口)
client = OpenAI(
    api_key="EMPTY",
    base_url="http://localhost:8001/v1",
)

model_name = "Qwen/Qwen3-VL-8B-Instruct"
# model_name = "Qwen/Qwen3-VL-8B-Thinking"

# 辅助函数：将本地图片转换为 Base64 编码
def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

# 图片路径
image_paths = [
    "/home/charles/mycode/vlm/LEVIR-CD+/train/A/train_1.png",
    "/home/charles/mycode/vlm/LEVIR-CD+/train/B/train_1.png",
    "/home/charles/mycode/vlm/LEVIR-CD+/train/label/train_1.png"
]

prompt = ("""
你是一名遥感影像解译专家，负责 LEVIR-CD+ 建筑变化解译任务。

输入包括三张图像：前时相（T1）、后时相（T2）和建筑变化判定图。

规则：
1. 是否存在建筑变化以判定图为准；若不存在变化，仅输出“未发现建筑变化”。
2. 若存在建筑变化，仅输出一段遥感解译文本，不得包含推理或规则说明。

# 任务
请对比图片内容，按照以下要求直接描述内容：
1. 定位：识别变化区域。
2. 分类：分析变化类型（如：原本是植被/空地的区域新建了住宅；原本的小型建筑扩建为工厂）。
3. 空间关系：描述变化建筑与周围环境（如道路、绿地、原有建筑群）的方位关系。
4. 量化描述：图像是1024*1024，根据 0.5m/pixel 的分辨率，估算变化建筑的长宽尺寸或其与最近道路的距离。
注意：直接输出换算后的米（m）数结果，无需展示计算过程。

约束：
- 不得提及判定图外观；
- 不得使用开场白或结束语；
- 所有尺寸直接以米（m）给出。

""")
# prompt = ("""
# 你是一位精通高分辨率遥感影像解译的专家，擅长 LEVIR-CD+ 城市建筑变化检测分析。

# # 任务
# 请对比图片内容，按照以下要求直接描述内容：
# 1. 定位：识别变化区域。
# 2. 分类：分析变化类型（如：原本是植被/空地的区域新建了住宅；原本的小型建筑扩建为工厂）。
# 3. 空间关系：描述变化建筑与周围环境（如道路、绿地、原有建筑群）的方位关系。
# 4. 量化描述：图像是1024*1024，根据 0.5m/pixel 的分辨率，估算变化建筑的长宽尺寸或其与最近道路的距离。
# 注意：直接输出换算后的米（m）数结果，无需展示计算过程。

# 用一段简洁专业的语言进行描述
# """)


# 2. 准备消息体 (OpenAI 视觉格式)
content = []
for path in image_paths:
    base_4_image = encode_image(path)
    content.append({
        "type": "image_url",
        "image_url": {
            "url": f"data:image/png;base64,{base_4_image}"
        }
    })
content.append({"type": "text", "text": prompt})

messages = [{"role": "user", "content": content}]

# 3. 发起推理请求并统计性能
start_time = time.time()

response = client.chat.completions.create(
    model=model_name,
    messages=messages,
    max_tokens=1024,
    temperature=0.0  # 遥感任务通常建议低采样随机性
)

end_time = time.time()

# 4. 提取结果
raw = response.choices[0].message.content
# 提取 think 后面的“完整版最终答案”
# after_think = raw.split("</think>")[-1].strip()
# vLLM 会在 usage 字段中返回精确的 token 统计
new_tokens = response.usage.completion_tokens
elapsed = end_time - start_time
tokens_per_second = new_tokens / elapsed

# 5. 打印
print("模型输出：")
print(raw)
# print(after_think)

print("\n性能统计 (含网络传输与 Prefill):")
print(f"生成 token 数: {new_tokens}")
print(f"总耗时: {elapsed:.2f} 秒")
print(f"端到端速度: {tokens_per_second:.2f} tokens/s")

"""
# 调大 max-model-len 到 4096，同时稍微降低显存利用率到 0.8 以预留空间
CUDA_VISIBLE_DEVICES=1,2 \
vllm serve Qwen/Qwen3-VL-8B-Instruct \
  --trust-remote-code \
  --dtype bfloat16 \
  --tensor-parallel-size 2 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.8 \
  --port 8001


CUDA_VISIBLE_DEVICES=1,2 \
vllm serve Qwen/Qwen3-VL-8B-Thinking \
  --trust-remote-code \
  --dtype bfloat16 \
  --tensor-parallel-size 2 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.8 \
  --port 8001
"""

"""
docker run -d \
  -p 3000:8080 \
  --gpus all \
  --add-host=host.docker.internal:host-gateway \
  -v open-webui:/app/backend/data \
  --name open-webui \
  --restart always \
  ghcr.io/open-webui/open-webui:cuda

bupt@bupt.com
123456
"""