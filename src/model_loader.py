"""
模型加载工具 - 简化版
方便在其他项目中使用微调后的模型
"""

import os
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 设置环境变量
CURRENT_DIR = Path(__file__).parent.resolve()
MODELS_DIR = CURRENT_DIR / "models"
os.environ['HF_HOME'] = str(MODELS_DIR)
os.environ['TOKENIZERS_PARALLELISM'] = 'false'


def load_finetuned_model(
    base_model_name="Qwen/Qwen2.5-0.5B-Instruct",
    lora_path="fine_tuned_model",
    device=None
):
    """
    加载微调后的模型
    
    参数:
        base_model_name: 基础模型名称
        lora_path: LoRA模型路径
        device: 运行设备 ('cuda' 或 'cpu')，None表示自动选择
    
    返回:
        model: 加载好的模型
        tokenizer: 分词器
    """
    
    print("=" * 60)
    print("加载微调后的模型")
    print("=" * 60)
    
    # 自动选择设备
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"基础模型: {base_model_name}")
    print(f"LoRA路径: {lora_path}")
    print(f"使用设备: {device}")
    print()
    
    # 检查LoRA模型是否存在
    if not Path(lora_path).exists():
        raise FileNotFoundError(f"微调模型不存在: {lora_path}")
    
    # 加载tokenizer
    print("加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_name,
        trust_remote_code=True,
        cache_dir=str(MODELS_DIR)
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("✓ tokenizer 加载完成")
    
    # 加载基础模型
    print("\n加载基础模型...")
    print("  这可能需要几分钟...")
    
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        trust_remote_code=True,
        torch_dtype=torch.float16 if device == 'cuda' else torch.float32,
        cache_dir=str(MODELS_DIR)
    )
    print("✓ 基础模型加载完成")
    
    # 加载LoRA适配器
    print("\n加载 LoRA 适配器...")
    model = PeftModel.from_pretrained(model, lora_path)
    
    # 合并权重（可选，合并后推理更快）
    print("合并 LoRA 权重...")
    model = model.merge_and_unload()
    
    # 设置设备
    model = model.to(device)
    model.eval()
    
    print("✓ 模型加载完成！")
    print("=" * 60)
    
    return model, tokenizer


def chat_with_model(
    model,
    tokenizer,
    question,
    system_prompt="你是一个专业的学术助手，擅长分析和解释学术论文。",
    max_new_tokens=512,
    temperature=0.7,
    device='cuda'
):
    """
    与模型对话
    
    参数:
        model: 加载好的模型
        tokenizer: 分词器
        question: 用户问题
        system_prompt: 系统提示词
        max_new_tokens: 最大生成token数
        temperature: 采样温度
        device: 运行设备
    
    返回:
        response: 模型回复
    """
    
    # 准备输入
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question}
    ]
    
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    inputs = tokenizer(text, return_tensors="pt").to(device)
    
    # 生成回复
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.9
        )
    
    response = tokenizer.decode(
        outputs[0][inputs['input_ids'].shape[1]:],
        skip_special_tokens=True
    )
    
    return response.strip()


# 使用示例
if __name__ == "__main__":
    # 加载模型
    model, tokenizer = load_finetuned_model()
    
    # 测试对话
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("\n开始对话（输入 'exit' 退出）\n")
    
    while True:
        user_input = input("你: ").strip()
        
        if user_input.lower() in ['exit', 'quit', '退出']:
            print("再见！")
            break
        
        print("助手: ", end="", flush=True)
        response = chat_with_model(model, tokenizer, user_input, device=device)
        print(response)
        print()
