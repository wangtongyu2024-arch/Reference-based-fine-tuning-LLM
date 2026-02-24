"""
快速 LoRA 微调脚本
"""

import os
import json
import torch
from pathlib import Path

# 设置环境变量
CURRENT_DIR = Path(__file__).parent.resolve()
MODELS_DIR = CURRENT_DIR / "models"
os.environ['HF_HOME'] = str(MODELS_DIR)
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

print("=" * 60)
print("快速 LoRA 微调")
print("=" * 60)
print()

# 检查依赖
print("检查依赖...")
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForSeq2Seq
    from peft import LoraConfig, get_peft_model, TaskType
    from datasets import Dataset
    print("  ✓ 所有依赖已安装")
except ImportError as e:
    print(f"  ✗ 缺少依赖: {e}")
    print("  请运行: pip install peft transformers datasets")
    exit(1)

# 配置
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
TRAIN_DATA = "combined_train.jsonl"
OUTPUT_DIR = "fine_tuned_model"

print(f"\n模型: {MODEL_NAME}")
print(f"训练数据: {TRAIN_DATA}")
print(f"输出目录: {OUTPUT_DIR}")

# 检查训练数据
if not Path(TRAIN_DATA).exists():
    print(f"\n错误: 训练数据不存在: {TRAIN_DATA}")
    exit(1)

# 加载数据
print("\n加载训练数据...")
train_data = []
with open(TRAIN_DATA, 'r', encoding='utf-8') as f:
    for line in f:
        train_data.append(json.loads(line.strip()))

print(f"  ✓ 加载了 {len(train_data)} 条训练数据")

# 创建数据集
dataset = Dataset.from_list(train_data)

# 加载模型和 tokenizer
print("\n加载模型和 tokenizer...")
print("  这可能需要几分钟...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
    cache_dir=str(MODELS_DIR)
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    cache_dir=str(MODELS_DIR)
)

print(f"  ✓ 模型加载完成")
print(f"  ✓ 使用设备: {'CUDA' if torch.cuda.is_available() else 'CPU'}")

# 配置 LoRA
print("\n配置 LoRA...")
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    bias="none",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# 数据预处理
print("\n预处理数据...")

def preprocess_function(examples):
    messages = examples['messages']
    
    # 构建对话文本
    text = ""
    for msg in messages:
        role = msg['role']
        content = msg['content']
        if role == 'system':
            text += f"<|im_start|>system\n{content}<|im_end|>\n"
        elif role == 'user':
            text += f"<|im_start|>user\n{content}<|im_end|>\n"
        elif role == 'assistant':
            text += f"<|im_start|>assistant\n{content}<|im_end|>\n"
    
    # Tokenize
    model_inputs = tokenizer(
        text,
        max_length=1024,
        truncation=True,
        padding='max_length'
    )
    
    model_inputs['labels'] = model_inputs['input_ids'].copy()
    return model_inputs

tokenized_dataset = dataset.map(
    preprocess_function,
    remove_columns=dataset.column_names,
    desc="Tokenizing"
)

print(f"  ✓ 数据预处理完成")

# 训练参数
print("\n配置训练参数...")
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=5e-5,
    warmup_steps=5,
    logging_steps=1,
    save_steps=10,
    save_total_limit=1,
    fp16=torch.cuda.is_available(),
    report_to="none",
    remove_unused_columns=False,
)

# 数据整理器
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True,
    return_tensors="pt"
)

# 创建 Trainer
print("\n开始训练...")
print("=" * 60)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
)

# 开始训练
trainer.train()

# 保存模型
print("\n" + "=" * 60)
print("保存微调后的模型...")
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"✓ 模型已保存到: {OUTPUT_DIR}")
print("\n训练完成!")
print("\n使用方法:")
print(f"  python test_finetuned_model.py")
