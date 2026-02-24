"""
千问(Qwen)模型本地部署模块
支持模型加载、推理和微调
"""

import os
import torch
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from datasets import Dataset
import json
from pathlib import Path
from typing import List, Dict, Optional, Union, Generator
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 设置模型缓存目录为当前文件夹下的 models 目录
CURRENT_DIR = Path(__file__).parent.resolve()
MODELS_DIR = CURRENT_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)
os.environ['HF_HOME'] = str(MODELS_DIR)
os.environ['TRANSFORMERS_CACHE'] = str(MODELS_DIR)


class QwenModel:
    """千问模型封装类"""
    
    # 推荐的模型名称
    AVAILABLE_MODELS = {
        'qwen2-0.5b': 'Qwen/Qwen2-0.5B-Instruct',
        'qwen2-1.5b': 'Qwen/Qwen2-1.5B-Instruct',
        'qwen2-7b': 'Qwen/Qwen2-7B-Instruct',
        'qwen2.5-0.5b': 'Qwen/Qwen2.5-0.5B-Instruct',
        'qwen2.5-1.5b': 'Qwen/Qwen2.5-1.5B-Instruct',
        'qwen2.5-3b': 'Qwen/Qwen2.5-3B-Instruct',
        'qwen2.5-7b': 'Qwen/Qwen2.5-7B-Instruct',
    }
    
    def __init__(
        self,
        model_name: str = 'Qwen/Qwen2.5-0.5B-Instruct',
        device: Optional[str] = None,
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
    ):
        """
        初始化千问模型
        
        Args:
            model_name: 模型名称或路径
            device: 运行设备 ('cuda', 'cpu', 或 None自动选择)
            load_in_8bit: 是否使用8bit量化加载（节省显存）
            load_in_4bit: 是否使用4bit量化加载（更省显存）
        """
        self.model_name = model_name
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        logger.info(f"正在加载模型: {model_name}")
        logger.info(f"使用设备: {self.device}")
        
        # 加载tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            padding_side='left'
        )
        
        # 设置pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 加载模型
        load_kwargs = {
            'trust_remote_code': True,
            'torch_dtype': torch.float16 if self.device == 'cuda' else torch.float32,
        }
        
        if load_in_8bit:
            load_kwargs['load_in_8bit'] = True
            load_kwargs['device_map'] = 'auto'
        elif load_in_4bit:
            load_kwargs['load_in_4bit'] = True
            load_kwargs['device_map'] = 'auto'
        else:
            load_kwargs['device_map'] = 'auto' if self.device == 'cuda' else None
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **load_kwargs
        )
        
        if not (load_in_8bit or load_in_4bit):
            self.model = self.model.to(self.device)
        
        self.model.eval()
        
        logger.info("模型加载完成")
        
        # 用于存储对话历史
        self.chat_history = []
    
    def chat(
        self,
        message: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stream: bool = False,
    ) -> Union[str, Generator[str, None, None]]:
        """
        单轮对话
        
        Args:
            message: 用户输入消息
            system_prompt: 系统提示词
            max_new_tokens: 最大生成token数
            temperature: 采样温度
            top_p: nucleus采样参数
            stream: 是否流式输出
            
        Returns:
            模型回复文本
        """
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": message})
        
        return self.chat_with_history(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            stream=stream
        )
    
    def chat_with_history(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stream: bool = False,
    ) -> Union[str, Generator[str, None, None]]:
        """
        带历史记录的多轮对话
        
        Args:
            messages: 消息列表，格式为 [{"role": "user", "content": "..."}, ...]
            max_new_tokens: 最大生成token数
            temperature: 采样温度
            top_p: nucleus采样参数
            stream: 是否流式输出
            
        Returns:
            模型回复文本
        """
        # 应用对话模板
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # 编码输入
        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=2048
        ).to(self.device)
        
        # 生成参数
        gen_kwargs = {
            'max_new_tokens': max_new_tokens,
            'temperature': temperature,
            'top_p': top_p,
            'do_sample': temperature > 0,
            'pad_token_id': self.tokenizer.pad_token_id,
            'eos_token_id': self.tokenizer.eos_token_id,
        }
        
        if stream:
            return self._stream_generate(inputs, gen_kwargs)
        else:
            with torch.no_grad():
                outputs = self.model.generate(**inputs, **gen_kwargs)
            
            # 解码输出
            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            )
            
            return response.strip()
    
    def _stream_generate(
        self,
        inputs,
        gen_kwargs
    ) -> Generator[str, None, None]:
        """流式生成"""
        from transformers import TextIteratorStreamer
        from threading import Thread
        
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_special_tokens=True,
            skip_prompt=True
        )
        
        gen_kwargs['streamer'] = streamer
        
        # 在新线程中生成
        thread = Thread(target=self.model.generate, kwargs={
            **inputs,
            **gen_kwargs
        })
        thread.start()
        
        generated_text = ""
        for text in streamer:
            generated_text += text
            yield text
        
        thread.join()
    
    def add_to_history(self, role: str, content: str):
        """添加消息到历史记录"""
        self.chat_history.append({"role": role, "content": content})
    
    def clear_history(self):
        """清空对话历史"""
        self.chat_history = []
    
    def get_history(self) -> List[Dict[str, str]]:
        """获取对话历史"""
        return self.chat_history.copy()
    
    def analyze_paper(self, paper_text: str, question: str) -> str:
        """
        分析论文并回答问题
        
        Args:
            paper_text: 论文文本内容
            question: 关于论文的问题
            
        Returns:
            模型回答
        """
        system_prompt = (
            "你是一个专业的学术助手，擅长分析和解释学术论文。"
            "请基于提供的论文内容回答问题。"
        )
        
        # 截断论文文本以适应模型上下文
        max_paper_length = 1500
        if len(paper_text) > max_paper_length:
            paper_text = paper_text[:max_paper_length] + "..."
        
        message = f"论文内容:\n{paper_text}\n\n问题: {question}"
        
        return self.chat(message, system_prompt=system_prompt)
    
    def summarize_paper(self, paper_text: str, max_length: int = 300) -> str:
        """
        总结论文
        
        Args:
            paper_text: 论文文本
            max_length: 总结的最大长度
            
        Returns:
            论文总结
        """
        system_prompt = "你是一个专业的学术助手，擅长总结学术论文。"
        
        # 截断文本
        truncated_text = paper_text[:2000] if len(paper_text) > 2000 else paper_text
        
        message = f"请总结以下论文的主要内容（{max_length}字以内）:\n\n{truncated_text}"
        
        return self.chat(message, system_prompt=system_prompt, max_new_tokens=max_length)


class QwenFineTuner:
    """千问模型微调器"""
    
    def __init__(
        self,
        model_name: str = 'Qwen/Qwen2.5-0.5B-Instruct',
        output_dir: str = './qwen_finetuned',
    ):
        """
        初始化微调器
        
        Args:
            model_name: 基础模型名称
            output_dir: 输出目录
        """
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 加载模型和tokenizer
        logger.info(f"加载基础模型: {model_name}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            padding_side='right'
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map='auto'
        )
        
        # 默认LoRA配置
        self.lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=16,  # LoRA秩
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=[
                'q_proj', 'k_proj', 'v_proj', 'o_proj',
                'gate_proj', 'up_proj', 'down_proj'
            ]
        )
    
    def setup_lora(self, **kwargs):
        """
        配置LoRA参数
        
        Args:
            **kwargs: LoRA配置参数
        """
        config_dict = {
            'task_type': TaskType.CAUSAL_LM,
            'r': 16,
            'lora_alpha': 32,
            'lora_dropout': 0.1,
            'target_modules': [
                'q_proj', 'k_proj', 'v_proj', 'o_proj',
                'gate_proj', 'up_proj', 'down_proj'
            ]
        }
        config_dict.update(kwargs)
        self.lora_config = LoraConfig(**config_dict)
    
    def prepare_dataset(
        self,
        data_file: str,
        max_length: int = 1024
    ) -> Dataset:
        """
        准备训练数据集
        
        Args:
            data_file: JSONL格式的训练数据文件
            max_length: 最大序列长度
            
        Returns:
            处理后的数据集
        """
        logger.info(f"加载数据集: {data_file}")
        
        # 读取JSONL文件
        data = []
        with open(data_file, 'r', encoding='utf-8') as f:
            for line in f:
                data.append(json.loads(line.strip()))
        
        logger.info(f"共 {len(data)} 条训练数据")
        
        def preprocess_function(examples):
            """预处理函数"""
            messages = examples['messages']
            
            # 应用对话模板
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )
            
            # 编码
            model_inputs = self.tokenizer(
                text,
                max_length=max_length,
                truncation=True,
                padding='max_length'
            )
            
            # 设置labels（用于计算loss）
            model_inputs['labels'] = model_inputs['input_ids'].copy()
            
            return model_inputs
        
        # 创建数据集
        dataset = Dataset.from_list(data)
        dataset = dataset.map(
            preprocess_function,
            remove_columns=dataset.column_names,
            batched=False
        )
        
        return dataset
    
    def train(
        self,
        train_file: str,
        val_file: Optional[str] = None,
        num_epochs: int = 3,
        batch_size: int = 4,
        learning_rate: float = 2e-4,
        use_lora: bool = True,
    ):
        """
        训练模型
        
        Args:
            train_file: 训练数据文件路径（JSONL格式）
            val_file: 验证数据文件路径（可选）
            num_epochs: 训练轮数
            batch_size: 批次大小
            learning_rate: 学习率
            use_lora: 是否使用LoRA微调
        """
        # 应用LoRA
        if use_lora:
            logger.info("应用LoRA配置...")
            self.model = get_peft_model(self.model, self.lora_config)
            self.model.print_trainable_parameters()
        
        # 准备数据集
        train_dataset = self.prepare_dataset(train_file)
        
        eval_dataset = None
        if val_file:
            eval_dataset = self.prepare_dataset(val_file)
        
        # 训练参数
        training_args = TrainingArguments(
            output_dir=str(self.output_dir),
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=4,
            learning_rate=learning_rate,
            weight_decay=0.01,
            warmup_ratio=0.1,
            logging_steps=10,
            save_strategy='epoch',
            evaluation_strategy='epoch' if eval_dataset else 'no',
            load_best_model_at_end=True if eval_dataset else False,
            fp16=torch.cuda.is_available(),
            report_to='none',
        )
        
        # 数据整理器
        data_collator = DataCollatorForSeq2Seq(
            tokenizer=self.tokenizer,
            model=self.model,
            padding=True
        )
        
        # 创建Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
        )
        
        # 开始训练
        logger.info("开始训练...")
        trainer.train()
        
        # 保存模型
        logger.info(f"保存模型到: {self.output_dir}")
        trainer.save_model()
        self.tokenizer.save_pretrained(self.output_dir)
        
        logger.info("训练完成!")
    
    def merge_and_save(self, output_path: str):
        """
        合并LoRA权重并保存完整模型
        
        Args:
            output_path: 输出路径
        """
        logger.info("合并LoRA权重...")
        
        # 加载基础模型
        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map='auto'
        )
        
        # 加载并合并LoRA权重
        model = PeftModel.from_pretrained(base_model, self.output_dir)
        model = model.merge_and_unload()
        
        # 保存合并后的模型
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        model.save_pretrained(output_path)
        self.tokenizer.save_pretrained(output_path)
        
        logger.info(f"合并后的模型已保存到: {output_path}")


def load_finetuned_model(model_path: str, **kwargs) -> QwenModel:
    """
    加载微调后的模型
    
    Args:
        model_path: 模型路径
        **kwargs: 其他参数
        
    Returns:
        QwenModel实例
    """
    return QwenModel(model_name=model_path, **kwargs)


if __name__ == "__main__":
    # 示例：加载模型并进行对话
    print("千问模型部署模块")
    print("=" * 50)
    print("\n可用模型:")
    for key, name in QwenModel.AVAILABLE_MODELS.items():
        print(f"  {key}: {name}")
    
    print("\n示例代码:")
    print("-" * 50)
    print("""
# 加载模型
model = QwenModel('qwen2.5-0.5b')

# 单轮对话
response = model.chat("你好，请介绍一下自己")
print(response)

# 分析论文
paper_text = "论文内容..."
answer = model.analyze_paper(paper_text, "这篇论文的主要贡献是什么？")
print(answer)

# 总结论文
summary = model.summarize_paper(paper_text)
print(summary)
    """)
