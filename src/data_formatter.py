"""
数据格式化模块
将清洗后的文本转换为千问模型微调所需的格式
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class QwenDataFormatter:
    """千问模型数据格式化器"""
    
    def __init__(self, system_prompt: Optional[str] = None):
        """
        初始化格式化器
        
        Args:
            system_prompt: 系统提示词，用于所有对话
        """
        self.system_prompt = system_prompt or (
            "你是一个专业的学术助手，擅长分析和解释学术论文。"
            "你能够准确理解论文内容，回答关于论文的各种问题。"
        )
        
        # 预定义的问答模板
        self.qa_templates = {
            'summarize': [
                "请总结这篇论文的主要内容",
                "这篇论文的核心贡献是什么？",
                "请简要概括这篇论文",
            ],
            'methodology': [
                "论文使用了什么方法？",
                "请解释论文中的方法论",
                "这篇论文采用了哪些技术方法？",
            ],
            'results': [
                "论文的主要结果是什么？",
                "实验结果如何？",
                "论文得出了什么结论？",
            ],
            'contribution': [
                "这篇论文的创新点是什么？",
                "论文的主要贡献有哪些？",
                "这项工作有什么新颖之处？",
            ],
        }
    
    def to_chat_format(self, user_message: str, assistant_message: str,
                       include_system: bool = True) -> Dict:
        """
        转换为对话格式
        
        Args:
            user_message: 用户消息
            assistant_message: 助手回复
            include_system: 是否包含系统消息
            
        Returns:
            对话格式的字典
        """
        messages = []
        
        if include_system:
            messages.append({
                "role": "system",
                "content": self.system_prompt
            })
        
        messages.extend([
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": assistant_message}
        ])
        
        return {"messages": messages}
    
    def paper_to_training_data(self, paper_data: Dict) -> List[Dict]:
        """
        将单篇论文转换为多个训练样本
        
        Args:
            paper_data: 论文数据（包含清洗后的文本和结构）
            
        Returns:
            训练样本列表
        """
        training_samples = []
        
        # 获取论文信息
        title = paper_data.get('structure', {}).get('title', 'Unknown')
        abstract = paper_data.get('abstract_cleaned', '')
        sections = paper_data.get('sections_cleaned', {})
        full_text = paper_data.get('full_text_cleaned', '')
        
        # 1. 摘要生成样本
        if abstract and full_text:
            sample = self.to_chat_format(
                user_message=f"请为以下论文生成摘要：\n\n{full_text[:2000]}",
                assistant_message=abstract[:1000]
            )
            training_samples.append(sample)
        
        # 2. 方法解释样本
        if 'methodology' in sections:
            sample = self.to_chat_format(
                user_message="请解释这篇论文的方法部分",
                assistant_message=sections['methodology'][:1500]
            )
            training_samples.append(sample)
        
        # 3. 结果总结样本
        if 'results' in sections:
            sample = self.to_chat_format(
                user_message="这篇论文的实验结果是什么？",
                assistant_message=sections['results'][:1500]
            )
            training_samples.append(sample)
        
        # 4. 全文总结样本
        if full_text:
            # 生成简化的总结作为目标
            summary = self._generate_summary(full_text)
            sample = self.to_chat_format(
                user_message=f"请总结这篇论文：\n\n{full_text[:3000]}",
                assistant_message=summary
            )
            training_samples.append(sample)
        
        # 5. 章节问答样本
        for section_name, section_text in sections.items():
            if len(section_text) > 200:
                questions = self._generate_section_questions(section_name)
                for question in questions[:2]:  # 每个章节最多2个问题
                    sample = self.to_chat_format(
                        user_message=question,
                        assistant_message=section_text[:1200]
                    )
                    training_samples.append(sample)
        
        return training_samples
    
    def _generate_summary(self, text: str, max_length: int = 500) -> str:
        """生成文本摘要（简化版）"""
        # 取开头、中间和结尾的关键句子
        sentences = text.split('.')
        if len(sentences) < 3:
            return text[:max_length]
        
        key_sentences = [
            sentences[0],
            sentences[len(sentences)//2],
            sentences[-2] if sentences[-1].strip() else sentences[-1]
        ]
        
        summary = '. '.join(s.strip() for s in key_sentences if s.strip())
        return summary[:max_length]
    
    def _generate_section_questions(self, section_name: str) -> List[str]:
        """根据章节名生成问题"""
        question_map = {
            'abstract': ["这篇论文的摘要是什么？", "请提供论文的摘要"],
            'introduction': ["论文的研究背景是什么？", "请介绍这篇论文的引言部分"],
            'related_work': ["相关工作有哪些？", "论文中提到了哪些相关研究？"],
            'methodology': ["论文使用了什么方法？", "请解释论文的方法论"],
            'experiments': ["实验是如何设计的？", "请描述实验设置"],
            'results': ["实验结果如何？", "论文的主要发现是什么？"],
            'discussion': ["作者如何讨论这些结果？", "论文的讨论部分说了什么？"],
            'conclusion': ["论文的结论是什么？", "总结一下论文的结论"],
        }
        
        return question_map.get(section_name, [f"请解释{section_name}部分"])
    
    def batch_convert(self, papers_data: List[Dict], 
                      output_file: Optional[str] = None) -> List[Dict]:
        """
        批量转换论文数据
        
        Args:
            papers_data: 多篇论文的数据列表
            output_file: 输出文件路径（JSONL格式）
            
        Returns:
            所有训练样本的列表
        """
        all_samples = []
        
        for paper in papers_data:
            try:
                samples = self.paper_to_training_data(paper)
                all_samples.extend(samples)
                logger.info(f"论文 '{paper.get('filename', 'Unknown')}' 生成了 {len(samples)} 个训练样本")
            except Exception as e:
                logger.error(f"处理论文失败: {str(e)}")
        
        # 保存到文件
        if output_file:
            self.save_to_jsonl(all_samples, output_file)
        
        return all_samples
    
    def save_to_jsonl(self, data: List[Dict], output_file: str):
        """
        保存为JSONL格式
        
        Args:
            data: 数据列表
            output_file: 输出文件路径
        """
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        
        logger.info(f"已保存 {len(data)} 条数据到 {output_file}")
    
    def split_dataset(self, data: List[Dict], train_ratio: float = 0.8,
                     val_ratio: float = 0.1, test_ratio: float = 0.1,
                     output_dir: str = "./dataset") -> Dict[str, str]:
        """
        将数据集分割为训练集、验证集和测试集
        
        Args:
            data: 完整数据集
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
            output_dir: 输出目录
            
        Returns:
            各集合文件路径的字典
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
        
        # 随机打乱
        random.shuffle(data)
        
        # 计算分割点
        total = len(data)
        train_end = int(total * train_ratio)
        val_end = train_end + int(total * val_ratio)
        
        # 分割数据
        train_data = data[:train_end]
        val_data = data[train_end:val_end]
        test_data = data[val_end:]
        
        # 保存
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        files = {}
        splits = {
            'train': train_data,
            'val': val_data,
            'test': test_data
        }
        
        for split_name, split_data in splits.items():
            file_path = output_path / f"{split_name}.jsonl"
            self.save_to_jsonl(split_data, str(file_path))
            files[split_name] = str(file_path)
        
        return files


class DataAugmenter:
    """数据增强器"""
    
    def __init__(self):
        self.paraphrase_templates = [
            "请用简单的话解释：{content}",
            "你能详细说明一下吗：{content}",
            "关于这一点，你能说得更详细些吗：{content}",
        ]
    
    def augment_qa_pair(self, question: str, answer: str) -> List[Tuple[str, str]]:
        """
        对问答对进行数据增强
        
        Args:
            question: 原问题
            answer: 原答案
            
        Returns:
            增强后的问答对列表
        """
        augmented = [(question, answer)]
        
        # 生成不同表述的问题
        for template in self.paraphrase_templates[:2]:
            new_question = template.format(content=question)
            augmented.append((new_question, answer))
        
        return augmented


if __name__ == "__main__":
    print("数据格式化模块已加载")
