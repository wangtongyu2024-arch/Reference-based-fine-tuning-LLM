"""
配置文件
包含所有可配置的参数
"""

from typing import Dict, List


class Config:
    """配置类"""
    
    # PDF提取配置
    PDF_CONFIG = {
        'preserve_layout': True,  # 是否保留布局信息
        'extract_images': False,  # 是否提取图片
        'extract_tables': False,  # 是否提取表格
    }
    
    # 文本清洗配置
    CLEANING_CONFIG = {
        'remove_references': True,      # 去除参考文献
        'remove_figures_tables': True,  # 去除图表说明
        'fix_ocr_errors': True,         # 修复OCR错误
        'min_paragraph_length': 50,     # 最小段落长度
    }
    
    # 数据格式化配置
    FORMATTING_CONFIG = {
        'max_sequence_length': 2048,    # 最大序列长度
        'chunk_size': 512,              # 文本块大小
        'chunk_overlap': 128,           # 文本块重叠大小
        'system_prompt': (
            "你是一个专业的学术助手，擅长分析和解释学术论文。"
            "你能够准确理解论文内容，回答关于论文的各种问题。"
        ),
    }
    
    # 数据集分割配置
    SPLIT_CONFIG = {
        'train_ratio': 0.8,     # 训练集比例
        'val_ratio': 0.1,       # 验证集比例
        'test_ratio': 0.1,      # 测试集比例
        'random_seed': 42,      # 随机种子
    }
    
    # 输出配置
    OUTPUT_CONFIG = {
        'output_dir': './output',           # 输出目录
        'save_intermediate': True,          # 保存中间结果
        'format': 'jsonl',                  # 输出格式
    }
    
    # 学术论文章节关键词（用于识别）
    ACADEMIC_SECTIONS = {
        'abstract': ['abstract', '摘要'],
        'introduction': ['introduction', '引言', '1. ', 'i. '],
        'related_work': ['related work', '相关工作', 'literature review', '文献综述'],
        'methodology': ['methodology', 'methods', '方法', 'method'],
        'experiments': ['experiments', 'experimental', '实验'],
        'results': ['results', '结果'],
        'discussion': ['discussion', '讨论'],
        'conclusion': ['conclusion', 'conclusions', '结论'],
        'references': ['references', 'bibliography', '参考文献'],
    }
    
    # 噪声模式（正则表达式）
    NOISE_PATTERNS = [
        (r'\n\s*\d+\s*\n', '\n'),           # 页码
        (r'\n\s*Figure \d+.*?(?=\n)', ''),   # 图注
        (r'\n\s*Table \d+.*?(?=\n)', ''),   # 表注
        (r'https?://\S+', ''),                  # URL
        (r'\S+@\S+\.\S+', ''),               # 邮箱
    ]


def get_config() -> Dict:
    """获取完整配置"""
    return {
        'pdf': Config.PDF_CONFIG,
        'cleaning': Config.CLEANING_CONFIG,
        'formatting': Config.FORMATTING_CONFIG,
        'split': Config.SPLIT_CONFIG,
        'output': Config.OUTPUT_CONFIG,
        'sections': Config.ACADEMIC_SECTIONS,
        'noise_patterns': Config.NOISE_PATTERNS,
    }


if __name__ == "__main__":
    import json
    config = get_config()
    print(json.dumps(config, indent=2, ensure_ascii=False))
