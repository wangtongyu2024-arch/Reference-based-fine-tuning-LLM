"""
文本清洗模块
处理PDF提取后的文本清洗和规范化
"""

import re
import unicodedata
from typing import List, Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class TextCleaner:
    """文本清洗器"""
    
    def __init__(self):
        # 常见噪声模式
        self.noise_patterns = [
            (r'\n\s*\d+\s*\n', '\n'),  # 页码
            (r'\n\s*Figure \d+.*?(?=\n)', ''),  # 图注
            (r'\n\s*Table \d+.*?(?=\n)', ''),  # 表注
            (r'\n\s*\[?\d+\]?\s*\n', '\n'),  # 引用标记
            (r'https?://\S+', ''),  # URL
            (r'\S+@\S+\.\S+', ''),  # 邮箱
        ]
        
        # 参考文献分隔模式
        self.ref_patterns = [
            r'References',
            r'Bibliography',
            r'参考文献',
            r'\[1\]',
        ]
    
    def clean(self, text: str, remove_references: bool = True, 
              remove_figures_tables: bool = True) -> str:
        """
        清洗文本
        
        Args:
            text: 原始文本
            remove_references: 是否去除参考文献部分
            remove_figures_tables: 是否去除图表说明
            
        Returns:
            清洗后的文本
        """
        if not text:
            return ""
        
        # 标准化Unicode字符
        text = self._normalize_unicode(text)
        
        # 去除参考文献部分
        if remove_references:
            text = self._remove_references(text)
        
        # 应用噪声清理模式
        for pattern, replacement in self.noise_patterns:
            if not remove_figures_tables and ('Figure' in pattern or 'Table' in pattern):
                continue
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        # 清理多余空白
        text = self._clean_whitespace(text)
        
        # 修复常见OCR错误
        text = self._fix_ocr_errors(text)
        
        return text.strip()
    
    def _normalize_unicode(self, text: str) -> str:
        """标准化Unicode字符"""
        # NFC规范化
        text = unicodedata.normalize('NFC', text)
        # 替换特殊空格为普通空格
        text = re.sub(r'[\u00A0\u2000-\u200F]', ' ', text)
        return text
    
    def _remove_references(self, text: str) -> str:
        """去除参考文献部分"""
        for pattern in self.ref_patterns:
            # 尝试匹配参考文献部分
            match = re.search(
                f'(?:^|\n)\s*{pattern}\s*(?:\n|$)(.+?)(?=\n\s*(?:Appendix|Acknowledgments|致谢|$))',
                text,
                re.DOTALL | re.IGNORECASE
            )
            if match:
                # 保留参考文献部分之前的内容
                text = text[:match.start()]
                break
        return text
    
    def _clean_whitespace(self, text: str) -> str:
        """清理空白字符"""
        # 合并多个空格
        text = re.sub(r' +', ' ', text)
        # 合并多个换行
        text = re.sub(r'\n+', '\n', text)
        # 去除行首行尾空白
        lines = [line.strip() for line in text.split('\n')]
        return '\n'.join(line for line in lines if line)
    
    def _fix_ocr_errors(self, text: str) -> str:
        """修复常见OCR错误"""
        # 常见替换错误
        ocr_fixes = [
            (r'ﬁ', 'fi'),  # fi连字
            (r'ﬂ', 'fl'),  # fl连字
            (r'—', '-'),   # 长破折号
            (r'"', '"'),   # 智能引号
            (r'"', '"'),
            (r''', "'"),
            (r''', "'"),
        ]
        
        for wrong, right in ocr_fixes:
            text = text.replace(wrong, right)
        
        return text
    
    def segment_by_paragraph(self, text: str, min_length: int = 50) -> List[str]:
        """
        将文本分割成段落
        
        Args:
            text: 输入文本
            min_length: 最小段落长度
            
        Returns:
            段落列表
        """
        # 按空行分割
        paragraphs = re.split(r'\n\s*\n', text)
        
        # 过滤和清理
        result = []
        for para in paragraphs:
            para = para.strip()
            if len(para) >= min_length:
                result.append(para)
        
        return result
    
    def extract_sentences(self, text: str) -> List[str]:
        """
        提取句子
        
        Args:
            text: 输入文本
            
        Returns:
            句子列表
        """
        # 简单的句子分割（考虑常见缩写）
        sentence_pattern = r'(?<=[.!?])\s+(?=[A-Z])'
        sentences = re.split(sentence_pattern, text)
        
        return [s.strip() for s in sentences if s.strip()]
    
    def clean_academic_paper(self, paper_data: Dict) -> Dict:
        """
        清洗学术论文数据
        
        Args:
            paper_data: 从PDF提取的原始数据
            
        Returns:
            清洗后的数据
        """
        cleaned = paper_data.copy()
        
        # 清洗全文
        if 'full_text' in paper_data:
            cleaned['full_text_cleaned'] = self.clean(paper_data['full_text'])
        
        # 清洗各章节
        if 'academic_sections' in paper_data:
            cleaned['sections_cleaned'] = {}
            for section_name, section_text in paper_data['academic_sections'].items():
                cleaned['sections_cleaned'][section_name] = self.clean(section_text)
        
        # 清洗摘要
        if 'structure' in paper_data and paper_data['structure'].get('abstract'):
            cleaned['abstract_cleaned'] = self.clean(paper_data['structure']['abstract'])
        
        return cleaned


class TextNormalizer:
    """文本规范化器"""
    
    def __init__(self):
        pass
    
    def normalize_for_training(self, text: str, max_length: int = 2048) -> str:
        """
        将文本规范化为适合模型训练的格式
        
        Args:
            text: 输入文本
            max_length: 最大长度
            
        Returns:
            规范化后的文本
        """
        # 截断到最大长度
        if len(text) > max_length:
            text = text[:max_length]
        
        return text.strip()
    
    def create_training_pairs(self, text: str, chunk_size: int = 512, 
                             overlap: int = 128) -> List[str]:
        """
        将长文本分割成训练用的文本块
        
        Args:
            text: 长文本
            chunk_size: 每个块的大小
            overlap: 重叠大小
            
        Returns:
            文本块列表
        """
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            
            # 尝试在句子边界处截断
            if end < len(text):
                last_period = chunk.rfind('.')
                if last_period > chunk_size * 0.5:
                    chunk = chunk[:last_period + 1]
                    end = start + last_period + 1
            
            chunks.append(chunk.strip())
            start = end - overlap
        
        return chunks


if __name__ == "__main__":
    print("文本清洗模块已加载")
