"""
PDF文本提取模块
支持多种PDF解析方式
"""

import fitz  # PyMuPDF
import re
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class PDFExtractor:
    """PDF文本提取器"""
    
    def __init__(self):
        self.stats = {
            'processed': 0,
            'failed': 0,
            'total_pages': 0
        }
    
    def extract_text(self, pdf_path: str | Path, preserve_layout: bool = True) -> Dict:
        """
        从PDF提取文本和元数据
        
        Args:
            pdf_path: PDF文件路径
            preserve_layout: 是否保留布局信息
            
        Returns:
            包含文本、元数据和结构信息的字典
        """
        pdf_path = Path(pdf_path)
        
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF文件不存在: {pdf_path}")
        
        try:
            doc = fitz.open(pdf_path)
            
            # 提取元数据
            metadata = self._extract_metadata(doc)
            
            # 提取文本（按页）
            pages_content = []
            full_text = ""
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # 提取页面文本
                if preserve_layout:
                    text = page.get_text("dict")  # 保留布局
                else:
                    text = page.get_text("text")  # 纯文本
                
                page_info = {
                    'page_num': page_num + 1,
                    'text': text if isinstance(text, str) else self._dict_to_text(text),
                    'char_count': len(text) if isinstance(text, str) else 0
                }
                pages_content.append(page_info)
                full_text += page_info['text'] + "\n"
            
            # 提取结构信息（标题、段落等）
            structure = self._extract_structure(full_text)
            
            doc.close()
            
            self.stats['processed'] += 1
            self.stats['total_pages'] += len(pages_content)
            
            return {
                'filename': pdf_path.name,
                'filepath': str(pdf_path),
                'metadata': metadata,
                'pages': pages_content,
                'full_text': full_text,
                'structure': structure,
                'page_count': len(pages_content)
            }
            
        except Exception as e:
            self.stats['failed'] += 1
            logger.error(f"处理PDF失败 {pdf_path}: {str(e)}")
            raise
    
    def _extract_metadata(self, doc: fitz.Document) -> Dict:
        """提取PDF元数据"""
        meta = doc.metadata
        return {
            'title': meta.get('title', ''),
            'author': meta.get('author', ''),
            'subject': meta.get('subject', ''),
            'creator': meta.get('creator', ''),
            'producer': meta.get('producer', ''),
            'creation_date': meta.get('creationDate', ''),
            'modification_date': meta.get('modDate', ''),
            'page_count': len(doc)
        }
    
    def _dict_to_text(self, text_dict: Dict) -> str:
        """将dict格式的文本转换为纯文本"""
        texts = []
        if 'blocks' in text_dict:
            for block in text_dict['blocks']:
                if 'lines' in block:
                    for line in block['lines']:
                        if 'spans' in line:
                            line_text = ''.join(span.get('text', '') for span in line['spans'])
                            texts.append(line_text)
        return '\n'.join(texts)
    
    def _extract_structure(self, text: str) -> Dict:
        """提取文档结构（标题、章节等）"""
        structure = {
            'title': None,
            'sections': [],
            'abstract': None,
            'keywords': []
        }
        
        lines = text.split('\n')
        
        # 尝试提取标题（通常是前几行）
        for line in lines[:10]:
            line = line.strip()
            if line and len(line) > 20 and len(line) < 200:
                structure['title'] = line
                break
        
        # 识别章节标题（匹配 "1. Introduction" 或 "1 Introduction" 模式）
        section_pattern = re.compile(r'^(?:\d+\.?\s+)?([A-Z][A-Za-z\s\-]{2,50})$')
        
        for i, line in enumerate(lines):
            match = section_pattern.match(line.strip())
            if match:
                structure['sections'].append({
                    'title': match.group(1),
                    'line_num': i
                })
        
        # 尝试提取摘要
        abstract_patterns = [
            r'Abstract[\s:]*(.{100,2000}?)(?=\n\s*\d+\.\s|\n\s*Introduction|\n\s*Keywords)',
            r'摘要[\s:]*(.{100,2000}?)(?=\n\s*\d+\.\s|\n\s*引言|\n\s*关键词)'
        ]
        
        for pattern in abstract_patterns:
            match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
            if match:
                structure['abstract'] = match.group(1).strip()
                break
        
        return structure
    
    def extract_from_folder(self, folder_path: str | Path, recursive: bool = True) -> List[Dict]:
        """
        从文件夹批量提取PDF
        
        Args:
            folder_path: 文件夹路径
            recursive: 是否递归子文件夹
            
        Returns:
            提取结果列表
        """
        folder_path = Path(folder_path)
        
        if recursive:
            pdf_files = list(folder_path.rglob("*.pdf"))
        else:
            pdf_files = list(folder_path.glob("*.pdf"))
        
        logger.info(f"找到 {len(pdf_files)} 个PDF文件")
        
        results = []
        for pdf_file in pdf_files:
            try:
                result = self.extract_text(pdf_file)
                results.append(result)
                logger.info(f"成功处理: {pdf_file.name}")
            except Exception as e:
                logger.error(f"处理失败: {pdf_file.name} - {str(e)}")
        
        return results
    
    def get_stats(self) -> Dict:
        """获取处理统计信息"""
        return self.stats.copy()


class AcademicPDFExtractor(PDFExtractor):
    """专门针对学术论文的PDF提取器"""
    
    def __init__(self):
        super().__init__()
        self.academic_sections = [
            'abstract', 'introduction', 'related work', 'methodology', 
            'methods', 'experiments', 'results', 'discussion', 
            'conclusion', 'references', 'acknowledgments'
        ]
    
    def extract_paper_sections(self, pdf_path: str | Path) -> Dict:
        """
        提取学术论文的各个标准部分
        
        Returns:
            按学术结构组织的字典
        """
        result = self.extract_text(pdf_path)
        text = result['full_text']
        
        # 识别并分割各个部分
        sections = self._split_academic_sections(text)
        
        return {
            **result,
            'academic_sections': sections
        }
    
    def _split_academic_sections(self, text: str) -> Dict[str, str]:
        """将论文文本分割成标准学术部分"""
        sections = {}
        
        # 定义各部分的模式
        section_patterns = {
            'abstract': r'(?:Abstract|摘要)[\s:]*(.{100,3000}?)(?=\n\s*(?:1\.\s*|I\.\s*|Introduction|引言|$))',
            'introduction': r'(?:1\.\s*|I\.\s*)?(?:Introduction|引言)[\s:]*(.{500,10000}?)(?=\n\s*(?:2\.\s*|II\.\s*|Related Work|Background|方法|$))',
            'related_work': r'(?:Related Work|相关工作|文献综述|Background)[\s:]*(.{500,8000}?)(?=\n\s*(?:\d+\.\s*|方法|Methodology|$))',
            'methodology': r'(?:Methodology|Methods|方法|方法ology)[\s:]*(.{1000,15000}?)(?=\n\s*(?:Experiments|实验|Results|结果|$))',
            'experiments': r'(?:Experiments|Experimental Setup|实验设置|实验)[\s:]*(.{500,10000}?)(?=\n\s*(?:Results|结果|Discussion|讨论|$))',
            'results': r'(?:Results|结果)[\s:]*(.{500,8000}?)(?=\n\s*(?:Discussion|讨论|Conclusion|结论|$))',
            'discussion': r'(?:Discussion|讨论)[\s:]*(.{500,6000}?)(?=\n\s*(?:Conclusion|结论|$))',
            'conclusion': r'(?:Conclusion|Conclusions|结论)[\s:]*(.{300,4000}?)(?=\n\s*(?:References|参考文献|Acknowledgments|致谢|$))',
        }
        
        for section_name, pattern in section_patterns.items():
            match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
            if match:
                sections[section_name] = self._clean_section_text(match.group(1))
        
        return sections
    
    def _clean_section_text(self, text: str) -> str:
        """清理章节文本"""
        # 去除多余的空白
        text = re.sub(r'\s+', ' ', text)
        # 去除页眉页脚常见的模式
        text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
        return text.strip()


if __name__ == "__main__":
    # 测试代码
    extractor = AcademicPDFExtractor()
    
    # 示例：处理单个文件
    # result = extractor.extract_paper_sections("test.pdf")
    # print(f"标题: {result['structure']['title']}")
    # print(f"摘要: {result['structure']['abstract'][:200]}...")
    
    print("PDF提取模块已加载")
