"""
主处理脚本
整合PDF提取、文本清洗和数据格式化的完整流程
"""

import argparse
import json
from pathlib import Path
from typing import Optional
import logging

from pdf_extractor import AcademicPDFExtractor
from text_cleaner import TextCleaner
from data_formatter import QwenDataFormatter

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PDFToTrainingPipeline:
    """PDF到训练数据的完整处理流程"""
    
    def __init__(self):
        self.extractor = AcademicPDFExtractor()
        self.cleaner = TextCleaner()
        self.formatter = QwenDataFormatter()
    
    def process_single_pdf(self, pdf_path: str, output_dir: Optional[str] = None) -> dict:
        """
        处理单个PDF文件
        
        Args:
            pdf_path: PDF文件路径
            output_dir: 输出目录（可选）
            
        Returns:
            处理结果统计
        """
        pdf_path = Path(pdf_path)
        logger.info(f"开始处理: {pdf_path.name}")
        
        try:
            # 1. 提取PDF内容
            logger.info("  提取PDF内容...")
            paper_data = self.extractor.extract_paper_sections(pdf_path)
            
            # 2. 清洗文本
            logger.info("  清洗文本...")
            cleaned_data = self.cleaner.clean_academic_paper(paper_data)
            
            # 3. 格式化为训练数据
            logger.info("  生成训练样本...")
            training_samples = self.formatter.paper_to_training_data(cleaned_data)
            
            # 4. 保存结果（如果指定了输出目录）
            if output_dir:
                output_path = Path(output_dir)
                output_path.mkdir(parents=True, exist_ok=True)
                
                # 保存清洗后的文本
                text_file = output_path / f"{pdf_path.stem}_cleaned.json"
                with open(text_file, 'w', encoding='utf-8') as f:
                    json.dump(cleaned_data, f, ensure_ascii=False, indent=2)
                
                # 保存训练数据
                train_file = output_path / f"{pdf_path.stem}_train.jsonl"
                self.formatter.save_to_jsonl(training_samples, str(train_file))
                
                logger.info(f"  结果已保存到: {output_path}")
            
            return {
                'status': 'success',
                'filename': pdf_path.name,
                'samples_generated': len(training_samples),
                'page_count': paper_data.get('page_count', 0)
            }
            
        except Exception as e:
            logger.error(f"处理失败 {pdf_path.name}: {str(e)}")
            return {
                'status': 'failed',
                'filename': pdf_path.name,
                'error': str(e)
            }
    
    def process_folder(self, input_dir: str, output_dir: str, 
                       recursive: bool = True) -> dict:
        """
        批量处理文件夹中的所有PDF
        
        Args:
            input_dir: 输入文件夹路径
            output_dir: 输出文件夹路径
            recursive: 是否递归子文件夹
            
        Returns:
            处理结果统计
        """
        input_path = Path(input_dir)
        
        # 查找所有PDF文件
        if recursive:
            pdf_files = list(input_path.rglob("*.pdf"))
        else:
            pdf_files = list(input_path.glob("*.pdf"))
        
        logger.info(f"找到 {len(pdf_files)} 个PDF文件")
        
        # 处理每个PDF
        results = []
        all_samples = []
        
        for pdf_file in pdf_files:
            result = self.process_single_pdf(str(pdf_file))
            results.append(result)
            
            if result['status'] == 'success':
                # 重新处理以获取样本（简化处理）
                paper_data = self.extractor.extract_paper_sections(pdf_file)
                cleaned_data = self.cleaner.clean_academic_paper(paper_data)
                samples = self.formatter.paper_to_training_data(cleaned_data)
                all_samples.extend(samples)
        
        # 保存合并的训练数据
        if all_samples:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # 分割数据集
            split_files = self.formatter.split_dataset(
                all_samples,
                output_dir=str(output_path)
            )
            
            logger.info(f"数据集已分割并保存:")
            for split_name, file_path in split_files.items():
                logger.info(f"  {split_name}: {file_path}")
        
        # 统计结果
        success_count = sum(1 for r in results if r['status'] == 'success')
        
        return {
            'total_files': len(pdf_files),
            'success_count': success_count,
            'failed_count': len(pdf_files) - success_count,
            'total_samples': len(all_samples),
            'details': results
        }


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='将PDF论文转换为千问模型微调训练数据'
    )
    parser.add_argument(
        'input',
        help='输入路径（PDF文件或文件夹）'
    )
    parser.add_argument(
        '-o', '--output',
        default='./output',
        help='输出目录（默认: ./output）'
    )
    parser.add_argument(
        '-r', '--recursive',
        action='store_true',
        help='递归处理子文件夹'
    )
    parser.add_argument(
        '--split',
        action='store_true',
        help='分割数据集为训练/验证/测试集'
    )
    
    args = parser.parse_args()
    
    # 创建处理流程
    pipeline = PDFToTrainingPipeline()
    
    input_path = Path(args.input)
    
    if input_path.is_file() and input_path.suffix.lower() == '.pdf':
        # 处理单个文件
        result = pipeline.process_single_pdf(str(input_path), args.output)
        print(f"\n处理结果:")
        print(f"  状态: {result['status']}")
        print(f"  生成样本数: {result.get('samples_generated', 0)}")
        
    elif input_path.is_dir():
        # 批量处理文件夹
        results = pipeline.process_folder(
            str(input_path),
            args.output,
            args.recursive
        )
        print(f"\n批量处理结果:")
        print(f"  总文件数: {results['total_files']}")
        print(f"  成功: {results['success_count']}")
        print(f"  失败: {results['failed_count']}")
        print(f"  总样本数: {results['total_samples']}")
        
    else:
        print(f"错误: 无效的输入路径 {args.input}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
