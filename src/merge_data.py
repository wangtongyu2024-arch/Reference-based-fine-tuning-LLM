"""
合并训练数据 - 确保编码正确
Usage: python src/merge_data.py
"""

import json
from pathlib import Path
import argparse


def merge_training_data(
    input_dir="training_data",
    output_file="combined_train.jsonl",
    pattern="*_train.jsonl"
):
    """
    合并多个训练数据文件
    
    Args:
        input_dir: 输入目录
        output_file: 输出文件
        pattern: 文件匹配模式
    """
    print("=" * 60)
    print("合并训练数据")
    print("=" * 60)
    
    input_path = Path(input_dir)
    
    if not input_path.exists():
        print(f"错误: 目录不存在: {input_dir}")
        return
    
    # 查找所有训练文件
    train_files = list(input_path.glob(pattern))
    
    if not train_files:
        print(f"错误: 未找到匹配的文件: {pattern}")
        return
    
    print(f"\n找到 {len(train_files)} 个训练文件:")
    for f in train_files:
        print(f"  - {f.name}")
    
    # 读取所有数据
    all_data = []
    for file_path in train_files:
        print(f"\n  读取: {file_path.name}")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if line:
                        try:
                            data = json.loads(line)
                            all_data.append(data)
                        except json.JSONDecodeError as e:
                            print(f"    跳过第 {line_num} 行: {e}")
        except Exception as e:
            print(f"    读取失败: {e}")
    
    print(f"\n总共 {len(all_data)} 条训练数据")
    
    # 保存合并后的文件
    with open(output_file, 'w', encoding='utf-8') as f:
        for data in all_data:
            f.write(json.dumps(data, ensure_ascii=False) + '\n')
    
    print(f"✓ 已保存到: {output_file}")
    
    # 验证文件
    print("\n验证文件...")
    with open(output_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        print(f"  文件行数: {len(lines)}")
        if lines:
            first_line = json.loads(lines[0])
            print(f"  第一行解析成功")
            print(f"  样本预览: {str(first_line)[:100]}...")
    
    print("\n✓ 完成！")


def main():
    parser = argparse.ArgumentParser(description='合并训练数据文件')
    parser.add_argument('-i', '--input', default='training_data',
                       help='输入目录 (默认: training_data)')
    parser.add_argument('-o', '--output', default='combined_train.jsonl',
                       help='输出文件 (默认: combined_train.jsonl)')
    parser.add_argument('-p', '--pattern', default='*_train.jsonl',
                       help='文件匹配模式 (默认: *_train.jsonl)')
    
    args = parser.parse_args()
    
    merge_training_data(
        input_dir=args.input,
        output_file=args.output,
        pattern=args.pattern
    )


if __name__ == "__main__":
    main()
