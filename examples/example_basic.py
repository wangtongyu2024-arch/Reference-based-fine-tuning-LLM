"""
Basic Example: Convert PDF to Training Data
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from pdf_extractor import AcademicPDFExtractor
from text_cleaner import TextCleaner
from data_formatter import QwenDataFormatter
import json


def main():
    # Configuration
    pdf_path = "papers/example_paper.pdf"
    output_dir = "training_data"
    
    print("=" * 60)
    print("PDF to Training Data Pipeline")
    print("=" * 60)
    
    # Step 1: Extract text from PDF
    print("\n1. Extracting text from PDF...")
    extractor = AcademicPDFExtractor()
    paper_data = extractor.extract_paper_sections(pdf_path)
    print(f"   ✓ Extracted {len(paper_data['content'])} characters")
    
    # Step 2: Clean the text
    print("\n2. Cleaning text...")
    cleaner = TextCleaner()
    cleaned_data = cleaner.clean_paper(paper_data)
    print(f"   ✓ Cleaned {len(cleaned_data['content'])} characters")
    
    # Step 3: Format for Qwen
    print("\n3. Formatting for Qwen...")
    formatter = QwenDataFormatter()
    training_samples = formatter.create_training_samples(cleaned_data)
    print(f"   ✓ Created {len(training_samples)} training samples")
    
    # Step 4: Save
    print("\n4. Saving training data...")
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    output_file = output_path / "training_data.jsonl"
    with open(output_file, 'w', encoding='utf-8') as f:
        for sample in training_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')
    
    print(f"   ✓ Saved to {output_file}")
    
    # Show example
    print("\n" + "=" * 60)
    print("Example Training Sample:")
    print("=" * 60)
    print(json.dumps(training_samples[0], ensure_ascii=False, indent=2))
    
    print("\n✓ Done!")


if __name__ == "__main__":
    main()
