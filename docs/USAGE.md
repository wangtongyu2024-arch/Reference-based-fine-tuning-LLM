# Usage Guide

## Table of Contents
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Detailed Workflow](#detailed-workflow)
- [Advanced Usage](#advanced-usage)
- [Troubleshooting](#troubleshooting)

## Installation

### Prerequisites
- Python 3.10, 3.11, or 3.12
- pip package manager
- Git (optional, for cloning)

### Step-by-Step Installation

1. **Clone or download the repository**
   ```bash
   git clone https://github.com/yourusername/pdf-to-qwen-pipeline.git
   cd pdf-to-qwen-pipeline
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**
   
   Windows:
   ```bash
   venv\Scripts\activate
   ```
   
   Linux/Mac:
   ```bash
   source venv/bin/activate
   ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Quick Start

### 1. Prepare Your PDFs
Place your academic PDFs in the `papers/` directory.

### 2. Process PDFs
```bash
python src/main.py papers/your_paper.pdf -o training_data
```

### 3. Train the Model
```bash
python src/quick_train.py
```

### 4. Use the Model
```bash
python src/model_loader.py
```

## Detailed Workflow

### PDF Processing Pipeline

The pipeline consists of three main stages:

#### Stage 1: PDF Extraction
Extracts text from PDF while preserving structure.

```python
from src.pdf_extractor import AcademicPDFExtractor

extractor = AcademicPDFExtractor()
paper_data = extractor.extract_paper_sections("paper.pdf")
```

**Output format:**
```python
{
    'title': 'Paper Title',
    'content': 'Full text content...',
    'sections': {
        'abstract': 'Abstract text...',
        'introduction': 'Introduction text...',
        # ... other sections
    }
}
```

#### Stage 2: Text Cleaning
Cleans and normalizes the extracted text.

```python
from src.text_cleaner import TextCleaner

cleaner = TextCleaner()
cleaned_data = cleaner.clean_paper(paper_data)
```

**Cleaning operations:**
- Remove special characters and formatting artifacts
- Normalize whitespace
- Fix encoding issues
- Remove page numbers and headers/footers

#### Stage 3: Data Formatting
Converts cleaned text into Qwen's training format.

```python
from src.data_formatter import QwenDataFormatter

formatter = QwenDataFormatter()
training_samples = formatter.create_training_samples(cleaned_data)
```

**Output format (JSONL):**
```json
{"messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Explain the methodology."},
    {"role": "assistant", "content": "The methodology involves..."}
]}
```

### LoRA Fine-tuning

#### What is LoRA?
LoRA (Low-Rank Adaptation) is a parameter-efficient fine-tuning method that:
- Trains only a small number of parameters (~0.4% of total)
- Reduces memory requirements significantly
- Achieves comparable performance to full fine-tuning

#### Training Configuration

Edit `src/config.py` to customize training:

```python
# Model selection
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

# Training parameters
TRAINING_CONFIG = {
    "num_train_epochs": 3,
    "per_device_train_batch_size": 2,
    "learning_rate": 5e-5,
    "max_length": 1024
}

# LoRA parameters
LORA_CONFIG = {
    "r": 8,              # LoRA rank (higher = more parameters)
    "lora_alpha": 16,    # Scaling factor
    "lora_dropout": 0.05 # Dropout rate
}
```

#### Monitoring Training

During training, you'll see:
```
Epoch 1/3: 100%|████████| 24/24 [00:30<00:00, 1.25it/s, loss=2.34]
Epoch 2/3: 100%|████████| 24/24 [00:28<00:00, 1.30it/s, loss=1.89]
Epoch 3/3: 100%|████████| 24/24 [00:28<00:00, 1.32it/s, loss=1.56]
```

**Key metrics:**
- `loss`: Training loss (lower is better)
- `it/s`: Iterations per second (speed)
- Progress bar: Shows completion percentage

### Using the Fine-tuned Model

#### Interactive Mode
```bash
python src/model_loader.py
```

#### Programmatic Usage
```python
from src.model_loader import load_finetuned_model, chat_with_model

# Load model
model, tokenizer = load_finetuned_model()

# Single query
response = chat_with_model(
    model, 
    tokenizer, 
    "What is the main contribution?"
)
print(response)
```

## Advanced Usage

### Batch Processing Multiple PDFs

```python
from pathlib import Path
from src.main import process_paper

pdf_dir = Path("papers")
for pdf_file in pdf_dir.glob("*.pdf"):
    process_paper(str(pdf_file), output_dir="training_data")
```

### Custom System Prompts

```python
# Domain-specific assistant
response = chat_with_model(
    model, 
    tokenizer, 
    question,
    system_prompt="You are an expert in immunology research."
)
```

### Adjusting Generation Parameters

```python
response = chat_with_model(
    model, 
    tokenizer, 
    question,
    max_new_tokens=1024,  # Longer responses
    temperature=0.9,      # More creative
    top_p=0.95           # Diverse sampling
)
```

## Troubleshooting

### Common Issues

#### 1. Out of Memory
**Symptoms:** CUDA out of memory error

**Solutions:**
- Reduce batch size: `per_device_train_batch_size=1`
- Reduce sequence length: `max_length=512`
- Use gradient accumulation
- Enable gradient checkpointing

#### 2. Slow Training
**Symptoms:** Training takes too long

**Solutions:**
- Use GPU instead of CPU
- Reduce number of epochs
- Use smaller model (0.5B instead of 1.5B)
- Enable mixed precision training

#### 3. Poor Model Performance
**Symptoms:** Model generates irrelevant responses

**Solutions:**
- Increase training epochs
- Increase LoRA rank (r=16 or 32)
- Use more training data
- Adjust learning rate
- Check data quality

#### 4. Model Not Loading
**Symptoms:** Error when loading fine-tuned model

**Solutions:**
- Check if `fine_tuned_model/` directory exists
- Verify base model is downloaded
- Check file permissions

### Getting Help

If you encounter issues:
1. Check the [FAQ](#frequently-asked-questions)
2. Search existing [GitHub Issues](https://github.com/yourusername/pdf-to-qwen-pipeline/issues)
3. Create a new issue with:
   - Error message
   - Steps to reproduce
   - System information

## Frequently Asked Questions

**Q: How much training data do I need?**
A: For LoRA fine-tuning, 50-100 high-quality samples are usually sufficient.

**Q: Can I use CPU for training?**
A: Yes, but it will be much slower. GPU is strongly recommended.

**Q: How long does training take?**
A: ~5-10 minutes for 24 samples on RTX 4070, ~1-2 hours on CPU.

**Q: Can I fine-tune larger models?**
A: Yes, but you'll need more VRAM. Qwen2.5-7B requires ~14GB VRAM.

**Q: Is my data kept private?**
A: Yes, all processing is done locally. No data is sent to external servers.
