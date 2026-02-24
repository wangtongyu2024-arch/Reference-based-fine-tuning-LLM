# PDF to Qwen Training Data Pipeline

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CUDA](https://img.shields.io/badge/CUDA-12.6-green.svg)](https://developer.nvidia.com/cuda-downloads)

A complete pipeline for converting academic PDF papers into training data for fine-tuning Qwen (Alibaba's large language model) using LoRA.

## 🌟 Features

- 📄 **PDF Extraction**: Extract text from academic PDFs with structure preservation
- 🧹 **Text Cleaning**: Clean and normalize extracted text
- 🎯 **Data Formatting**: Convert to Qwen's conversation format
- 🚀 **LoRA Fine-tuning**: Efficient fine-tuning with minimal resources
- 💬 **Inference**: Easy-to-use interface for the fine-tuned model

## 📋 Requirements

- Python 3.10, 3.11, or 3.12
- CUDA-capable GPU (recommended) or CPU
- 10GB+ free disk space
- 8GB+ RAM (16GB recommended)

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/Seventy-eight-plus-thirteen/pdf-to-qwen-pipeline.git
cd pdf-to-qwen-pipeline

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Convert PDF to Training Data

```bash
# Place your PDFs in the papers/ folder
python src/main.py papers/your_paper.pdf -o training_data
```

### 3. Merge Training Data (if multiple PDFs)

```bash
python src/merge_data.py
```

### 4. Fine-tune the Model

```bash
python src/quick_train.py
```

### 5. Use the Fine-tuned Model

```bash
python src/model_loader.py
```

## 📁 Project Structure

```
.
├── src/                      # Source code
│   ├── pdf_extractor.py      # PDF text extraction
│   ├── text_cleaner.py       # Text cleaning and normalization
│   ├── data_formatter.py     # Format data for Qwen
│   ├── qwen_model.py         # Qwen model wrapper
│   ├── main.py               # Main processing pipeline
│   ├── quick_train.py        # LoRA fine-tuning script
│   └── model_loader.py       # Model loading utilities
├── examples/                 # Example usage scripts
├── docs/                     # Documentation
├── papers/                   # Place your PDFs here
├── training_data/            # Generated training data
├── models/                   # Downloaded model cache
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## 🔧 Configuration

Edit `src/config.py` to customize:

- Model selection (default: Qwen2.5-0.5B-Instruct)
- Training parameters (epochs, batch size, learning rate)
- LoRA configuration (rank, alpha, dropout)
- Output directories

## 📊 Training Data Format

The pipeline generates data in Qwen's conversation format:

```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful academic assistant."},
    {"role": "user", "content": "Explain the methodology of this paper."},
    {"role": "assistant", "content": "The paper uses... methodology."}
  ]
}
```

## 🎓 Example Usage

### Process a Single PDF

```python
from src.pdf_extractor import AcademicPDFExtractor
from src.text_cleaner import TextCleaner
from src.data_formatter import QwenDataFormatter

# Extract
extractor = AcademicPDFExtractor()
paper_data = extractor.extract_paper_sections("paper.pdf")

# Clean
cleaner = TextCleaner()
cleaned_data = cleaner.clean_paper(paper_data)

# Format
formatter = QwenDataFormatter()
training_data = formatter.create_training_samples(cleaned_data)
```

### Fine-tune with Custom Parameters

```python
from src.quick_train import train_model

train_model(
    model_name="Qwen/Qwen2.5-0.5B-Instruct",
    train_data="training_data/combined_train.jsonl",
    output_dir="fine_tuned_model",
    epochs=5,
    batch_size=2,
    learning_rate=5e-5
)
```

### Load and Use Fine-tuned Model

```python
from src.model_loader import load_finetuned_model, chat_with_model

# Load model
model, tokenizer = load_finetuned_model()

# Chat
response = chat_with_model(
    model, 
    tokenizer, 
    "What is the main contribution of this paper?"
)
print(response)
```

## 🔬 LoRA Fine-tuning Details

This project uses LoRA (Low-Rank Adaptation) for efficient fine-tuning:

- **Base Model**: Qwen2.5-0.5B-Instruct (~500M parameters)
- **Trainable Parameters**: ~2M parameters (0.4% of total)
- **Training Time**: ~5-10 minutes on RTX 4070
- **Memory Required**: ~6GB VRAM (GPU) or 8GB RAM (CPU)

Default LoRA configuration:
```python
LoraConfig(
    r=8,                    # LoRA rank
    lora_alpha=16,          # Scaling factor
    lora_dropout=0.05,      # Dropout rate
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
)
```

## 🐛 Troubleshooting

### Issue: "No module named 'torch'"
**Solution**: Ensure you're using the virtual environment's Python:
```bash
# Windows
.\venv\Scripts\python.exe src/quick_train.py

# Linux/Mac
./venv/bin/python src/quick_train.py
```

### Issue: CUDA out of memory
**Solution**: Reduce batch size or sequence length in `src/quick_train.py`:
```python
per_device_train_batch_size=1  # Reduce from 2
max_length=512                  # Reduce from 1024
```

### Issue: Model downloads every time
**Solution**: This is normal for LoRA. The base model is downloaded once and cached in `models/` folder.

## 📈 Performance

Tested on:
- **GPU**: NVIDIA RTX 4070 Ti SUPER (16GB VRAM)
- **CPU**: Intel i7-13700K
- **Training Speed**: ~30s/epoch (24 samples)
- **Inference Speed**: ~50 tokens/sec (GPU), ~5 tokens/sec (CPU)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Qwen](https://github.com/QwenLM/Qwen) - Alibaba's large language model
- [PEFT](https://github.com/huggingface/peft) - Parameter-Efficient Fine-Tuning library
- [Transformers](https://github.com/huggingface/transformers) - Hugging Face transformers library

## 📧 Contact

For questions or suggestions, please open an issue or contact the maintainer.

---

**Happy Fine-tuning! 🚀**

