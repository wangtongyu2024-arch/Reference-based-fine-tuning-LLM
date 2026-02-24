# PDF论文转千问训练数据工具 - 详细使用指南

## 📋 目录
1. [准备工作](#准备工作)
2. [环境配置](#环境配置)
3. [PDF转训练数据](#pdf转训练数据)
4. [LoRA微调模型](#lora微调模型)
5. [使用微调后的模型](#使用微调后的模型)
6. [常见问题](#常见问题)

---

## 准备工作

### 你需要准备什么？

| 项目 | 要求 | 说明 |
|------|------|------|
| 电脑 | Windows 10/11 | 有NVIDIA显卡更好，没有也能用 |
| Python | 3.10 或 3.11 或 3.12 | 不要安装3.13或更高版本 |
| 硬盘空间 | 至少10GB | 模型文件需要约2-3GB |
| 内存 | 至少8GB | 16GB更佳 |
| PDF文件 | 学术论文 | 需要转换成训练数据的论文 |

### 检查你的Python版本

1. 按 `Win + R` 键
2. 输入 `cmd` 按回车
3. 输入以下命令：
```cmd
python --version
```
4. 看到类似 `Python 3.12.0` 的输出即可

**如果显示Python 3.13或更高，需要重新安装Python 3.12**

---

## 环境配置

### 第一步：下载本项目

1. 打开文件夹 `D:\fineconfig`
2. 确认包含以下文件：
   - `pdf_extractor.py`
   - `text_cleaner.py`
   - `data_formatter.py`
   - `qwen_model.py`
   - `main.py`
   - `quick_train.py`
   - `load_finetuned_model.py`
   - `requirements.txt`
   - `model_requirements.txt`

### 第二步：创建虚拟环境

1. 打开 PowerShell（在开始菜单搜索"PowerShell"）
2. 进入项目目录：
```powershell
cd D:\fineconfig
```

3. 创建虚拟环境：
```powershell
python -m venv venv
```

4. 等待完成（约1分钟）

### 第三步：安装依赖

**方法1：使用批处理文件（推荐）**

双击运行 `install_deps.bat`

**方法2：手动安装**

在PowerShell中运行：
```powershell
# 使用虚拟环境的Python安装依赖
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m pip install -r model_requirements.txt
```

等待安装完成（约5-10分钟，取决于网速）

### 第四步：下载千问模型

模型会自动下载到 `models` 文件夹，首次使用需要下载约1GB数据。

---

## PDF转训练数据

### 第一步：准备PDF文件

1. 将你的PDF论文文件放入 `papers` 文件夹
2. 支持多个PDF文件同时处理

### 第二步：运行转换

**方法1：处理单个PDF**

```powershell
.\venv\Scripts\python.exe main.py papers\你的论文.pdf -o training_data
```

**方法2：处理所有PDF**

```powershell
# 合并所有PDF的训练数据
.\venv\Scripts\python.exe merge_data.py
```

### 第三步：检查生成的数据

转换完成后，在 `training_data` 文件夹中会生成：
- `*_train.jsonl` - 训练数据文件
- `*_cleaned.json` - 清洗后的完整文本

**训练数据格式示例：**
```json
{
  "messages": [
    {"role": "system", "content": "你是一个专业的学术助手..."},
    {"role": "user", "content": "请解释这篇论文的方法"},
    {"role": "assistant", "content": "论文使用了...方法"}
  ]
}
```

---

## LoRA微调模型

### 第一步：准备训练数据

确保已经运行了 `merge_data.py`，生成了 `combined_train.jsonl` 文件。

### 第二步：开始训练

在PowerShell中运行：
```powershell
cd D:\fineconfig
.\venv\Scripts\python.exe quick_train.py
```

**训练过程中你会看到：**
```
============================================================
快速 LoRA 微调
============================================================

检查依赖...
  ✓ 所有依赖已安装

模型: Qwen/Qwen2.5-0.5B-Instruct
训练数据: combined_train.jsonl
输出目录: fine_tuned_model

加载训练数据...
  ✓ 加载了 24 条训练数据

加载模型和 tokenizer...
  这可能需要几分钟...
  ✓ 模型加载完成
  ✓ 使用设备: CUDA

配置 LoRA...
trainable params: 2,097,152 || all params: 494,632,192 || trainable%: 0.424

预处理数据...
  ✓ 数据预处理完成

配置训练参数...

开始训练...
Epoch 1/3: 100%|████████| 24/24 [00:30<00:00, 1.25it/s, loss=2.34]
Epoch 2/3: 100%|████████| 24/24 [00:28<00:00, 1.30it/s, loss=1.89]
Epoch 3/3: 100%|████████| 24/24 [00:28<00:00, 1.32it/s, loss=1.56]

保存微调后的模型...
✓ 模型已保存到: fine_tuned_model

训练完成!
```

**训练时间：** 约5-10分钟（使用RTX 4070显卡）

### 第三步：检查训练结果

训练完成后，`fine_tuned_model` 文件夹中会包含：
- `adapter_config.json` - LoRA配置
- `adapter_model.safetensors` - LoRA权重
- `tokenizer.json` - 分词器

---

## 使用微调后的模型

### 方法一：使用加载脚本（推荐）

```powershell
.\venv\Scripts\python.exe load_finetuned_model.py
```

然后就可以和模型对话了：
```
你: 请解释免疫组库测序的方法
助手: 免疫组库测序(IR-seq)是一种用于分析T细胞和B细胞受体多样性的技术...

你: 这篇论文的主要贡献是什么？
助手: 这篇论文的主要贡献包括...

你: exit
再见！
```

### 方法二：在自己的代码中使用

```python
from load_finetuned_model import load_model

# 加载模型
model, tokenizer = load_model()

# 准备问题
question = "请解释这篇论文的方法"
messages = [
    {"role": "system", "content": "你是一个专业的学术助手。"},
    {"role": "user", "content": question}
]

# 生成回答
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)

outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.7)
response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)

print(response)
```

---

## 常见问题

### Q1: 提示"No module named 'torch'"
**原因：** 没有在虚拟环境中运行
**解决：** 使用 `.\venv\Scripts\python.exe` 运行脚本，而不是直接使用 `python`

### Q2: 训练时显示"CUDA out of memory"
**原因：** 显存不足
**解决：** 修改 `quick_train.py` 中的参数：
```python
per_device_train_batch_size=1  # 改为1
max_length=512  # 减小序列长度
```

### Q3: 模型加载时重新下载
**原因：** LoRA只保存了适配器，需要基础模型
**解决：** 这是正常的，基础模型只需下载一次，之后会从本地缓存加载

### Q4: 如何保存完整模型（不需要基础模型）？
在训练脚本最后添加：
```python
# 合并并保存完整模型
model = model.merge_and_unload()
model.save_pretrained("full_model")
tokenizer.save_pretrained("full_model")
```

### Q5: 训练数据越多越好吗？
**答：** 对于LoRA微调，通常50-100条高质量数据就够了。太多数据可能导致过拟合。

### Q6: 如何调整训练参数？
编辑 `quick_train.py` 文件：
```python
# 训练轮数
num_train_epochs=3  # 增加到5或10

# 学习率
learning_rate=5e-5  # 可以调小一点如2e-5

# LoRA rank
r=8  # 增加到16或32（需要更多显存）
```

---

## 文件说明

| 文件 | 用途 |
|------|------|
| `pdf_extractor.py` | 从PDF提取文本 |
| `text_cleaner.py` | 清洗和格式化文本 |
| `data_formatter.py` | 生成训练数据格式 |
| `qwen_model.py` | 千问模型封装类 |
| `main.py` | PDF处理主程序 |
| `quick_train.py` | LoRA微调脚本 |
| `load_finetuned_model.py` | 加载微调模型 |
| `merge_data.py` | 合并训练数据 |
| `chat_cuda.py` | CUDA对话脚本 |

---

## 技术支持

如有问题，请检查：
1. Python版本是否正确（3.10-3.12）
2. 虚拟环境是否正确创建
3. 依赖是否完整安装
4. CUDA是否正确配置（如有NVIDIA显卡）

---

**祝你使用愉快！**
