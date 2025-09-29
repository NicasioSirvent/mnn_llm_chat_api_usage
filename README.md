# MNN LLM Chat and Agent Framework Usage Guide

This repository contains examples and documentation for using MNN (Mobile Neural Network) for on-device LLM chat and agent implementations. This guide will help you understand how to leverage these powerful tools for building AI-powered applications that run entirely on-device.

## Table of Contents

1. [MNN LLM Guide](qwen_agents_guide.md) - Detailed explanation and examples of using MNN for LLM implementations
2. [MNN Agent Framework Usage](qwen_agent_framework_usage.md) - Examples using local MNN inference for agent frameworks
3. [MCP Usage Guide](mcp_usage_guide.md) - Examples of using Model Context Protocol with local Python services
4. [MNN LLM Examples](qwen3_api_examples.md) - Practical Python code examples for MNN-based LLM inference
5. [Advanced Use Cases](advanced_examples.md) - Complex implementations combining multiple capabilities

## What is MNN?

MNN (Mobile Neural Network) is a lightweight deep learning framework developed by Alibaba that enables efficient on-device inference. With MNN, you can run large language models directly on mobile devices or edge hardware without requiring cloud connectivity.

## Key Features

- **On-device execution**: No internet connection required after model deployment
- **Privacy-focused**: Data never leaves the device
- **Low latency**: Immediate response without network overhead
- **Cost-effective**: No per-API-call charges
- **Customizable**: Full control over model and inference process

## What are MNN Agents?

MNN agents are autonomous AI entities that can perform complex tasks by breaking them down into smaller steps, utilizing local tools, and maintaining context across interactions. They're particularly useful for:

- Task automation on mobile devices
- Multi-step problem solving without internet
- Interacting with local system resources
- Complex data processing on-device

## What is MCP (Model Context Protocol) with MNN?

Model Context Protocol (MCP) with MNN allows AI models to interact with external tools, data sources, and local services in a structured way. With MNN, MCP enables:

- Secure access to local resources
- Standardized tool interfaces
- Improved context management
- Seamless integration with local systems

## Getting Started

To get started with these examples, you'll need:

1. A converted MNN model file (`.mnn` format)
2. Python 3.8 or higher
3. Required Python packages (see individual guides)

### Installation

First, install the required packages:

```bash
pip install mnn transformers torch numpy
```

### Model Preparation

To use these examples, you'll need to convert your LLM model to MNN format:

```bash
# First, convert your model to ONNX format (example for HuggingFace models)
python -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_name = 'microsoft/DialoGPT-medium'  # Replace with your model
model = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Add pad token if needed
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Create a sample input
inputs = tokenizer('Hello, how are you?', return_tensors='pt')

# Export to ONNX
torch.onnx.export(
    model,
    (inputs['input_ids'], inputs['attention_mask']),
    'model.onnx',
    export_params=True,
    opset_version=11,
    input_names=['input_ids', 'attention_mask'],
    output_names=['logits'],
    dynamic_axes={
        'input_ids': {0: 'batch_size', 1: 'sequence'},
        'attention_mask': {0: 'batch_size', 1: 'sequence'},
        'logits': {0: 'batch_size', 1: 'sequence', 2: 'vocab_size'}
    }
)
"

# Then convert ONNX to MNN using the MNN converter
# Make sure you have the MNN converter tool available
./MNNConvert -f ONNX --modelFile model.onnx --MNNModel model.mnn --bizCode biz
```

## Next Steps

To dive deeper into each topic, check the linked guides in the table of contents above.