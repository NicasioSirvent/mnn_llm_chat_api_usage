# MNN LLM Chat Examples with Python

This guide provides practical Python code examples for using MNN (Mobile Neural Network) for LLM chat inference. It covers basic usage, advanced features, and common patterns for implementing on-device language model inference.

## Getting Started

First, install the required packages:

```bash
pip install mnn transformers torch numpy
```

For MNN, you'll also need a converted model file in .mnn format and tokenizer files.

## Basic MNN LLM Chat Implementation

Here's the most basic example of using MNN for LLM chat:

```python
import numpy as np
import MNN
from transformers import AutoTokenizer
import os

class MNNLLMChat:
    def __init__(self, model_path: str, tokenizer_name: str = "gpt2"):
        """
        Initialize MNN LLM Chat
        :param model_path: Path to the .mnn model file
        :param tokenizer_name: Name of the HuggingFace tokenizer to use
        """
        # Load the MNN model
        self.interpreter = MNN.Interpreter(model_path)
        config = MNN.MNNForwardType.CPU  # Use CPU for execution
        self.session = self.interpreter.createSession(config)
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        
        # Add pad token if it doesn't exist
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def generate_response(self, prompt: str, max_new_tokens: int = 100, temperature: float = 0.7) -> str:
        """
        Generate a response to the given prompt using MNN inference
        """
        # Tokenize the input
        inputs = self.tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=True)
        input_ids = inputs[0].numpy().astype(np.int32)
        
        # Store the original length to know where response starts
        original_length = len(input_ids)
        
        # Convert to list for easier manipulation
        generated_tokens = input_ids.tolist()
        
        for _ in range(max_new_tokens):
            # Prepare input tensor - reshape to (batch_size, sequence_length)
            input_tensor = MNN.Tensor((1, len(generated_tokens)), MNN.Halide_Type_Int, 
                                     np.array([generated_tokens]).astype(np.int32), MNN.Tensor_DimensionType_Caffe)
            
            # Get the model's input tensor and copy data to it
            input_var = self.interpreter.getSessionInput(self.session, None)
            input_var.copyFromHostTensor(input_tensor)
            
            # Run the model
            self.interpreter.runSession(self.session)
            
            # Get the output
            output_var = self.interpreter.getSessionOutput(self.session, None)
            result = output_var.getHostTensorData()
            
            # Reshape the result to (sequence_length, vocab_size)
            # This assumes the output is logits for the last token
            vocab_size = result.shape[-1] if len(result.shape) > 1 else len(result)
            if len(result.shape) == 2:
                result = result[-1, :]  # Get the last token's logits
            else:
                result = result  # For models that output only the last token
            
            # Apply temperature and sample next token
            result = result / temperature  # Apply temperature
            # Apply softmax
            result = np.exp(result) / np.sum(np.exp(result))
            
            # Sample next token (simplified - in practice use proper sampling)
            next_token = int(np.random.choice(len(result), p=result))
            
            # Stop if we reach the end of sequence token
            if next_token == self.tokenizer.eos_token_id:
                break
                
            generated_tokens.append(next_token)
        
        # Decode the full sequence
        full_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        # Extract only the newly generated part
        response_text = full_text[len(prompt):]
        
        return response_text

    def chat(self, messages: list, max_new_tokens: int = 100, temperature: float = 0.7) -> str:
        """
        Conduct a chat conversation with the model
        :param messages: List of message dictionaries with 'role' and 'content'
        :param max_new_tokens: Maximum number of tokens to generate
        :param temperature: Sampling temperature
        """
        # Format messages into a single prompt (simplified approach)
        # This would need to be adapted based on the specific model's expected format
        prompt = self.format_messages_for_model(messages)
        
        return self.generate_response(prompt, max_new_tokens, temperature)
    
    def format_messages_for_model(self, messages: list) -> str:
        """
        Format messages for the specific LLM model
        This is model-dependent and might need adjustment
        """
        formatted = ""
        for message in messages:
            role = message['role']
            content = message['content']
            formatted += f"{role.capitalize()}: {content}\n"
        formatted += "Assistant:"
        return formatted

# Example usage
def main():
    # Initialize the chat model
    # Note: You'll need to provide a path to a converted .mnn LLM model
    # and specify the appropriate tokenizer
    model_path = "path/to/your/model.mnn"
    
    try:
        chat_model = MNNLLMChat(model_path, tokenizer_name="microsoft/DialoGPT-medium")
        
        # Basic example
        response = chat_model.generate_response(
            "Explain the concept of machine learning in simple terms.", 
            max_new_tokens=100
        )
        print(response)
        
    except Exception as e:
        print(f"Error initializing MNN model: {e}")
        print("Make sure you have:")
        print("1. An .mnn model file for the LLM")
        print("2. MNN Python bindings installed")
        print("3. The appropriate tokenizer")

if __name__ == "__main__":
    main()
```

## Advanced MNN LLM Chat with Session Management

Here's a more advanced example with proper session management and configuration:

```python
import numpy as np
import MNN
from transformers import AutoTokenizer
from typing import Dict, List, Any
import random

class AdvancedMNNChat:
    def __init__(self, 
                 model_path: str, 
                 tokenizer_name: str = "gpt2",
                 max_sequence_length: int = 2048):
        """
        Initialize Advanced MNN LLM Chat with enhanced features
        """
        # Load the MNN model
        self.interpreter = MNN.Interpreter(model_path)
        
        # Configure the session
        config = MNN.MNNForwardType.CPU
        # Additional configuration options could go here
        self.session = self.interpreter.createSession(config)
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.max_sequence_length = max_sequence_length

    def _prepare_input(self, tokens: List[int]) -> MNN.Tensor:
        """Prepare input tensor for model"""
        # Ensure sequence isn't too long
        if len(tokens) > self.max_sequence_length:
            tokens = tokens[-self.max_sequence_length:]
        
        # Create input tensor with correct shape and type
        input_tensor = MNN.Tensor(
            (1, len(tokens)), 
            MNN.Halide_Type_Int,
            np.array([tokens]).astype(np.int32), 
            MNN.Tensor_DimensionType_Caffe
        )
        
        return input_tensor

    def _sample_token(self, logits: np.ndarray, temperature: float = 1.0, top_p: float = 0.9) -> int:
        """Sample next token from logits with temperature and top-p filtering"""
        # Apply temperature
        logits = logits / temperature
        
        # Apply softmax to get probabilities
        probs = np.exp(logits) / np.sum(np.exp(logits))
        
        # Apply top-p (nucleus) sampling
        if top_p < 1.0:
            sorted_indices = np.argsort(probs)[::-1]
            sorted_probs = probs[sorted_indices]
            cumulative_probs = np.cumsum(sorted_probs)
            
            # Remove tokens with cumulative probability above top_p
            indices_to_remove = sorted_indices[cumulative_probs > top_p]
            probs[indices_to_remove] = 0
            # Re-normalize
            probs = probs / np.sum(probs)
        
        # Sample from the distribution
        next_token = int(np.random.choice(len(probs), p=probs))
        return next_token

    def generate_response(self, 
                         prompt: str, 
                         max_new_tokens: int = 100, 
                         temperature: float = 0.7,
                         top_p: float = 0.9,
                         do_sample: bool = True) -> str:
        """
        Generate a response to the given prompt
        """
        # Tokenize the input
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=True)[0].numpy().tolist()
        
        original_length = len(input_ids)
        generated_tokens = input_ids[:]
        
        for i in range(max_new_tokens):
            # Prepare input tensor
            input_tensor = self._prepare_input(generated_tokens)
            
            # Copy to model's input
            input_var = self.interpreter.getSessionInput(self.session, None)
            input_var.copyFromHostTensor(input_tensor)
            
            # Run the model
            self.interpreter.runSession(self.session)
            
            # Get the output logits
            output_var = self.interpreter.getSessionOutput(self.session, None)
            logits = output_var.getHostTensorData()
            
            # Get the logits for the last token
            last_token_logits = logits[-1, :] if len(logits.shape) > 1 else logits
            
            if do_sample:
                next_token = self._sample_token(last_token_logits, temperature, top_p)
            else:
                # Greedy decoding
                next_token = int(np.argmax(last_token_logits))
            
            # Stop if we hit the end-of-sequence token
            if next_token == self.tokenizer.eos_token_id:
                break
                
            generated_tokens.append(next_token)
        
        # Decode the generated text
        full_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        response_text = full_text[len(prompt):]
        
        return response_text

    def chat_completion(self, 
                       messages: List[Dict[str, str]], 
                       max_new_tokens: int = 100, 
                       temperature: float = 0.7,
                       top_p: float = 0.9) -> str:
        """
        Complete a chat conversation with multiple messages
        """
        # Format the conversation
        prompt = self.format_conversation(messages)
        
        return self.generate_response(
            prompt, 
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p
        )

    def format_conversation(self, messages: List[Dict[str, str]]) -> str:
        """
        Format conversation messages according to the model's expected format
        """
        formatted = ""
        for message in messages:
            role = message["role"]
            content = message["content"]
            formatted += f"{role.capitalize()}: {content}\n"
        formatted += "Assistant:"
        return formatted

    def close(self):
        """Clean up the session"""
        if hasattr(self, 'session'):
            self.interpreter.releaseSession(self.session)

# Example usage
def main():
    model_path = "path/to/your/model.mnn"  # Update this path
    
    try:
        chat = AdvancedMNNChat(model_path, tokenizer_name="microsoft/DialoGPT-medium")
        
        # Multi-turn conversation example
        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant that provides concise and accurate answers."
            },
            {
                "role": "user",
                "content": "What is quantum computing?"
            },
            {
                "role": "assistant",
                "content": "Quantum computing is a type of computation that harnesses the collective properties of quantum states, such as superposition, interference, and entanglement, to perform calculations. Unlike classical computers that use bits as the smallest unit of information, quantum computers use quantum bits or qubits."
            },
            {
                "role": "user",
                "content": "Can you give me a simple example of where quantum computing might be useful?"
            }
        ]
        
        response = chat.chat_completion(
            messages=messages,
            temperature=0.5,
            max_new_tokens=150
        )
        
        print(f"Response: {response}")
        
        chat.close()
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have a valid MNN model file and the required dependencies installed.")

if __name__ == "__main__":
    main()
```

## Streaming Response Implementation

Here's how to implement streaming responses with MNN:

```python
import numpy as np
import MNN
from transformers import AutoTokenizer
from typing import Dict, List, Any, Callable

class StreamingMNNChat:
    def __init__(self, model_path: str, tokenizer_name: str = "gpt2"):
        # Load the MNN model
        self.interpreter = MNN.Interpreter(model_path)
        config = MNN.MNNForwardType.CPU
        self.session = self.interpreter.createSession(config)
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def stream_response(self, 
                       prompt: str, 
                       max_new_tokens: int = 100, 
                       temperature: float = 0.7,
                       callback: Callable[[str], None] = None) -> str:
        """
        Generate and stream response tokens as they are produced
        """
        # Tokenize the input
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=True)[0].numpy().tolist()
        generated_tokens = input_ids[:]
        full_response = ""
        
        for i in range(max_new_tokens):
            # Prepare input tensor
            input_tensor = MNN.Tensor(
                (1, len(generated_tokens)), 
                MNN.Halide_Type_Int,
                np.array([generated_tokens]).astype(np.int32), 
                MNN.Tensor_DimensionType_Caffe
            )
            
            # Copy to model's input
            input_var = self.interpreter.getSessionInput(self.session, None)
            input_var.copyFromHostTensor(input_tensor)
            
            # Run the model
            self.interpreter.runSession(self.session)
            
            # Get the output logits
            output_var = self.interpreter.getSessionOutput(self.session, None)
            logits = output_var.getHostTensorData()
            
            # Get the logits for the last token
            last_token_logits = logits[-1, :] if len(logits.shape) > 1 else logits
            
            # Apply temperature and sample next token
            last_token_logits = last_token_logits / temperature
            probs = np.exp(last_token_logits) / np.sum(np.exp(last_token_logits))
            next_token = int(np.random.choice(len(probs), p=probs))
            
            # Stop if we hit the end-of-sequence token
            if next_token == self.tokenizer.eos_token_id:
                break
            
            generated_tokens.append(next_token)
            
            # Decode just the new token to get the text
            new_token_text = self.tokenizer.decode([next_token], skip_special_tokens=True)
            
            # In a real streaming implementation, you would call a callback
            if callback:
                callback(new_token_text)
            else:
                print(new_token_text, end='', flush=True)
            
            full_response += new_token_text
        
        return full_response

    def close(self):
        """Clean up the session"""
        if hasattr(self, 'session'):
            self.interpreter.releaseSession(self.session)

def token_callback(token_text: str):
    """Example callback function for streaming"""
    print(token_text, end='', flush=True)

# Example usage
def main():
    model_path = "path/to/your/model.mnn"  # Update this path
    
    try:
        chat = StreamingMNNChat(model_path, tokenizer_name="microsoft/DialoGPT-medium")
        
        print("Streaming response:")
        response = chat.stream_response(
            "Explain how neural networks work in 3 sentences.",
            max_new_tokens=100,
            temperature=0.8,
            callback=token_callback
        )
        print(f"\n\nFull response: {response}")
        
        chat.close()
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
```

## Model Conversion for MNN

To use your LLM with MNN, you need to convert it from its original format (e.g., PyTorch, TensorFlow) to MNN format:

```bash
# First install required conversion tools
pip install transformers torch onnx

# Convert a HuggingFace model to ONNX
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
# This command is typically run from the MNN build directory
./MNNConvert -f ONNX --modelFile model.onnx --MNNModel model.mnn --bizCode biz
```

## Best Practices for MNN LLM Implementation

1. **Model Optimization**: Use quantization to reduce model size and improve inference speed on mobile devices.

2. **Memory Management**: Properly manage MNN sessions and tensors to avoid memory leaks.

3. **Efficient Tokenization**: Cache tokenizer objects for reuse across multiple requests.

4. **Hardware Acceleration**: Utilize GPU or NPU support when available on the target device.

5. **Context Length Management**: Be mindful of the maximum sequence length supported by your model.

6. **Error Handling**: Implement proper error handling for model loading and inference failures.

7. **Performance Monitoring**: Monitor inference time and memory usage to optimize your implementation.

For information about using agents with MNN, see the [Qwen Agents Guide](qwen_agents_guide.md). For information about using MCP with MNN implementations, see the [MCP Usage Guide](mcp_usage_guide.md).