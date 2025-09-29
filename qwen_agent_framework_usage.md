# Using the MNN Agent Framework

This guide shows how to create agents that interact with local LLMs using the MNN (Mobile Neural Network) framework for on-device inference.

## Installation

First, install the required packages:

```bash
pip install mnn transformers torch numpy
```

## Basic Agent Example

Here's how to create a basic agent using local MNN inference:

```python
import numpy as np
import MNN
from transformers import AutoTokenizer
from typing import Dict, List, Any
import json

class MNNBasicAgent:
    def __init__(self, model_path: str, tokenizer_name: str = "gpt2"):
        # Load the MNN model
        self.interpreter = MNN.Interpreter(model_path)
        config = MNN.MNNForwardType.CPU
        self.session = self.interpreter.createSession(config)
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def _run_inference(self, prompt: str, max_new_tokens: int = 100) -> str:
        """Run inference on the MNN model"""
        # Tokenize the input
        inputs = self.tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=True)
        input_ids = inputs[0].numpy().astype(np.int32).tolist()
        
        generated_tokens = input_ids[:]
        
        for _ in range(max_new_tokens):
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
            
            # Get the output
            output_var = self.interpreter.getSessionOutput(self.session, None)
            logits = output_var.getHostTensorData()
            
            # Get the logits for the last token
            last_token_logits = logits[-1, :] if len(logits.shape) > 1 else logits
            
            # Sample next token
            last_token_logits = last_token_logits / 0.7  # Apply temperature
            probs = np.exp(last_token_logits) / np.sum(np.exp(last_token_logits))
            next_token = int(np.random.choice(len(probs), p=probs))
            
            # Stop if we hit the end-of-sequence token
            if next_token == self.tokenizer.eos_token_id:
                break
                
            generated_tokens.append(next_token)
        
        # Decode the full sequence
        full_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        # Extract only the newly generated part
        response_text = full_text[len(prompt):]
        
        return response_text

    def run_query(self, query: str) -> str:
        """Run a query with the agent"""
        prompt = f"User: {query}\nAssistant:"
        return self._run_inference(prompt, max_new_tokens=150)

# Simple function to be used as a tool
def get_weather(location: str) -> str:
    """Get weather information for a location"""
    # This is a mock implementation
    return f"The weather in {location} is sunny with a temperature of 22°C."

# Example usage
def main():
    agent = MNNBasicAgent(model_path="path/to/your/model.mnn", tokenizer_name="microsoft/DialoGPT-medium")
    
    # Example query
    result = agent.run_query("What's the weather like in Beijing?")
    print(result)

if __name__ == "__main__":
    main()
```

## More Complex Agent with Multiple Tools

Here's a more sophisticated example using local MNN inference with tools:

```python
import numpy as np
import MNN
from transformers import AutoTokenizer
from typing import Dict, List, Any
import json
import datetime
import requests
from urllib.parse import urlencode

class MNNFrameworkAgent:
    def __init__(self, model_path: str, tokenizer_name: str = "gpt2", max_context_length: int = 2048):
        # Load the MNN model
        self.interpreter = MNN.Interpreter(model_path)
        config = MNN.MNNForwardType.CPU
        self.session = self.interpreter.createSession(config)
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.max_context_length = max_context_length
        
        # Register tools
        self.tools = {
            "get_current_time": {
                "function": self._get_current_time,
                "description": "Get the current time and date",
                "parameters": {}
            },
            "calculate": {
                "function": self._perform_calculation,
                "description": "Perform mathematical calculations",
                "parameters": {
                    "expression": {"type": "string", "description": "Mathematical expression to evaluate"}
                }
            }
        }
    
    def _get_current_time(self) -> str:
        """Get current time"""
        return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    def _perform_calculation(self, expression: str) -> str:
        """Perform a mathematical calculation"""
        try:
            # Note: In a real implementation, use a safe evaluation method
            result = eval(expression)
            return f"Result: {result}"
        except Exception as e:
            return f"Error in calculation: {str(e)}"
    
    def _run_inference(self, prompt: str, max_new_tokens: int = 100) -> str:
        """Run inference on the MNN model"""
        # Tokenize the input
        inputs = self.tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=True)
        input_ids = inputs[0].numpy().astype(np.int32).tolist()
        
        # Limit context length
        if len(input_ids) > self.max_context_length - max_new_tokens:
            input_ids = input_ids[-(self.max_context_length - max_new_tokens):]
        
        generated_tokens = input_ids[:]
        
        for _ in range(max_new_tokens):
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
            
            # Get the output
            output_var = self.interpreter.getSessionOutput(self.session, None)
            logits = output_var.getHostTensorData()
            
            # Get the logits for the last token
            last_token_logits = logits[-1, :] if len(logits.shape) > 1 else logits
            
            # Sample next token
            last_token_logits = last_token_logits / 0.7  # Apply temperature
            probs = np.exp(last_token_logits) / np.sum(np.exp(last_token_logits))
            next_token = int(np.random.choice(len(probs), p=probs))
            
            # Stop if we hit the end-of-sequence token
            if next_token == self.tokenizer.eos_token_id:
                break
                
            generated_tokens.append(next_token)
        
        # Decode the full sequence
        full_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        # Extract only the newly generated part
        response_text = full_text[len(prompt):]
        
        return response_text

    def run_task(self, task: str) -> str:
        """Run a task using the MNN framework with tools"""
        prompt = f"Task: {task}\n\nYou are an assistant that can use tools to help complete tasks. Available tools:\n"
        
        for tool_name, tool_info in self.tools.items():
            prompt += f"- {tool_name}: {tool_info['description']}\n"
        
        prompt += f"\nAssistant:"
        
        response = self._run_inference(prompt, max_new_tokens=200)
        
        # For demonstration, we'll just return the response
        # In a real implementation, you would parse the response to determine
        # if any tools should be called and then execute them
        return response

# Example usage of the framework
def main():
    # Create an instance of our agent
    agent = MNNFrameworkAgent(
        model_path="path/to/your/model.mnn", 
        tokenizer_name="microsoft/DialoGPT-medium"
    )
    
    # Example tasks
    tasks = [
        "What time is it now?",
        "Calculate 15 * 24"
    ]
    
    for task in tasks:
        print(f"\nTask: {task}")
        result = agent.run_task(task)
        print(f"Result: {result}")

if __name__ == "__main__":
    main()
```

## Custom Agent Implementation

The MNN framework also allows creating more customized agents:

```python
import numpy as np
import MNN
from transformers import AutoTokenizer
from typing import Dict, List, Any
import json
import datetime

class CustomMNNLLMAgent:
    def __init__(self, model_path: str, tokenizer_name: str = "gpt2", name: str = "CustomAgent"):
        self.name = name
        
        # Load the MNN model
        self.interpreter = MNN.Interpreter(model_path)
        config = MNN.MNNForwardType.CPU
        self.session = self.interpreter.createSession(config)
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Set up conversation memory
        self.conversation_history = []
        
        # Register custom tools
        self.tool_registry = {}
        self._register_default_tools()

    def _register_default_tools(self):
        """Register default tools"""
        self.register_tool(
            name="get_current_time",
            func=self._get_current_time,
            description="Get the current time and date",
            parameters={}
        )
        self.register_tool(
            name="get_day_of_week",
            func=self._get_day_of_week,
            description="Get the current day of the week",
            parameters={}
        )

    def register_tool(self, name: str, func: callable, description: str, parameters: Dict):
        """Register a function as a tool"""
        self.tool_registry[name] = {
            "function": func,
            "description": description,
            "parameters": parameters
        }

    def _get_current_time(self) -> str:
        """Get current time"""
        return datetime.datetime.now().strftime("%H:%M:%S")

    def _get_day_of_week(self) -> str:
        """Get current day of the week"""
        return datetime.datetime.now().strftime("%A")

    def _run_inference(self, prompt: str, max_new_tokens: int = 100) -> str:
        """Run inference on the MNN model"""
        # Tokenize the input
        inputs = self.tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=True)
        input_ids = inputs[0].numpy().astype(np.int32).tolist()
        
        generated_tokens = input_ids[:]
        
        for _ in range(max_new_tokens):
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
            
            # Get the output
            output_var = self.interpreter.getSessionOutput(self.session, None)
            logits = output_var.getHostTensorData()
            
            # Get the logits for the last token
            last_token_logits = logits[-1, :] if len(logits.shape) > 1 else logits
            
            # Sample next token
            last_token_logits = last_token_logits / 0.7  # Apply temperature
            probs = np.exp(last_token_logits) / np.sum(np.exp(last_token_logits))
            next_token = int(np.random.choice(len(probs), p=probs))
            
            # Stop if we hit the end-of-sequence token
            if next_token == self.tokenizer.eos_token_id:
                break
                
            generated_tokens.append(next_token)
        
        # Decode the full sequence
        full_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        # Extract only the newly generated part
        response_text = full_text[len(prompt):]
        
        return response_text

    def process_request(self, user_input: str) -> str:
        """Process a user request using the agent"""
        # Add to conversation history
        self.conversation_history.append({"role": "user", "content": user_input})
        
        # Create context for the model
        context = ""
        for msg in self.conversation_history:
            context += f"{msg['role'].capitalize()}: {msg['content']}\n"
        context += "Assistant:"
        
        # Generate response
        response = self._run_inference(context, max_new_tokens=150)
        
        # Add response to history
        self.conversation_history.append({"role": "assistant", "content": response})
        
        return response

# Example usage
def main():
    agent = CustomMNNLLMAgent(
        model_path="path/to/your/model.mnn",
        tokenizer_name="microsoft/DialoGPT-medium",
        name="MyCustomAgent"
    )
    
    result = agent.process_request("Hello, can you demonstrate your capabilities?")
    print(result)

if __name__ == "__main__":
    main()
```

## Working with MCP (Model Context Protocol) and MNN

The MNN framework can integrate with MCP for accessing external resources:

```python
import numpy as np
import MNN
from transformers import AutoTokenizer
from typing import Dict, List, Any
import json
import requests

class MNNMCPAgent:
    def __init__(self, model_path: str, tokenizer_name: str = "gpt2"):
        # Load the MNN model
        self.interpreter = MNN.Interpreter(model_path)
        config = MNN.MNNForwardType.CPU
        self.session = self.interpreter.createSession(config)
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # MCP-enabled tools
        self.mcp_tools = {
            "web_search": self._web_search,
            "get_page_content": self._get_page_content
        }

    def _web_search(self, query: str) -> Dict:
        """Mock web search function - in practice, this would use offline search or a local index"""
        # This is a placeholder implementation
        return {
            "results": [
                {"title": f"Search results for '{query}'", "url": "https://example.com", "summary": "No results found in offline search."}
            ]
        }

    def _get_page_content(self, url: str) -> Dict:
        """Mock function to get page content - in practice, this would work with cached/local content"""
        return {"content": f"Content of {url} would appear here in a real implementation."}

    def _run_inference(self, prompt: str, max_new_tokens: int = 100) -> str:
        """Run inference on the MNN model"""
        # Tokenize the input
        inputs = self.tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=True)
        input_ids = inputs[0].numpy().astype(np.int32).tolist()
        
        generated_tokens = input_ids[:]
        
        for _ in range(max_new_tokens):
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
            
            # Get the output
            output_var = self.interpreter.getSessionOutput(self.session, None)
            logits = output_var.getHostTensorData()
            
            # Get the logits for the last token
            last_token_logits = logits[-1, :] if len(logits.shape) > 1 else logits
            
            # Sample next token
            last_token_logits = last_token_logits / 0.7  # Apply temperature
            probs = np.exp(last_token_logits) / np.sum(np.exp(last_token_logits))
            next_token = int(np.random.choice(len(probs), p=probs))
            
            # Stop if we hit the end-of-sequence token
            if next_token == self.tokenizer.eos_token_id:
                break
                
            generated_tokens.append(next_token)
        
        # Decode the full sequence
        full_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        # Extract only the newly generated part
        response_text = full_text[len(prompt):]
        
        return response_text

    def run_with_mcp(self, user_input: str) -> str:
        """Run with MCP-enabled tools"""
        prompt = f"User: {user_input}\n\nYou have access to these MCP tools: web_search, get_page_content. Use them if needed.\n\nAssistant:"
        
        response = self._run_inference(prompt, max_new_tokens=200)
        return response

# Example usage
def main():
    agent = MNNMCPAgent(
        model_path="path/to/your/model.mnn",
        tokenizer_name="microsoft/DialoGPT-medium"
    )
    
    result = agent.run_with_mcp("Search for information about quantum computing")
    print(result)

if __name__ == "__main__":
    main()
```

## Best Practices with MNN Framework

1. **Optimize Model Size**: Use quantized models to reduce memory usage and improve inference speed
2. **Implement Proper Error Handling**: Handle model loading failures and inference errors gracefully
3. **Manage Context Length**: Monitor and manage conversation history to avoid exceeding model context limits
4. **Use Efficient Tokenization**: Cache tokenizer objects and reuse them for multiple requests
5. **Consider Hardware Acceleration**: Utilize GPU or NPU when available for faster inference
6. **Secure Tool Execution**: Validate parameters and implement safe execution for any tools that interact with the system

For the most accurate and up-to-date examples, refer to the MNN documentation and examples in the MNN repository: https://github.com/alibaba/MNN