# MNN LLM Agents Guide

This guide provides detailed examples of how to create and use agents with MNN (Mobile Neural Network) for on-device LLM inference. MNN agents are capable of performing complex multi-step tasks by leveraging tools and maintaining context locally on the device.

## Understanding MNN Agents

MNN agents work by:
1. Receiving a task from the user
2. Breaking the task into smaller steps
3. Using available tools to execute each step
4. Maintaining context throughout the process using on-device inference
5. Returning a final response to the user

## Basic Agent Implementation

Here's a simple example of an MNN agent:

```python
import numpy as np
import MNN
from transformers import AutoTokenizer
from typing import Dict, List, Any
import json

class MNNLLMAgent:
    def __init__(self, model_path: str, tokenizer_name: str = "gpt2"):
        # Load the MNN model
        self.interpreter = MNN.Interpreter(model_path)
        config = MNN.MNNForwardType.CPU
        self.session = self.interpreter.createSession(config)
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def _run_model_inference(self, prompt: str, max_new_tokens: int = 100) -> str:
        """Run inference on the MNN model to generate a response"""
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

    def run_task(self, task: str) -> str:
        """Run a simple task with the MNN agent"""
        prompt = f"User: {task}\nAssistant:"
        
        response = self._run_model_inference(prompt, max_new_tokens=150)
        return response

# Example usage
def main():
    agent = MNNLLMAgent(model_path="path/to/your/model.mnn", tokenizer_name="microsoft/DialoGPT-medium")
    result = agent.run_task("What is the weather like in Beijing today?")
    print(result)

if __name__ == "__main__":
    main()
```

## Advanced Agent with Tool Integration

Here's a more sophisticated agent that can use multiple tools on-device:

```python
import numpy as np
import MNN
from transformers import AutoTokenizer
from typing import Dict, List, Any, Callable
import json
import datetime

class AdvancedMNNLLMAgent:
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
        self.tool_registry = {}
        self._register_default_tools()
    
    def _register_default_tools(self):
        """Register default tools available to the agent"""
        self.register_tool("get_current_time", self._get_current_time, 
                          "Get the current time", {})
        self.register_tool("calculate", self._perform_calculation, 
                          "Perform mathematical calculations", {
                              "type": "object",
                              "properties": {
                                  "expression": {"type": "string", "description": "Mathematical expression to evaluate"}
                              },
                              "required": ["expression"]
                          })
    
    def register_tool(self, name: str, func: Callable, description: str, parameters: Dict):
        """Register a function as a tool the agent can use"""
        self.tool_registry[name] = {
            "function": func,
            "description": description,
            "parameters": parameters
        }
    
    def _get_current_time(self) -> str:
        """Get current time"""
        return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    def _perform_calculation(self, expression: str) -> str:
        """Perform a mathematical calculation"""
        try:
            # Note: In a real implementation, use a safe evaluation method
            # This is just an example - never use eval in production
            result = eval(expression)
            return f"Result: {result}"
        except Exception as e:
            return f"Error in calculation: {str(e)}"
    
    def _run_model_inference(self, prompt: str, max_new_tokens: int = 100) -> str:
        """Run inference on the MNN model to generate a response"""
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

    def _parse_for_tool_calls(self, text: str) -> List[Dict]:
        """Attempt to parse the model output for tool calls (simplified approach)"""
        # This is a simplified approach - in a real implementation, you'd use more
        # sophisticated parsing based on how your model was trained to format tool calls
        tool_calls = []
        
        # Look for a specific pattern indicating tool usage
        if "[TOOL_CALL]" in text:
            # In a real implementation, this would parse structured tool calls
            # For example purposes, we'll just detect when tools might be called
            # and return a mock tool call for demonstration
            tool_calls.append({
                "name": "get_current_time",
                "arguments": {}
            })
        
        return tool_calls

    def execute_tool(self, tool_name: str, arguments: Dict) -> str:
        """Execute a registered tool with given arguments"""
        if tool_name not in self.tool_registry:
            return f"Error: Tool {tool_name} not found"
        
        try:
            func = self.tool_registry[tool_name]["function"]
            result = func(**arguments)
            return json.dumps(result)
        except Exception as e:
            return f"Error executing tool {tool_name}: {str(e)}"

    def run_task(self, task: str, max_steps: int = 5) -> str:
        """Run a task with the MNN agent, allowing for tool usage"""
        # Initial prompt with task
        conversation_history = f"User: {task}\nAssistant:"
        
        for step in range(max_steps):
            response = self._run_model_inference(conversation_history, max_new_tokens=100)
            conversation_history += response
            
            # Check if any tools need to be called (simplified detection)
            tool_calls = self._parse_for_tool_calls(response)
            
            if tool_calls:
                for tool_call in tool_calls:
                    tool_name = tool_call["name"]
                    arguments = tool_call.get("arguments", {})
                    
                    # Execute the tool
                    tool_result = self.execute_tool(tool_name, arguments)
                    
                    # Add tool result to conversation history
                    conversation_history += f"\nTool Result ({tool_name}): {tool_result}\nAssistant:"
                    
                    # Get final response based on tool result
                    final_response = self._run_model_inference(conversation_history, max_new_tokens=100)
                    return final_response
            else:
                # No tools called, return the response
                return response
        
        return conversation_history

# Example usage with custom tools
def search_web(query: str) -> Dict[str, Any]:
    """A mock search function - in practice, this could connect to an offline search"""
    # This is a placeholder - implement actual search functionality
    return {
        "results": [
            {
                "title": f"Search results for '{query}'",
                "summary": "This is a mock search result for demonstration purposes."
            }
        ]
    }

def get_stock_price(symbol: str) -> Dict[str, Any]:
    """A mock function to get stock prices - connect to real financial API in practice"""
    return {
        "symbol": symbol,
        "price": 150.25,
        "currency": "USD"
    }

def main():
    agent = AdvancedMNNLLMAgent(
        model_path="path/to/your/model.mnn", 
        tokenizer_name="microsoft/DialoGPT-medium"
    )
    
    # Register additional tools
    agent.register_tool(
        name="search_web",
        func=search_web,
        description="Search the web for information",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query"
                }
            },
            "required": ["query"]
        }
    )
    
    agent.register_tool(
        name="get_stock_price",
        func=get_stock_price,
        description="Get the current stock price for a given symbol",
        parameters={
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "Stock symbol (e.g. AAPL, GOOGL)"
                }
            },
            "required": ["symbol"]
        }
    )
    
    # Run a task that requires tool usage
    result = agent.run_task("What time is it now?")
    print(result)

if __name__ == "__main__":
    main()
```

## Best Practices for MNN Agents

1. **Define Clear Tools**: Ensure each tool has a clear purpose and well-defined parameters
2. **Handle Errors Gracefully**: Implement proper error handling for both model inference and tool execution
3. **Limit Execution Steps**: Set a maximum number of steps to prevent infinite loops
4. **Validate Inputs**: Sanitize and validate any inputs before using them in model inference
5. **Maintain Context**: Keep track of conversation history to provide coherent responses
6. **Optimize Performance**: Consider model size, inference speed, and memory usage when designing agents

## Common Use Cases

- Customer support automation
- Data extraction and processing
- Content generation
- Task automation
- Information retrieval

For examples using the MNN framework for more sophisticated agent implementations, see the [MNN Agent Framework Usage](qwen_agent_framework_usage.md) guide. For more examples of using MNN for direct LLM inference, see the [MNN LLM Examples](qwen3_api_examples.md) guide.