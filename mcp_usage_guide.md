# Model Context Protocol (MCP) Usage Guide with MNN

This guide explains how to use the Model Context Protocol (MCP) with Python to connect to external tools and resources when using MNN (Mobile Neural Network) for on-device LLM inference. MCP enables secure, standardized communication between AI models and external systems.

## What is MCP?

Model Context Protocol (MCP) is a standardized protocol that allows AI models to securely interact with external tools, data sources, and services. It provides:

- Standardized tool interfaces
- Secure access to external resources
- Improved context management
- Seamless integration with various systems

## Setting Up MCP with MNN

To use MCP with MNN, you'll typically implement tools locally that the on-device model can access through standard function calls, since MNN runs inference entirely on-device and doesn't make network calls.

### Basic MCP Configuration with MNN

Here's an example using Python to implement an MCP client with MNN:

```python
import numpy as np
import MNN
from transformers import AutoTokenizer
from typing import Dict, Any, List
import json
import sqlite3
import os

class MNNMCPClient:
    def __init__(self, model_path: str, tokenizer_name: str = "gpt2"):
        # Load the MNN model
        self.interpreter = MNN.Interpreter(model_path)
        config = MNN.MNNForwardType.CPU
        self.session = self.interpreter.createSession(config)
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Initialize tools
        self.tools = {
            "query_database": self._query_database,
            "perform_calculation": self._perform_calculation,
            "get_calendar_info": self._get_calendar_info,
            "manage_files": self._manage_files
        }
    
    def _query_database(self, query: str) -> Dict[str, Any]:
        """Execute a SQL query against a local database"""
        # This is a mock implementation
        # In a real implementation, you'd connect to an actual local database
        print(f"Executing query: {query}")
        return {
            "results": [
                {"id": 1, "name": "John Doe", "email": "john@example.com"},
                {"id": 2, "name": "Jane Smith", "email": "jane@example.com"}
            ],
            "status": "success"
        }

    def _perform_calculation(self, expression: str) -> Dict[str, Any]:
        """Perform mathematical calculations"""
        try:
            # Note: In a real implementation, use a safe evaluation method like simpleeval
            result = eval(expression)  # This is only for demonstration
            return {"result": result, "status": "success"}
        except Exception as e:
            return {"error": str(e), "status": "error"}

    def _get_calendar_info(self, action: str, **kwargs) -> Dict[str, Any]:
        """Get calendar-related information"""
        import datetime
        
        if action == "current_date":
            return {
                "date": datetime.datetime.now().strftime("%Y-%m-%d"),
                "day_of_week": datetime.datetime.now().strftime("%A"),
                "status": "success"
            }
        elif action == "schedule":
            return {
                "message": f"Scheduled event for {kwargs.get('date')} at {kwargs.get('time')}",
                "status": "success"
            }
        else:
            return {"error": f"Unsupported calendar action: {action}", "status": "error"}

    def _manage_files(self, operation: str, path: str, content: str = None) -> Dict[str, Any]:
        """Manage files in local storage"""
        if operation == "read":
            try:
                with open(path, 'r') as f:
                    content = f.read()
                return {
                    "content": content,
                    "status": "success"
                }
            except FileNotFoundError:
                return {"error": f"File not found: {path}", "status": "error"}
        elif operation == "write":
            try:
                with open(path, 'w') as f:
                    f.write(content or "")
                return {
                    "message": f"Successfully wrote to {path}",
                    "status": "success"
                }
            except Exception as e:
                return {"error": str(e), "status": "error"}
        else:
            return {"error": f"Unsupported file operation: {operation}", "status": "error"}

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

    def call_tool(self, tool_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Call an MCP tool with the specified parameters"""
        if tool_name not in self.tools:
            return {"error": f"Tool {tool_name} not found", "status": "error"}
        
        tool_func = self.tools[tool_name]
        try:
            result = tool_func(**params)
            return result
        except Exception as e:
            return {"error": str(e), "status": "error"}

# Example usage
def main():
    # Initialize the MCP client with MNN
    mcp_client = MNNMCPClient(
        model_path="path/to/your/model.mnn", 
        tokenizer_name="microsoft/DialoGPT-medium"
    )
    
    # Example: Request to access database tool
    result = mcp_client.call_tool(
        tool_name="query_database", 
        params={
            "query": "SELECT * FROM users LIMIT 5"
        }
    )
    
    print(f"MCP result: {json.dumps(result, indent=2)}")

if __name__ == "__main__":
    main()
```

## MCP Configuration for MNN Integration

MCP tools for MNN implementations are defined as local functions that can be called by the on-device model:

```json
{
  "version": "1.0",
  "tools": [
    {
      "name": "local_database_query",
      "description": "Execute SQL queries against the local database",
      "parameters": {
        "type": "object",
        "properties": {
          "query": {
            "type": "string",
            "description": "SQL query to execute"
          }
        },
        "required": ["query"]
      },
      "implementation": "local_function"
    },
    {
      "name": "perform_calculation",
      "description": "Perform mathematical calculations",
      "parameters": {
        "type": "object",
        "properties": {
          "expression": {
            "type": "string",
            "description": "Mathematical expression to evaluate"
          }
        },
        "required": ["expression"]
      },
      "implementation": "local_function"
    },
    {
      "name": "file_operations",
      "description": "Access files in the local file system",
      "parameters": {
        "type": "object",
        "properties": {
          "operation": {
            "type": "string",
            "enum": ["read", "write", "list"],
            "description": "Operation to perform"
          },
          "path": {
            "type": "string",
            "description": "File path"
          },
          "content": {
            "type": "string",
            "description": "Content to write (for write operations)"
          }
        },
        "required": ["operation", "path"]
      },
      "implementation": "local_function"
    }
  ]
}
```

## Integration with MNN LLM

To use MCP with MNN, you'll need to structure your requests so the local model can understand when to call local tools:

```python
import numpy as np
import MNN
from transformers import AutoTokenizer
from typing import Dict, List, Any
import json

class MNNMCPIntegrator:
    def __init__(self, model_path: str, tokenizer_name: str = "gpt2"):
        # Load the MNN model
        self.interpreter = MNN.Interpreter(model_path)
        config = MNN.MNNForwardType.CPU
        self.session = self.interpreter.createSession(config)
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # MCP tools
        self.tools = {
            'search_web': self._search_local_knowledge_base,
            'calculate': self._calculate_expression,
            'get_stock_price': self._get_mock_stock_price,
        }
    
    def _search_local_knowledge_base(self, query: str) -> Dict[str, Any]:
        """Mock search function using local knowledge"""
        # In a real implementation, this would search a local knowledge base
        return {
            "results": [
                {
                    "title": f"Local search results for '{query}'",
                    "summary": "This is a mock search result from the local knowledge base."
                }
            ]
        }

    def _calculate_expression(self, expression: str) -> Dict[str, Any]:
        """Calculate a mathematical expression"""
        try:
            # Note: In a real implementation, use a safe evaluation method
            result = eval(expression)
            return {
                "result": result,
                "expression": expression
            }
        except Exception as e:
            return {
                "error": str(e),
                "expression": expression
            }

    def _get_mock_stock_price(self, symbol: str) -> Dict[str, Any]:
        """Mock function to get stock prices"""
        return {
            "symbol": symbol,
            "price": 150.25,
            "currency": "USD"
        }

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

    def call_mcp_with_mnn(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        """Process messages using MNN with MCP tools available"""
        # Format messages for the model
        prompt = ""
        for msg in messages:
            role = msg['role']
            content = msg['content']
            prompt += f"{role.capitalize()}: {content}\n"
        prompt += "Assistant:"
        
        # Generate response
        response = self._run_inference(prompt, max_new_tokens=200)
        
        # In a real implementation, you would parse the response to see if
        # any tools need to be called, then call them and return results
        return {
            "response": response,
            "tool_calls": [],  # In a real implementation, this would be populated if tools were called
            "status": "success"
        }

# Example usage
def main():
    client = MNNMCPIntegrator(
        model_path="path/to/your/model.mnn",
        tokenizer_name="microsoft/DialoGPT-medium"
    )
    
    # Prepare the user message
    messages = [
        {
            "role": "user",
            "content": "Please calculate 15 * 24"
        }
    ]
    
    # Call MNN with MCP tools
    response = client.call_mcp_with_mnn(messages)
    
    print(json.dumps(response, indent=2))

if __name__ == "__main__":
    main()
```

## Security Considerations

When using MCP with MNN:

1. **Local Access Only**: Since MNN runs on-device, MCP tools only have access to local resources
2. **Input Validation**: Always validate all inputs before passing them to local tools
3. **Sandboxed Tools**: Implement tools in a way that limits their system access
4. **Monitoring**: Monitor tool usage for unusual patterns

## Best Practices

1. **Define Clear Interfaces**: Ensure MCP tools have well-defined inputs and outputs
2. **Secure by Default**: Limit tool access to only necessary resources
3. **Error Handling**: Implement proper error handling for MCP communications
4. **Documentation**: Document all MCP tools and their parameters clearly
5. **Testing**: Test MCP integrations thoroughly with various inputs and edge cases

## Real-World Example: Local Database Integration

Here's a more complete example of connecting MNN to a local database through MCP:

```python
import numpy as np
import MNN
from transformers import AutoTokenizer
from typing import Dict, List, Any
import sqlite3
import os
from datetime import datetime

class LocalDatabaseMCPServer:
    """A MCP server implementation for local database access with MNN"""
    def __init__(self, model_path: str, tokenizer_name: str = "gpt2", db_path: str = "local.db"):
        # Load the MNN model
        self.interpreter = MNN.Interpreter(model_path)
        config = MNN.MNNForwardType.CPU
        self.session = self.interpreter.createSession(config)
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.db_path = db_path
        self._init_database()
    
    def _init_database(self):
        """Initialize the local database with sample data"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create a sample table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Insert sample data
        sample_users = [
            ("John Doe", "john@example.com"),
            ("Jane Smith", "jane@example.com"),
            ("Bob Johnson", "bob@example.com")
        ]
        
        cursor.executemany(
            "INSERT OR IGNORE INTO users (name, email) VALUES (?, ?)", 
            sample_users
        )
        
        conn.commit()
        conn.close()
    
    def _query_database(self, query: str) -> Dict[str, Any]:
        """Execute a SQL query against the local database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        try:
            cursor.execute(query)
            rows = cursor.fetchall()
            columns = [description[0] for description in cursor.description]
            
            # Convert to list of dictionaries
            results = []
            for row in rows:
                results.append(dict(zip(columns, row)))
            
            response_data = {
                "results": results,
                "status": "success"
            }
        except Exception as e:
            response_data = {
                "error": str(e),
                "status": "error"
            }
        finally:
            conn.close()
        
        return response_data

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

    def process_query(self, user_query: str) -> str:
        """Process a user query that might require database access"""
        # In a real implementation, you would parse the user query to determine
        # if database access is needed, then call the appropriate tools
        response = self._run_inference(
            f"User: {user_query}\n\nYou can access a local database if needed. Available tool: query_database.\n\nAssistant:",
            max_new_tokens=200
        )
        
        return response

# Example usage
def main():
    server = LocalDatabaseMCPServer(
        model_path="path/to/your/model.mnn",
        tokenizer_name="microsoft/DialoGPT-medium"
    )
    
    # Example query that might use database access
    result = server.process_query("Show me all users in the database")
    print("Response:", result)
    
    # Direct database query
    db_result = server._query_database("SELECT * FROM users")
    print("Database query result:", json.dumps(db_result, indent=2))

if __name__ == "__main__":
    main()
```

MCP enables powerful integrations between on-device AI models and local systems using MNN. For more information about using MNN for direct inference, see the [MNN LLM Examples](qwen3_api_examples.md) guide.