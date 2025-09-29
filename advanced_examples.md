# Advanced MNN LLM Examples

This guide covers complex implementations that combine MNN agents, MCP, and local LLM inference for sophisticated on-device AI applications.

## Multi-Agent System with MCP Integration

This example demonstrates a complex system with multiple specialized agents that coordinate using MCP, all running on-device with MNN:

```python
import numpy as np
import MNN
from transformers import AutoTokenizer
from typing import Dict, List, Any, Callable
import json
import datetime

class MNNBaseAgent:
    """Base class for all MNN agents"""
    def __init__(self, name: str, model_path: str, tokenizer_name: str = "gpt2"):
        self.name = name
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

class MNNResearchAgent(MNNBaseAgent):
    """Agent specialized in research tasks"""
    def __init__(self, model_path: str, tokenizer_name: str = "gpt2"):
        super().__init__("research_agent", model_path, tokenizer_name)
    
    def research_query(self, query: str) -> str:
        prompt = f"Research the following topic: {query}\n\nProvide detailed information and insights:\n"
        return self._run_inference(prompt, max_new_tokens=200)

class MNNAnalysisAgent(MNNBaseAgent):
    """Agent specialized in data analysis"""
    def __init__(self, model_path: str, tokenizer_name: str = "gpt2"):
        super().__init__("analysis_agent", model_path, tokenizer_name)
    
    def analyze_data(self, data: str, analysis_type: str) -> str:
        prompt = f"Analyze the following data:\n{data}\n\nPerform a {analysis_type} analysis:\n"
        return self._run_inference(prompt, max_new_tokens=150)

class MNNWritingAgent(MNNBaseAgent):
    """Agent specialized in content creation"""
    def __init__(self, model_path: str, tokenizer_name: str = "gpt2"):
        super().__init__("writing_agent", model_path, tokenizer_name)
    
    def write_content(self, topic: str, style: str, length: str, research_data: str = None) -> str:
        context = f"Based on research: {research_data}\n\n" if research_data else ""
        prompt = f"{context}Write content about the topic: {topic}\n\nStyle: {style}\nLength: {length}\n\nContent:\n"
        return self._run_inference(prompt, max_new_tokens=300)

class MNNMCPCoordinator:
    """Coordinates between agents using MCP principles"""
    def __init__(self):
        self.agents = {}
    
    def register_agent(self, name: str, agent: MNNBaseAgent):
        self.agents[name] = agent
    
    def execute_workflow(self, workflow: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Execute a multi-step workflow across agents"""
        context = {}
        
        for step in workflow:
            agent_name = step["agent"]
            task = step["task"]
            
            if agent_name not in self.agents:
                return {"error": f"Agent {agent_name} not found"}
            
            agent = self.agents[agent_name]
            
            # Replace placeholders in task with context values
            for key, value in context.items():
                task = task.replace(f"{{{{{key}}}}}", str(value))
            
            # Execute the task
            if agent_name == "research_agent":
                result = agent.research_query(task)
            elif agent_name == "analysis_agent":
                result = agent.analyze_data(task, "comprehensive")
            elif agent_name == "writing_agent":
                # Extract parameters from task if needed
                result = agent.write_content(
                    topic=task,
                    style=step.get("style", "professional"),
                    length=step.get("length", "medium")
                )
            else:
                return {"error": f"Unknown agent type: {agent_name}"}
            
            # Store result in context for next steps
            context[f"{agent_name}_result"] = result
            context["last_result"] = result
        
        return context

# Example usage
def main():
    # Create coordinator
    coordinator = MNNMCPCoordinator()
    
    # Create and register agents
    # Note: Update paths to your actual MNN model files
    try:
        research_agent = MNNResearchAgent("path/to/your/model.mnn", tokenizer_name="microsoft/DialoGPT-medium")
        analysis_agent = MNNAnalysisAgent("path/to/your/model.mnn", tokenizer_name="microsoft/DialoGPT-medium")
        writing_agent = MNNWritingAgent("path/to/your/model.mnn", tokenizer_name="microsoft/DialoGPT-medium")
        
        coordinator.register_agent("research_agent", research_agent)
        coordinator.register_agent("analysis_agent", analysis_agent)
        coordinator.register_agent("writing_agent", writing_agent)
        
        # Define workflow
        workflow = [
            {
                "agent": "research_agent",
                "task": "Latest developments in quantum computing"
            },
            {
                "agent": "analysis_agent",
                "task": "{{research_agent_result}}"
            },
            {
                "agent": "writing_agent",
                "task": "Write an article about quantum computing based on this analysis: {{analysis_agent_result}}",
                "style": "educational",
                "length": "long"
            }
        ]
        
        # Execute workflow
        result = coordinator.execute_workflow(workflow)
        print("Final result:")
        print(result.get("writing_agent_result", "No result generated"))
        
    except Exception as e:
        print(f"Error initializing agents: {e}")
        print("Make sure you have valid MNN model files and the required dependencies installed.")

if __name__ == "__main__":
    main()
```

## MCP Integration with Local Services

This example shows how to integrate local services using MCP principles with MNN:

```python
import numpy as np
import MNN
from transformers import AutoTokenizer
from typing import Dict, List, Any
import json
import datetime
import os
import sqlite3

class MNNLocalServices:
    """A simulated local services provider for MCP with MNN"""
    def __init__(self):
        self.services = {
            "database": self._query_database,
            "calculator": self._perform_calculation,
            "calendar": self._get_calendar_info,
            "file_storage": self._manage_files
        }
        
        # Initialize a local database for the example
        self._init_local_db()
    
    def _init_local_db(self):
        """Initialize a local database for the example"""
        conn = sqlite3.connect("local_services.db")
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS products (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                price REAL NOT NULL
            )
        ''')
        
        # Insert sample data
        sample_products = [
            ("Product A", 29.99),
            ("Product B", 49.99),
            ("Product C", 19.99)
        ]
        
        cursor.executemany(
            "INSERT OR IGNORE INTO products (name, price) VALUES (?, ?)", 
            sample_products
        )
        
        conn.commit()
        conn.close()
    
    def _query_database(self, query: str) -> Dict[str, Any]:
        """Simulated database query function"""
        conn = sqlite3.connect("local_services.db")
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

    def _perform_calculation(self, operation: str, operands: List[float]) -> Dict[str, Any]:
        """Perform mathematical calculations"""
        try:
            if operation == "add":
                result = sum(operands)
            elif operation == "multiply":
                result = 1
                for num in operands:
                    result *= num
            elif operation == "average":
                result = sum(operands) / len(operands) if operands else 0
            else:
                return {"error": f"Unsupported operation: {operation}", "status": "error"}
            
            return {"result": result, "status": "success"}
        except Exception as e:
            return {"error": str(e), "status": "error"}

    def _get_calendar_info(self, action: str, **kwargs) -> Dict[str, Any]:
        """Get calendar-related information"""
        if action == "current_date":
            return {
                "date": datetime.datetime.now().strftime("%Y-%m-%d"),
                "day_of_week": datetime.datetime.now().strftime("%A"),
                "status": "success"
            }
        elif action == "schedule":
            return {
                "message": f"Scheduled event for {kwargs.get('date', 'TBD')} at {kwargs.get('time', 'TBD')}",
                "status": "success"
            }
        else:
            return {"error": f"Unsupported calendar action: {action}", "status": "error"}

    def _manage_files(self, operation: str, path: str, content: str = None) -> Dict[str, Any]:
        """Manage files in local storage"""
        try:
            if operation == "read":
                with open(path, 'r') as f:
                    content = f.read()
                return {
                    "content": content,
                    "status": "success"
                }
            elif operation == "write":
                with open(path, 'w') as f:
                    f.write(content or "")
                return {
                    "message": f"Successfully wrote to {path}",
                    "status": "success"
                }
            else:
                return {"error": f"Unsupported file operation: {operation}", "status": "error"}
        except Exception as e:
            return {"error": str(e), "status": "error"}

    def call_service(self, service_name: str, **params) -> Dict[str, Any]:
        """Call a local service through MCP"""
        if service_name not in self.services:
            return {"error": f"Service {service_name} not found", "status": "error"}
        
        service_func = self.services[service_name]
        return service_func(**params)

class MNNWithLocalMCP:
    """MNN client that can use local MCP services"""
    def __init__(self, model_path: str, tokenizer_name: str = "gpt2"):
        # Load the MNN model
        self.interpreter = MNN.Interpreter(model_path)
        config = MNN.MNNForwardType.CPU
        self.session = self.interpreter.createSession(config)
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.mcp_services = MNNLocalServices()
    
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

    def process_tool_calls(self, tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process tool calls from MNN and execute them via local MCP"""
        results = []
        
        for tool_call in tool_calls:
            func_name = tool_call['function']['name']
            arguments = tool_call['function']['arguments']  # Already parsed
            
            # Execute the function via MCP services
            mcp_result = self.mcp_services.call_service(func_name, **arguments)
            
            results.append({
                "tool_call_id": tool_call['id'],
                "role": "tool",
                "content": json.dumps(mcp_result)
            })
        
        return results

    def run_conversation(self, initial_prompt: str) -> str:
        """Run a full conversation with potential tool usage"""
        prompt = f"User: {initial_prompt}\n\nAvailable tools:\n"
        prompt += "- query_database: Query a local database with SQL\n"
        prompt += "- perform_calculation: Perform mathematical calculations\n"
        prompt += "- get_calendar_info: Get calendar-related information\n"
        prompt += "- manage_files: Access files in local storage\n\nAssistant:"
        
        response = self._run_inference(prompt, max_new_tokens=200)
        return response

# Example usage
def main():
    try:
        client = MNNWithLocalMCP(
            model_path="path/to/your/model.mnn",
            tokenizer_name="microsoft/DialoGPT-medium"
        )
        
        # Example 1: Query database
        result1 = client.run_conversation(
            "What products do we have in our database?"
        )
        print(f"Database query result: {result1}\n")
        
        # Example 2: Perform calculation
        result2 = client.run_conversation(
            "Calculate the average of 10, 20, 30, and 40"
        )
        print(f"Calculation result: {result2}\n")
        
        # Example 3: Get calendar info
        result3 = client.run_conversation(
            "What is today's date?"
        )
        print(f"Calendar result: {result3}")
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have valid MNN model files and the required dependencies installed.")

if __name__ == "__main__":
    main()
```

## Real-World Application: On-Device Customer Support System

This example combines all the concepts into a practical on-device customer support application:

```python
import numpy as np
import MNN
from transformers import AutoTokenizer
from typing import Dict, List, Any
import json
import datetime
import sqlite3
import os

class MNNCustomerSupportSystem:
    """A comprehensive on-device customer support system using MNN agents and local MCP"""
    def __init__(self, model_path: str, tokenizer_name: str = "gpt2"):
        # Load the MNN model
        self.interpreter = MNN.Interpreter(model_path)
        config = MNN.MNNForwardType.CPU
        self.session = self.interpreter.createSession(config)
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Initialize local knowledge base
        self._init_knowledge_base()
    
    def _init_knowledge_base(self):
        """Initialize a local knowledge base for customer support"""
        conn = sqlite3.connect("customer_support.db")
        cursor = conn.cursor()
        
        # Create tables for customer info and knowledge base
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS customers (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT,
                account_type TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS knowledge_base (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                content TEXT NOT NULL
            )
        ''')
        
        # Insert sample customer
        cursor.execute('''
            INSERT OR IGNORE INTO customers (id, name, email, account_type) 
            VALUES (?, ?, ?, ?)
        ''', ("customer_123", "John Doe", "john@example.com", "premium"))
        
        # Insert sample knowledge base articles
        kb_articles = [
            ("kb_001", "Refund Policy", 
             "Our refund policy allows returns within 30 days of purchase for a full refund. "
             "Items must be in original condition with tags attached."),
            ("kb_002", "Shipping Information", 
             "Standard shipping takes 3-5 business days. Express shipping takes 1-2 business days. "
             "Free shipping on orders over $50."),
            ("kb_003", "Account Management", 
             "You can update your account information in the 'My Account' section. "
             "To cancel your subscription, go to 'Subscription Settings'.")
        ]
        
        cursor.executemany(
            "INSERT OR IGNORE INTO knowledge_base (id, title, content) VALUES (?, ?, ?)",
            kb_articles
        )
        
        conn.commit()
        conn.close()
    
    def _search_knowledge_base(self, query: str) -> List[Dict[str, Any]]:
        """Search the local knowledge base for relevant information"""
        conn = sqlite3.connect("customer_support.db")
        cursor = conn.cursor()
        
        # Simple search (in a real implementation, use more sophisticated search)
        cursor.execute('''
            SELECT * FROM knowledge_base 
            WHERE title LIKE ? OR content LIKE ?
        ''', (f'%{query}%', f'%{query}%'))
        
        rows = cursor.fetchall()
        columns = [description[0] for description in cursor.description]
        
        results = []
        for row in rows:
            results.append(dict(zip(columns, row)))
        
        conn.close()
        return results[:3]  # Return top 3 results
    
    def _get_customer_info(self, customer_id: str) -> Dict[str, Any]:
        """Get customer information from local database"""
        conn = sqlite3.connect("customer_support.db")
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM customers WHERE id = ?', (customer_id,))
        row = cursor.fetchone()
        
        if row:
            columns = [description[0] for description in cursor.description]
            result = dict(zip(columns, row))
        else:
            result = {"error": "Customer not found"}
        
        conn.close()
        return result
    
    def _create_support_ticket(self, customer_id: str, issue: str, priority: str) -> str:
        """Create a support ticket in the local system"""
        ticket_id = f"ticket_{int(datetime.datetime.now().timestamp())}"
        
        # In a real implementation, you would store this in a database
        ticket_info = {
            "ticket_id": ticket_id,
            "customer_id": customer_id,
            "issue": issue,
            "priority": priority,
            "created_at": datetime.datetime.now().isoformat()
        }
        
        # For demonstration, just return a message
        return f"Support ticket {ticket_id} created for customer {customer_id}. Issue: {issue}. Priority: {priority}."
    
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

    def handle_customer_request(self, customer_message: str, customer_id: str) -> str:
        """Handle a customer support request end-to-end"""
        # Get customer info first
        customer_info = self._get_customer_info(customer_id)
        
        # Search knowledge base
        kb_results = self._search_knowledge_base(customer_message)
        
        # Create prompt for the MNN model
        prompt = f"Customer Support System\n\n"
        prompt += f"Customer Info: {customer_info}\n"
        prompt += f"Knowledge Base Results: {kb_results}\n\n"
        prompt += f"Customer Message: {customer_message}\n\n"
        prompt += "As a customer support assistant, provide a helpful and friendly response based on the customer info and knowledge base. "
        prompt += "If the issue is complex and not resolved by the knowledge base, offer to create a support ticket.\n\n"
        prompt += "Response:"
        
        # Generate response using MNN
        response = self._run_inference(prompt, max_new_tokens=300)
        
        return response

# Example usage
def main():
    try:
        support_system = MNNCustomerSupportSystem(
            model_path="path/to/your/model.mnn",
            tokenizer_name="microsoft/DialoGPT-medium"
        )
        
        # Simulate a customer interaction
        customer_message = "I need to return my order from last week because it was damaged."
        customer_id = "customer_123"
        
        response = support_system.handle_customer_request(customer_message, customer_id)
        print("Customer Support Response:")
        print(response)
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have valid MNN model files and the required dependencies installed.")

if __name__ == "__main__":
    main()
```

These examples demonstrate how to build sophisticated on-device applications using MNN agents, local MCP, and LLM inference together. For more information about individual components, see:

- [MNN Agents Guide](qwen_agents_guide.md)
- [MNN Agent Framework Usage](qwen_agent_framework_usage.md)
- [MCP Usage Guide](mcp_usage_guide.md)
- [MNN LLM Examples](qwen3_api_examples.md)