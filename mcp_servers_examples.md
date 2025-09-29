# MCP (Model Context Protocol) Servers in Python

This guide provides practical examples of implementing MCP (Model Context Protocol) servers in Python. MCP servers provide standardized interfaces for AI models to access external tools, resources, and services.

## Basic MCP Server Implementation

Here's a simple MCP server implementation using Flask:

```python
from flask import Flask, request, jsonify
import json
import uuid
from datetime import datetime
from typing import Dict, Any, List

app = Flask(__name__)

# In-memory storage for sessions (in production, use a proper database)
sessions = {}
tools = {}

class MCPServer:
    def __init__(self):
        self.tools = {
            "web_search": self.web_search,
            "calculator": self.calculator,
            "get_current_time": self.get_current_time,
            "file_reader": self.file_reader
        }
        
        # Register tools
        for name, func in self.tools.items():
            tools[name] = {
                "name": name,
                "description": getattr(func, '__doc__', 'No description'),
                "input_schema": self.get_input_schema(name)
            }
    
    def get_input_schema(self, tool_name: str) -> Dict[str, Any]:
        """Define input schemas for each tool"""
        schemas = {
            "web_search": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query"
                    }
                },
                "required": ["query"]
            },
            "calculator": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["add", "subtract", "multiply", "divide"],
                        "description": "Operation to perform"
                    },
                    "x": {
                        "type": "number",
                        "description": "First operand"
                    },
                    "y": {
                        "type": "number",
                        "description": "Second operand"
                    }
                },
                "required": ["operation", "x", "y"]
            },
            "get_current_time": {
                "type": "object",
                "properties": {},
                "required": []
            },
            "file_reader": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file to read"
                    }
                },
                "required": ["path"]
            }
        }
        return schemas.get(tool_name, {"type": "object", "properties": {}})
    
    def web_search(self, query: str) -> Dict[str, Any]:
        """Mock web search functionality"""
        return {
            "results": [
                {
                    "title": f"Search results for '{query}'",
                    "url": "https://example.com",
                    "summary": f"Mock search results for query: {query}"
                }
            ]
        }
    
    def calculator(self, operation: str, x: float, y: float) -> Dict[str, Any]:
        """Perform mathematical calculations"""
        try:
            if operation == "add":
                result = x + y
            elif operation == "subtract":
                result = x - y
            elif operation == "multiply":
                result = x * y
            elif operation == "divide":
                if y == 0:
                    return {"error": "Division by zero", "status": "error"}
                result = x / y
            else:
                return {"error": f"Unknown operation: {operation}", "status": "error"}
            
            return {
                "result": result,
                "status": "success"
            }
        except Exception as e:
            return {"error": str(e), "status": "error"}
    
    def get_current_time(self) -> Dict[str, Any]:
        """Get the current time"""
        return {
            "current_time": datetime.now().isoformat(),
            "status": "success"
        }
    
    def file_reader(self, path: str) -> Dict[str, Any]:
        """Read a file from the local system"""
        try:
            with open(path, 'r') as f:
                content = f.read()
            return {
                "content": content,
                "status": "success"
            }
        except FileNotFoundError:
            return {"error": f"File not found: {path}", "status": "error"}
        except Exception as e:
            return {"error": str(e), "status": "error"}

# Initialize the MCP server
mcp_server = MCPServer()

# API Routes
@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "timestamp": datetime.now().isoformat()})

@app.route('/ping', methods=['GET'])
def ping():
    """Simple ping endpoint"""
    return jsonify({"message": "pong", "timestamp": datetime.now().isoformat()})

@app.route('/tools', methods=['GET'])
def list_tools():
    """List all available tools"""
    return jsonify({"tools": list(tools.values())})

@app.route('/tools/<tool_name>/call', methods=['POST'])
def call_tool(tool_name):
    """Call a specific tool"""
    if tool_name not in mcp_server.tools:
        return jsonify({"error": f"Tool {tool_name} not found"}), 404
    
    data = request.get_json()
    if not data:
        return jsonify({"error": "No data provided"}), 400
    
    # Extract arguments for the tool
    arguments = data.get("arguments", {})
    
    # Call the tool with the provided arguments
    tool_func = mcp_server.tools[tool_name]
    
    try:
        # This is a simplified approach - in real implementation, you'd need to handle
        # the actual argument mapping more carefully
        if tool_name == "calculator":
            result = tool_func(
                operation=arguments.get("operation"),
                x=arguments.get("x", 0),
                y=arguments.get("y", 0)
            )
        elif tool_name == "web_search":
            result = tool_func(query=arguments.get("query", ""))
        elif tool_name == "get_current_time":
            result = tool_func()
        elif tool_name == "file_reader":
            result = tool_func(path=arguments.get("path", ""))
        else:
            result = tool_func(**arguments)
        
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e), "status": "error"}), 500

@app.route('/sessions', methods=['POST'])
def create_session():
    """Create a new session"""
    session_id = str(uuid.uuid4())
    sessions[session_id] = {
        "id": session_id,
        "created_at": datetime.now().isoformat(),
        "status": "active"
    }
    return jsonify({"session_id": session_id})

@app.route('/resources', methods=['GET'])
def list_resources():
    """List available resources"""
    resources = [
        {
            "id": "current_time",
            "name": "Current Time",
            "description": "Provides the current time",
            "type": "static"
        }
    ]
    return jsonify({"resources": resources})

@app.route('/resources/<resource_id>', methods=['GET'])
def get_resource(resource_id):
    """Get a specific resource"""
    if resource_id == "current_time":
        return jsonify({
            "id": resource_id,
            "name": "Current Time",
            "value": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat()
        })
    else:
        return jsonify({"error": f"Resource {resource_id} not found"}), 404

if __name__ == '__main__':
    print("Starting MCP Server on http://localhost:3000")
    app.run(host='0.0.0.0', port=3000, debug=True)
```

## Advanced MCP Server with Async Support

Here's a more advanced MCP server implementation using FastAPI with async support:

```python
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
import asyncio
import json
import uuid
from datetime import datetime
from typing import Dict, Any, List, Optional
from pydantic import BaseModel
import aiofiles

app = FastAPI(title="MCP Server", version="1.0.0")

# Data models
class ToolCallRequest(BaseModel):
    arguments: Dict[str, Any]

class ToolDefinition(BaseModel):
    name: str
    description: str
    input_schema: Dict[str, Any]

class SessionCreateRequest(BaseModel):
    profile: Optional[str] = None

# In-memory storage
sessions: Dict[str, Dict[str, Any]] = {}
tools: Dict[str, ToolDefinition] = {}

class AdvancedMCPServer:
    def __init__(self):
        # Register tools with their definitions
        self.tools = {
            "web_search": ToolDefinition(
                name="web_search",
                description="Search the web for information",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"}
                    },
                    "required": ["query"]
                }
            ),
            "async_calculator": ToolDefinition(
                name="async_calculator",
                description="Perform mathematical calculations asynchronously",
                input_schema={
                    "type": "object",
                    "properties": {
                        "operation": {
                            "type": "string",
                            "enum": ["add", "subtract", "multiply", "divide", "power"],
                            "description": "Operation to perform"
                        },
                        "x": {"type": "number", "description": "First operand"},
                        "y": {"type": "number", "description": "Second operand"}
                    },
                    "required": ["operation", "x", "y"]
                }
            ),
            "get_current_time": ToolDefinition(
                name="get_current_time",
                description="Get the current time",
                input_schema={
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            ),
            "async_file_reader": ToolDefinition(
                name="async_file_reader",
                description="Read files from the local file system asynchronously",
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path to the file to read"}
                    },
                    "required": ["path"]
                }
            )
        }
        
        # Store tools for API access
        for name, tool_def in self.tools.items():
            tools[name] = tool_def

    async def web_search(self, query: str) -> Dict[str, Any]:
        """Mock web search functionality with async support"""
        # Simulate async operation
        await asyncio.sleep(0.1)
        return {
            "results": [
                {
                    "title": f"Search results for '{query}'",
                    "url": "https://example.com",
                    "summary": f"Mock search results for query: {query}"
                }
            ],
            "status": "success"
        }

    async def async_calculator(self, operation: str, x: float, y: float) -> Dict[str, Any]:
        """Perform mathematical calculations asynchronously"""
        # Simulate async processing
        await asyncio.sleep(0.05)
        
        try:
            if operation == "add":
                result = x + y
            elif operation == "subtract":
                result = x - y
            elif operation == "multiply":
                result = x * y
            elif operation == "divide":
                if y == 0:
                    return {"error": "Division by zero", "status": "error"}
                result = x / y
            elif operation == "power":
                result = x ** y
            else:
                return {"error": f"Unknown operation: {operation}", "status": "error"}
            
            return {
                "result": result,
                "operation": f"{x} {operation} {y}",
                "status": "success"
            }
        except Exception as e:
            return {"error": str(e), "status": "error"}

    async def get_current_time(self) -> Dict[str, Any]:
        """Get the current time asynchronously"""
        await asyncio.sleep(0.01)  # Simulate async operation
        return {
            "current_time": datetime.now().isoformat(),
            "timezone": "UTC",
            "status": "success"
        }

    async def async_file_reader(self, path: str) -> Dict[str, Any]:
        """Read a file from the local system asynchronously"""
        try:
            async with aiofiles.open(path, 'r') as f:
                content = await f.read()
            return {
                "content": content,
                "path": path,
                "status": "success"
            }
        except FileNotFoundError:
            return {"error": f"File not found: {path}", "status": "error"}
        except Exception as e:
            return {"error": str(e), "status": "error"}

# Initialize the advanced MCP server
advanced_mcp_server = AdvancedMCPServer()

# API Routes
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "server": "Advanced MCP Server"
    }

@app.get("/ping")
async def ping():
    """Simple ping endpoint"""
    return {
        "message": "pong",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/tools")
async def list_tools():
    """List all available tools"""
    return {"tools": [tool.dict() for tool in advanced_mcp_server.tools.values()]}

@app.post("/tools/{tool_name}/call")
async def call_tool(tool_name: str, request: ToolCallRequest):
    """Call a specific tool asynchronously"""
    if tool_name not in advanced_mcp_server.tools:
        raise HTTPException(status_code=404, detail=f"Tool {tool_name} not found")
    
    # Get the tool function based on the tool name
    tool_functions = {
        "web_search": advanced_mcp_server.web_search,
        "async_calculator": advanced_mcp_server.async_calculator,
        "get_current_time": advanced_mcp_server.get_current_time,
        "async_file_reader": advanced_mcp_server.async_file_reader
    }
    
    tool_func = tool_functions.get(tool_name)
    if not tool_func:
        raise HTTPException(status_code=500, detail=f"No function found for tool {tool_name}")
    
    try:
        # Extract arguments for the tool
        arguments = request.arguments
        
        # Call the appropriate tool function
        if tool_name == "async_calculator":
            result = await tool_func(
                operation=arguments.get("operation"),
                x=arguments.get("x", 0),
                y=arguments.get("y", 0)
            )
        elif tool_name == "web_search":
            result = await tool_func(query=arguments.get("query", ""))
        elif tool_name == "get_current_time":
            result = await tool_func()
        elif tool_name == "async_file_reader":
            result = await tool_func(path=arguments.get("path", ""))
        else:
            # For tools with dynamic arguments
            result = await tool_func(**arguments)
        
        return result
    except Exception as e:
        return {"error": str(e), "status": "error"}

@app.post("/sessions")
async def create_session(request: SessionCreateRequest):
    """Create a new session"""
    session_id = str(uuid.uuid4())
    sessions[session_id] = {
        "id": session_id,
        "created_at": datetime.now().isoformat(),
        "profile": request.profile,
        "status": "active"
    }
    return {"session_id": session_id}

@app.get("/resources")
async def list_resources():
    """List available resources"""
    resources = [
        {
            "id": "current_time",
            "name": "Current Time",
            "description": "Provides the current time",
            "type": "static",
            "updated_at": datetime.now().isoformat()
        },
        {
            "id": "system_info",
            "name": "System Information",
            "description": "Provides system information",
            "type": "dynamic",
            "updated_at": datetime.now().isoformat()
        }
    ]
    return {"resources": resources}

@app.get("/resources/{resource_id}")
async def get_resource(resource_id: str):
    """Get a specific resource"""
    if resource_id == "current_time":
        return {
            "id": resource_id,
            "name": "Current Time",
            "value": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat()
        }
    elif resource_id == "system_info":
        # Simulate retrieving system information
        await asyncio.sleep(0.05)
        return {
            "id": resource_id,
            "name": "System Information",
            "value": {
                "os": "Linux",
                "python_version": "3.9",
                "server_time": datetime.now().isoformat()
            },
            "updated_at": datetime.now().isoformat()
        }
    else:
        raise HTTPException(status_code=404, detail=f"Resource {resource_id} not found")

if __name__ == "__main__":
    import uvicorn
    print("Starting Advanced MCP Server on http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

## MCP Server with Database Integration

Here's an example of an MCP server with database integration:

```python
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
import sqlite3
import json
import uuid
from datetime import datetime
from typing import Dict, Any, List
from pydantic import BaseModel
import os

app = FastAPI(title="MCP Server with DB", version="1.0.0")

# Data models
class ToolCallRequest(BaseModel):
    arguments: Dict[str, Any]

class ToolResult(BaseModel):
    tool_name: str
    arguments: Dict[str, Any]
    result: Dict[str, Any]
    timestamp: str

class DatabaseMCPServer:
    def __init__(self, db_path: str = "mcp_server.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize the database with required tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create tools table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS tools (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                description TEXT,
                input_schema TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create tool_calls table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS tool_calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                tool_name TEXT NOT NULL,
                arguments TEXT,
                result TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (tool_name) REFERENCES tools (name)
            )
        ''')
        
        # Create sessions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                status TEXT DEFAULT 'active'
            )
        ''')
        
        # Insert default tools
        default_tools = [
            ("database_query", "Execute SQL queries against a database", 
             json.dumps({
                 "type": "object",
                 "properties": {
                     "query": {"type": "string", "description": "SQL query to execute"}
                 },
                 "required": ["query"]
             })),
            ("user_management", "Manage user accounts", 
             json.dumps({
                 "type": "object",
                 "properties": {
                     "action": {"type": "string", "enum": ["create", "delete", "list"]},
                     "user_data": {"type": "object", "description": "User information"}
                 },
                 "required": ["action"]
             })),
        ]
        
        for name, description, schema in default_tools:
            cursor.execute(
                "INSERT OR IGNORE INTO tools (name, description, input_schema) VALUES (?, ?, ?)",
                (name, description, schema)
            )
        
        conn.commit()
        conn.close()
    
    def execute_query(self, query: str) -> Dict[str, Any]:
        """Execute a SQL query against the database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute(query)
            if query.strip().upper().startswith("SELECT"):
                rows = cursor.fetchall()
                columns = [description[0] for description in cursor.description] if cursor.description else []
                results = [dict(zip(columns, row)) for row in rows]
                result = {"results": results, "status": "success"}
            else:
                conn.commit()
                result = {"rows_affected": cursor.rowcount, "status": "success"}
        except Exception as e:
            result = {"error": str(e), "status": "error"}
        finally:
            conn.close()
        
        return result
    
    def log_tool_call(self, session_id: str, tool_name: str, arguments: Dict[str, Any], result: Dict[str, Any]):
        """Log tool call to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO tool_calls (session_id, tool_name, arguments, result)
            VALUES (?, ?, ?, ?)
        ''', (session_id, tool_name, json.dumps(arguments), json.dumps(result)))
        
        conn.commit()
        conn.close()

# Initialize database MCP server
db_mcp_server = DatabaseMCPServer()

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

@app.get("/tools")
async def list_tools():
    """List all available tools from database"""
    conn = sqlite3.connect(db_mcp_server.db_path)
    cursor = conn.cursor()
    
    cursor.execute("SELECT name, description, input_schema FROM tools")
    rows = cursor.fetchall()
    
    tools = []
    for name, description, schema in rows:
        tools.append({
            "name": name,
            "description": description,
            "input_schema": json.loads(schema)
        })
    
    conn.close()
    return {"tools": tools}

@app.post("/tools/{tool_name}/call")
async def call_tool(tool_name: str, request: ToolCallRequest):
    """Call a specific tool and log the result"""
    session_id = request.arguments.get("session_id", "default")
    
    # Validate that the tool exists
    conn = sqlite3.connect(db_mcp_server.db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM tools WHERE name = ?", (tool_name,))
    tool_exists = cursor.fetchone()
    conn.close()
    
    if not tool_exists:
        raise HTTPException(status_code=404, detail=f"Tool {tool_name} not found")
    
    # Process the tool call based on tool name
    if tool_name == "database_query":
        result = db_mcp_server.execute_query(request.arguments.get("query", ""))
    else:
        result = {"error": f"Tool {tool_name} not implemented", "status": "error"}
    
    # Log the tool call
    db_mcp_server.log_tool_call(session_id, tool_name, request.arguments, result)
    
    return result

@app.post("/sessions")
async def create_session():
    """Create a new session"""
    session_id = str(uuid.uuid4())
    
    conn = sqlite3.connect(db_mcp_server.db_path)
    cursor = conn.cursor()
    
    cursor.execute(
        "INSERT INTO sessions (id) VALUES (?)",
        (session_id,)
    )
    
    conn.commit()
    conn.close()
    
    return {"session_id": session_id}

@app.get("/sessions/{session_id}/history")
async def get_session_history(session_id: str):
    """Get history of tool calls for a session"""
    conn = sqlite3.connect(db_mcp_server.db_path)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT tool_name, arguments, result, created_at
        FROM tool_calls
        WHERE session_id = ?
        ORDER BY created_at DESC
    ''', (session_id,))
    
    rows = cursor.fetchall()
    history = []
    
    for tool_name, arguments_str, result_str, created_at in rows:
        history.append({
            "tool_name": tool_name,
            "arguments": json.loads(arguments_str),
            "result": json.loads(result_str),
            "created_at": created_at
        })
    
    conn.close()
    return {"history": history}

# Start the server
if __name__ == "__main__":
    import uvicorn
    print(f"Starting Database MCP Server with DB at {db_mcp_server.db_path}")
    uvicorn.run(app, host="0.0.0.0", port=8001)
```

## Running MCP Servers

To run these MCP servers:

1. **Basic MCP Server**:
   ```bash
   pip install flask
   python basic_mcp_server.py
   ```

2. **Advanced MCP Server**:
   ```bash
   pip install fastapi uvicorn aiofiles
   python advanced_mcp_server.py
   ```

3. **MCP Server with Database**:
   ```bash
   pip install fastapi uvicorn
   python mcp_server_with_db.py
   ```

## Testing MCP Servers

You can test the servers using curl or by creating a client:

```python
import requests
import json

# Test basic server
base_url = "http://localhost:3000"

# List tools
response = requests.get(f"{base_url}/tools")
print("Available tools:", json.dumps(response.json(), indent=2))

# Call a tool
tool_response = requests.post(
    f"{base_url}/tools/calculator/call",
    json={"arguments": {"operation": "add", "x": 15, "y": 25}}
)
print("Tool result:", json.dumps(tool_response.json(), indent=2))
```

These examples demonstrate different approaches to implementing MCP servers in Python, from simple Flask-based servers to more advanced implementations with async support and database integration.