# Model Context Protocol (MCP) API Usage Guide

This guide explains how to consume the Model Context Protocol (MCP) API from Python to connect to external tools and resources. MCP enables secure, standardized communication between AI models and external systems through an API interface.

## What is MCP?

Model Context Protocol (MCP) is a standardized protocol that allows AI models to securely interact with external tools, data sources, and services. It provides:

- Standardized tool interfaces
- Secure access to external resources
- Improved context management
- Seamless integration with various systems

## Setting Up MCP API Client

To consume MCP APIs, you'll need to connect to an MCP server that provides the tools and resources you need.

### Basic MCP API Configuration

Here's an example using Python to implement an MCP API client:

```python
import requests
import json
from typing import Dict, Any, List
import asyncio
import aiohttp

class MCPAPIClient:
    def __init__(self, base_url: str = "http://localhost:3000"):
        """
        Initialize MCP API client
        :param base_url: Base URL for the MCP server
        """
        self.base_url = base_url.rstrip('/')
        self.session = requests.Session()
        self.session.headers.update({
            'Content-Type': 'application/json',
            'Accept': 'application/json'
        })
    
    def list_tools(self) -> List[Dict[str, Any]]:
        """List available tools from the MCP server"""
        try:
            response = self.session.get(f"{self.base_url}/tools", timeout=30)
            response.raise_for_status()
            return response.json().get("tools", [])
        except requests.exceptions.RequestException as e:
            print(f"Error listing tools: {e}")
            return []
    
    def call_tool(self, tool_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Call a specific tool through the MCP API"""
        url = f"{self.base_url}/tools/{tool_name}/call"
        
        payload = {
            "arguments": parameters
        }
        
        try:
            response = self.session.post(url, json=payload, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error calling tool {tool_name}: {e}")
            return {"error": str(e), "status": "error"}

    def create_session(self, profile: str = None) -> str:
        """Create a new MCP session"""
        url = f"{self.base_url}/sessions"
        
        payload = {}
        if profile:
            payload["profile"] = profile
            
        try:
            response = self.session.post(url, json=payload, timeout=30)
            response.raise_for_status()
            return response.json().get("session_id", "")
        except requests.exceptions.RequestException as e:
            print(f"Error creating session: {e}")
            return ""

# Example usage
def main():
    # Initialize the MCP API client
    mcp_client = MCPAPIClient(base_url="http://localhost:3000")  # Replace with your MCP server URL
    
    # List available tools
    tools = mcp_client.list_tools()
    print(f"Available tools: {json.dumps(tools, indent=2)}")
    
    # Example: Call a tool if available
    if tools:
        tool_name = tools[0].get("name", "")
        if tool_name:
            result = mcp_client.call_tool(
                tool_name=tool_name,
                parameters={"query": "Hello, world!"}
            )
            print(f"MCP tool result: {json.dumps(result, indent=2)}")

if __name__ == "__main__":
    main()
```

## Advanced MCP API Usage

Here's a more advanced example with proper session management and error handling:

```python
import requests
import json
from typing import Dict, List, Any
import time

class AdvancedMCPClient:
    def __init__(self, base_url: str = "http://localhost:3000", timeout: int = 60):
        """
        Initialize advanced MCP API client
        """
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            'Content-Type': 'application/json',
            'Accept': 'application/json'
        })
        
        # Store session state
        self.current_session_id = None

    def health_check(self) -> bool:
        """
        Check if the MCP API server is accessible
        """
        try:
            response = self.session.get(f"{self.base_url}/health", timeout=10)
            return response.status_code == 200
        except:
            return False

    def create_session(self, profile: str = None) -> str:
        """
        Create a new MCP session
        """
        url = f"{self.base_url}/sessions"
        
        payload = {}
        if profile:
            payload["profile"] = profile
            
        try:
            response = self.session.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            session_data = response.json()
            self.current_session_id = session_data.get("session_id")
            return self.current_session_id
        except requests.exceptions.RequestException as e:
            print(f"Error creating session: {e}")
            return ""

    def list_resources(self) -> List[Dict[str, Any]]:
        """
        List available MCP resources
        """
        try:
            response = self.session.get(f"{self.base_url}/resources", timeout=self.timeout)
            response.raise_for_status()
            return response.json().get("resources", [])
        except requests.exceptions.RequestException as e:
            print(f"Error listing resources: {e}")
            return []

    def read_resource(self, resource_id: str) -> Dict[str, Any]:
        """
        Read a specific MCP resource
        """
        try:
            response = self.session.get(
                f"{self.base_url}/resources/{resource_id}", 
                timeout=self.timeout
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error reading resource {resource_id}: {e}")
            return {}

    def call_tool_with_session(self, tool_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """
        Call a tool with session context
        """
        url = f"{self.base_url}/tools/{tool_name}/call"
        
        payload = {
            "arguments": parameters
        }
        
        # Include session if available
        if self.current_session_id:
            self.session.headers.update({
                'X-MCP-Session-Id': self.current_session_id
            })
        
        try:
            response = self.session.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error calling tool {tool_name}: {e}")
            return {"error": str(e), "status": "error"}

    def send_ping(self) -> bool:
        """
        Send a ping to the MCP server
        """
        try:
            response = self.session.get(f"{self.base_url}/ping", timeout=10)
            return response.status_code == 200
        except:
            return False

# Example usage
def main():
    base_url = "http://<mcp_server_ip>:3000"  # Replace with your MCP server URL
    
    client = AdvancedMCPClient(base_url)
    
    # Health check
    if not client.health_check():
        print("MCP API server is not accessible")
        return
    
    # Create a session
    session_id = client.create_session()
    print(f"Created session: {session_id}")
    
    # List available resources
    resources = client.list_resources()
    print(f"Available resources: {json.dumps(resources, indent=2)}")
    
    # Example tool call
    result = client.call_tool_with_session(
        tool_name="calculator",
        parameters={
            "operation": "add",
            "x": 15,
            "y": 25
        }
    )
    
    print(f"Tool call result: {json.dumps(result, indent=2)}")

if __name__ == "__main__":
    main()
```

## Common MCP API Endpoints

The MCP API typically exposes these endpoints:

- `GET /health` - Check API health
- `GET /ping` - Simple connectivity check
- `GET /tools` - List available tools
- `POST /tools/{name}/call` - Execute a specific tool
- `GET /resources` - List available resources
- `GET /resources/{id}` - Access a specific resource
- `POST /sessions` - Create a new session
- `GET /profiles` - List available profiles

## Setting Up MCP API Access

To connect to an MCP API server:

1. **Start MCP Server**: Ensure the MCP server is running and accessible
2. **Get Server URL**: Obtain the base URL for the MCP server
3. **Authentication**: Configure any required authentication tokens
4. **Network Configuration**: Ensure your client can reach the server

## MCP Tool Configuration Example

An example of the tool configuration that might be exposed by an MCP server:

```json
{
  "tools": [
    {
      "name": "web_search",
      "description": "Search the web for information",
      "input_schema": {
        "type": "object",
        "properties": {
          "query": {
            "type": "string",
            "description": "Search query"
          }
        },
        "required": ["query"]
      }
    },
    {
      "name": "calculator",
      "description": "Perform mathematical calculations",
      "input_schema": {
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
      }
    },
    {
      "name": "file_reader",
      "description": "Read files from the local file system",
      "input_schema": {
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
  ]
}
```

## Security Considerations

When using MCP APIs:

1. **Authentication**: Use API keys or tokens when required
2. **Network Security**: Use HTTPS when possible
3. **Input Validation**: Validate all inputs before sending to the server
4. **Rate Limiting**: Implement appropriate rate limiting to avoid overwhelming the server
5. **Error Handling**: Properly handle server errors and timeouts

## Best Practices

1. **Connection Management**: Reuse HTTP connections when making multiple requests
2. **Timeout Handling**: Set appropriate timeouts for API requests
3. **Error Recovery**: Implement retry logic for transient failures
4. **Monitoring**: Track API usage and performance metrics
5. **Documentation**: Keep track of the specific MCP server capabilities and endpoints

MCP enables powerful integrations between AI models and external systems through a standardized API interface. For more information about using MCP with MNN implementations, see the [MNN LLM Examples](qwen3_examples.md) guide.