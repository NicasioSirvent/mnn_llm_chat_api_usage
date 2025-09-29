# Consuming Qwen3 Models from MNN-LLM-Chat API

The MnnLlmChat Android application (https://github.com/alibaba/MNN/tree/master/apps/Android/MnnLlmChat) exposes an API that can be consumed by external applications like Python clients. The app provides endpoints for interacting with Qwen3 models and other LLMs running on the Android device.

## Getting Started

First, install the required packages:

```bash
pip install requests
```

## Basic API Communication with MnnLlmChat

The MnnLlmChat app typically exposes a local HTTP API when running on an Android device. Here's how to communicate with it using Python:

```python
import requests
import json

class Qwen3MnnLlmChatClient:
    def __init__(self, base_url: str = "http://localhost:8000"):
        """
        Initialize client for MnnLlmChat API
        :param base_url: Base URL for the MnnLlmChat API server
        """
        self.base_url = base_url
        self.session = requests.Session()
        
    def generate_response(self, prompt: str, max_new_tokens: int = 100, temperature: float = 0.7) -> str:
        """
        Generate a response to the given prompt using the MnnLlmChat API
        """
        url = f"{self.base_url}/generate"
        
        payload = {
            "prompt": prompt,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": 0.9
        }
        
        try:
            response = self.session.post(url, json=payload, timeout=300)
            response.raise_for_status()
            
            result = response.json()
            return result.get("response", "")
            
        except requests.exceptions.RequestException as e:
            print(f"Error communicating with MnnLlmChat API: {e}")
            return ""
        except json.JSONDecodeError:
            print("Error: Invalid JSON response from API")
            return ""

    def chat_completion(self, messages: list, max_new_tokens: int = 100, temperature: float = 0.7) -> str:
        """
        Complete a chat conversation with multiple messages using the MnnLlmChat API
        """
        url = f"{self.base_url}/chat/completions"
        
        payload = {
            "messages": messages,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": 0.9
        }
        
        try:
            response = self.session.post(url, json=payload, timeout=300)
            response.raise_for_status()
            
            result = response.json()
            return result.get("choices", [{}])[0].get("message", {}).get("content", "")
            
        except requests.exceptions.RequestException as e:
            print(f"Error communicating with MnnLlmChat API: {e}")
            return ""
        except (json.JSONDecodeError, IndexError):
            print("Error: Invalid response format from API")
            return ""

# Example usage
def main():
    # Initialize the client to connect to the MnnLlmChat API
    # Note: You'll need to ensure the Android app is running and accessible
    base_url = "http://<android_device_ip>:8000"  # Replace with the actual device IP
    
    try:
        chat_client = Qwen3MnnLlmChatClient(base_url)
        
        # Basic example
        response = chat_client.generate_response(
            "Explain the concept of machine learning in simple terms.", 
            max_new_tokens=100
        )
        print(response)
        
    except Exception as e:
        print(f"Error connecting to MnnLlmChat API: {e}")
        print("Make sure:")
        print("1. The MnnLlmChat Android app is running on the device")
        print("2. You have the correct IP address and port")
        print("3. Device and computer are on the same network")
        print("4. Any required API authentication is configured")

if __name__ == "__main__":
    main()
```

## Advanced API Usage with Session Management

Here's a more advanced example with proper session management and error handling:

```python
import requests
import json
from typing import Dict, List, Any
import time

class AdvancedQwen3Client:
    def __init__(self, base_url: str = "http://localhost:8000", timeout: int = 300):
        """
        Initialize advanced client for MnnLlmChat API
        """
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({'Content-Type': 'application/json'})

    def chat_completion(self, 
                       messages: List[Dict[str, str]], 
                       model: str = "qwen3",
                       max_tokens: int = 100, 
                       temperature: float = 0.7) -> str:
        """
        Complete a chat conversation with multiple messages
        """
        url = f"{self.base_url}/v1/chat/completions"
        
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.9,
            "stream": False  # For simplicity, not streaming
        }
        
        try:
            response = self.session.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            
            result = response.json()
            return result.get("choices", [{}])[0].get("message", {}).get("content", "")
            
        except requests.exceptions.ConnectionError:
            print("Error: Cannot connect to MnnLlmChat API. Please check:")
            print("- Is the Android app running?")
            print("- Is the IP address and port correct?")
            print("- Are the device and computer on the same network?")
            return ""
        except requests.exceptions.Timeout:
            print(f"Error: Request timed out after {self.timeout} seconds")
            return ""
        except requests.exceptions.RequestException as e:
            print(f"Error with request: {e}")
            return ""
        except (json.JSONDecodeError, IndexError, KeyError):
            print("Error: Invalid response format from API")
            print(f"Response: {response.text[:200]}...")  # Show first 200 chars
            return ""

    def health_check(self) -> bool:
        """
        Check if the MnnLlmChat API is accessible
        """
        try:
            response = self.session.get(f"{self.base_url}/health", timeout=10)
            return response.status_code == 200
        except:
            return False

    def get_models(self) -> List[str]:
        """
        Get list of available models
        """
        try:
            response = self.session.get(f"{self.base_url}/models", timeout=10)
            response.raise_for_status()
            return response.json().get("models", [])
        except:
            return []

# Example usage
def main():
    base_url = "http://<android_device_ip>:8000"  # Replace with the actual device IP
    
    client = AdvancedQwen3Client(base_url)
    
    # Health check
    if not client.health_check():
        print("MnnLlmChat API is not accessible")
        return
    
    # Get available models
    models = client.get_models()
    print(f"Available models: {models}")
    
    # Multi-turn conversation example
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant that provides concise and accurate answers."
        },
        {
            "role": "user",
            "content": "What is quantum computing?"
        }
    ]
    
    response = client.chat_completion(
        messages=messages,
        max_tokens=150,
        temperature=0.7
    )
    
    print(f"Response: {response}")

if __name__ == "__main__":
    main()
```

## Setting Up Android Device for API Access

To access the MnnLlmChat API from Python:

1. **Install the Android App**: Install MnnLlmChat on your Android device
2. **Start the Service**: Launch the app and ensure it's running the API service
3. **Get Device IP**: Find your Android device's IP address on the local network
4. **Network Configuration**: Ensure both computer and Android device are on the same network
5. **Firewall**: Ensure any firewalls allow the connection

## Common API Endpoints

The MnnLlmChat API typically exposes these endpoints:

- `GET /health` - Check API health
- `GET /models` - List available models
- `POST /generate` - Generate text from a prompt
- `POST /v1/chat/completions` - Chat completion endpoint (OpenAI compatible)
- `POST /completions` - Text completion endpoint

## Important Note

The MnnLlmChat Android application does provide an external API that can be consumed by Python clients. The examples above show how to use the HTTP API exposed by the Android app to interact with Qwen3 models running on the device.

For information about using agents with MNN, see the [Qwen Agents Guide](qwen_agents_guide.md). For information about using MCP with MNN implementations, see the [MCP Usage Guide](mcp_usage_guide.md).