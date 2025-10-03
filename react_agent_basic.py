"""
Terminal Agent using LangGraph with Groq API
A professional terminal assistant for system operations and file management.
"""

import subprocess
import json
import os
import psutil
from typing import TypedDict, Annotated, Optional, List
from datetime import datetime

from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq

from dotenv import load_dotenv
load_dotenv()


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    user_input: str
    current_directory: str
    last_command_status: str
    command_history: List[dict]
    system_info: dict


@tool
def execute_terminal_command(command: str, working_directory: Optional[str] = None) -> str:
    """
    Execute terminal commands safely with proper error handling and security checks.
    
    Args:
        command: The terminal command to execute
        working_directory: Optional directory to run command in
    """
    # Security patterns to prevent dangerous operations
    dangerous_patterns = [
        'rm -rf', 'sudo', 'chmod 777', 'dd if=', '> /dev/',
        'mkfs', 'fdisk', 'format', 'del /f', 'rmdir /s',
        'shutdown', 'reboot', 'halt', 'poweroff'
    ]

    if any(pattern in command.lower() for pattern in dangerous_patterns):
        return f"BLOCKED: Command '{command}' contains potentially dangerous patterns and cannot be executed."

    try:
        original_dir = None
        if working_directory and os.path.exists(working_directory):
            original_dir = os.getcwd()
            os.chdir(working_directory)

        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=30,
            cwd=working_directory
        )

        if original_dir:
            os.chdir(original_dir)

        if result.returncode == 0:
            output = result.stdout.strip()
            return f"Command executed successfully:\n{output}" if output else "Command executed successfully (no output)"
        else:
            error = result.stderr.strip()
            return f"Command failed with error:\n{error}"

    except subprocess.TimeoutExpired:
        return "Command timed out after 30 seconds"
    except Exception as e:
        return f"Error executing command: {str(e)}"


@tool
def file_operations(operation: str, filename: str, content: str = "") -> str:
    """
    Handle file operations including create, read, append, and delete operations.
    
    Args:
        operation: Type of operation (create, read, append, delete)
        filename: Name of the file to operate on
        content: Content to write (for create/append operations)
    """
    try:
        if operation == "create":
            with open(filename, 'w') as f:
                f.write(content)
            return f"File '{filename}' created successfully"

        elif operation == "read":
            if os.path.exists(filename):
                with open(filename, 'r') as f:
                    file_content = f.read()
                return f"Content of '{filename}':\n{file_content}"
            else:
                return f"File '{filename}' not found"

        elif operation == "append":
            with open(filename, 'a') as f:
                f.write(content)
            return f"Content appended to '{filename}'"

        elif operation == "delete":
            if os.path.exists(filename):
                os.remove(filename)
                return f"File '{filename}' deleted successfully"
            else:
                return f"File '{filename}' not found"

    except Exception as e:
        return f"File operation failed: {str(e)}"


@tool
def system_monitor(info_type: str) -> str:
    """
    Monitor system resources and processes.
    
    Args:
        info_type: Type of information to retrieve (processes, memory, disk, cpu)
    """
    try:
        if info_type == "processes":
            processes = []
            for proc in psutil.process_iter(['pid', 'name', 'memory_percent', 'cpu_percent']):
                try:
                    processes.append(proc.info)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass

            top_processes = sorted(processes, key=lambda x: x['memory_percent'], reverse=True)[:10]
            result = "Top 10 Processes by Memory Usage:\n"
            for proc in top_processes:
                result += f"PID: {proc['pid']:>6}, Name: {proc['name']:<20}, Memory: {proc['memory_percent']:>6.2f}%\n"
            return result

        elif info_type == "memory":
            memory = psutil.virtual_memory()
            return f"""Memory Usage:
Total: {memory.total / (1024**3):.2f} GB
Available: {memory.available / (1024**3):.2f} GB
Used: {memory.used / (1024**3):.2f} GB
Percentage: {memory.percent}%
Free: {memory.free / (1024**3):.2f} GB"""

        elif info_type == "disk":
            disk = psutil.disk_usage('/')
            return f"""Disk Usage:
Total: {disk.total / (1024**3):.2f} GB
Free: {disk.free / (1024**3):.2f} GB
Used: {disk.used / (1024**3):.2f} GB
Percentage: {(disk.used/disk.total)*100:.2f}%"""

        elif info_type == "cpu":
            cpu_percent = psutil.cpu_percent(interval=1)
            cpu_count = psutil.cpu_count()
            cpu_freq = psutil.cpu_freq()
            
            result = f"""CPU Usage:
Usage: {cpu_percent}%
Cores: {cpu_count}
"""
            if cpu_freq:
                result += f"Frequency: {cpu_freq.current:.2f} MHz\n"
            
            return result

    except Exception as e:
        return f"Error getting system info: {str(e)}"


@tool
def directory_operations(operation: str, path: str = ".") -> str:
    """
    Handle directory operations including listing, creation, and navigation.
    
    Args:
        operation: Type of operation (list, create, change, current)
        path: Path to operate on (defaults to current directory)
    """
    try:
        if operation == "list":
            if os.path.exists(path):
                items = os.listdir(path)
                if not items:
                    return f"Directory '{path}' is empty"
                
                result = f"Contents of '{path}':\n"
                for item in sorted(items):
                    full_path = os.path.join(path, item)
                    if os.path.isdir(full_path):
                        result += f"[DIR]  {item}/\n"
                    else:
                        size = os.path.getsize(full_path)
                        result += f"[FILE] {item} ({size} bytes)\n"
                return result
            else:
                return f"Directory '{path}' not found"

        elif operation == "create":
            os.makedirs(path, exist_ok=True)
            return f"Directory '{path}' created successfully"

        elif operation == "current":
            return f"Current directory: {os.getcwd()}"

        elif operation == "change":
            if os.path.exists(path) and os.path.isdir(path):
                os.chdir(path)
                return f"Changed to directory: {os.getcwd()}"
            else:
                return f"Directory '{path}' not found or is not a directory"

    except Exception as e:
        return f"Directory operation failed: {str(e)}"


# Tool initialization
tools = [execute_terminal_command, file_operations, system_monitor, directory_operations]
tool_node = ToolNode(tools)

# LLM initialization
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.1,
    max_tokens=2048
)
llm_with_tools = llm.bind_tools(tools)


def should_continue(state: AgentState) -> str:
    """Determine whether to continue to tools or end the conversation."""
    last_message = state["messages"][-1]
    
    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        return "tools"
    
    return END


def call_model(state: AgentState) -> AgentState:
    """Main agent logic - processes user input and determines appropriate actions."""
    
    system_prompt = """You are a terminal assistant that helps users with system operations, file management, and process monitoring.

Available tools:
1. execute_terminal_command: Run terminal commands safely
2. file_operations: Create, read, modify, or delete files
3. system_monitor: Get system resource information
4. directory_operations: Navigate and manage directories

When users request terminal operations, file management, or system information, use the appropriate tool.
Provide clear explanations of what you're doing and include relevant details about the results.
Always prioritize system security and user safety."""

    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    
    return {"messages": [response]}


def create_terminal_agent():
    """Create and compile the terminal agent workflow."""
    
    workflow = StateGraph(AgentState)
    
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", tool_node)
    
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", END: END}
    )
    workflow.add_edge("tools", "agent")
    
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)
    
    return app


class TerminalAgentInterface:
    """Interface for interacting with the terminal agent."""
    
    def __init__(self):
        self.agent = create_terminal_agent()
        self.thread_id = "terminal_session_1"
        self.current_dir = os.getcwd()

    def chat(self, user_input: str) -> str:
        """Process user input and return agent response."""
        
        config = {"configurable": {"thread_id": self.thread_id}}
        
        system_info = {
            "current_directory": os.getcwd(),
            "timestamp": datetime.now().isoformat(),
            "user": os.getenv("USER", "unknown")
        }

        try:
            response = self.agent.invoke(
                {
                    "messages": [HumanMessage(content=user_input)],
                    "current_directory": self.current_dir,
                    "system_info": system_info
                },
                config=config
            )

            for message in reversed(response["messages"]):
                if isinstance(message, AIMessage):
                    return message.content
            
            return response["messages"][-1].content
            
        except Exception as e:
            return f"Error: {str(e)}"

    def stream_chat(self, user_input: str):
        """Stream agent responses for real-time interaction."""
        config = {"configurable": {"thread_id": self.thread_id}}

        try:
            for event in self.agent.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=config
            ):
                for value in event.values():
                    if "messages" in value:
                        last_message = value["messages"][-1]
                        if isinstance(last_message, AIMessage) and last_message.content:
                            yield last_message.content
        except Exception as e:
            yield f"Error: {str(e)}"


def demo_terminal_agent():
    """Demonstrate terminal agent capabilities with sample commands."""
    
    print("Terminal Agent Demo")
    print("=" * 40)

    agent = TerminalAgentInterface()

    test_commands = [
        "What directory am I currently in?",
        "Show me all files in the current directory",
        "Create a new directory called 'demo_project'",
        "Show me system memory usage",
        "List the top processes using the most memory",
        "Create a Python file called 'test.py' with a simple hello world program",
        "Show me the CPU usage"
    ]

    for i, command in enumerate(test_commands, 1):
        print(f"\nTest {i}: {command}")
        print("-" * 40)

        try:
            response = agent.chat(command)
            print(f"Response:\n{response}")
        except Exception as e:
            print(f"Error: {e}")

        import time
        time.sleep(1)


def run_interactive_mode():
    """Run the agent in interactive mode."""
    
    print("\nTerminal Agent Interactive Mode")
    print("Type 'exit' to quit, 'help' for available commands")
    print("-" * 50)

    agent = TerminalAgentInterface()

    while True:
        try:
            user_input = input("\nYou: ").strip()

            if user_input.lower() in ['exit', 'quit', 'bye']:
                print("Goodbye!")
                break

            if user_input.lower() == 'help':
                print("""
Available operations:
- File operations: create, read, modify, or delete files
- Directory operations: navigate, list contents, create folders
- System monitoring: check memory, CPU, disk usage, running processes
- Terminal commands: execute safe system commands

Example commands:
- "Show me all Python files in this directory"
- "Create a new folder called projects"
- "What's my current memory usage?"
- "List running processes"
- "Execute ls -la command"
                """)
                continue

            if not user_input:
                continue

            print("\nAgent:")
            print("-" * 20)
            response = agent.chat(user_input)
            print(response)

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")


def check_groq_setup():
    """Verify Groq API configuration and connectivity."""
    api_key = os.getenv("GROQ_API_KEY")
    
    if not api_key:
        print("GROQ_API_KEY environment variable not found!")
        print("\nSetup instructions:")
        print("1. Get your API key from: https://console.groq.com/keys")
        print("2. Set the environment variable: export GROQ_API_KEY='your-api-key'")
        print("3. Or add it to your .env file")
        return False
    
    try:
        test_llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
        test_response = test_llm.invoke("Hello")
        print("Groq API connection successful!")
        print("Model: openai/gpt-oss-20b")
        return True
    except Exception as e:
        print(f"Groq API connection failed: {e}")
        print("Please check your API key and internet connection")
        return False


if __name__ == "__main__":
    if not check_groq_setup():
        exit(1)

    print("\nSelect mode:")
    print("1. Demo mode (automated tests)")
    print("2. Interactive mode (manual chat)")

    choice = input("Enter choice (1 or 2): ").strip()

    if choice == "1":
        demo_terminal_agent()
    else:
        run_interactive_mode()