import os
import subprocess
import glob
import fnmatch
from pathlib import Path

def run_command(command: str) -> str:
    """Run a terminal/shell command on the local machine and return stdout and stderr."""
    try:
        # Standard shell execution (cmd on Windows, sh/bash on Unix)
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=120  # Safeguard timeout
        )
        output = []
        if result.stdout:
            output.append(result.stdout)
        if result.stderr:
            output.append(f"Stderr:\n{result.stderr}")
        
        return "\n".join(output) if output else "Command executed successfully with no output."
    except subprocess.TimeoutExpired:
        return "Error: Command timed out after 120 seconds."
    except Exception as e:
        return f"Error executing command: {str(e)}"


def read_file(path: str, start_line: int = 1, end_line: int = None) -> str:
    """Read contents of a file. Supports line range window (1-indexed)."""
    try:
        abs_path = Path(path).resolve()
        if not abs_path.is_file():
            return f"Error: File '{path}' does not exist or is not a file."
        
        with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
            
        total_lines = len(lines)
        if not lines:
            return "File is empty."
            
        start = max(1, start_line)
        end = total_lines if end_line is None else min(total_lines, end_line)
        
        if start > total_lines:
            return f"Error: start_line {start} is greater than file length {total_lines}."
            
        selected_lines = lines[start-1:end]
        content = "".join(selected_lines)
        return f"--- File: {abs_path} (Lines {start}-{end} of {total_lines}) ---\n{content}"
    except Exception as e:
        return f"Error reading file: {str(e)}"

def write_file(path: str, content: str) -> str:
    """Create or overwrite a file with the provided content."""
    try:
        abs_path = Path(path).resolve()
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        with open(abs_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"File '{abs_path}' written successfully."
    except Exception as e:
        return f"Error writing file: {str(e)}"

def patch_file(path: str, search: str, replace: str) -> str:
    """Replace an exact matching block of text in a file with a replacement block."""
    try:
        abs_path = Path(path).resolve()
        if not abs_path.is_file():
            return f"Error: File '{path}' does not exist."
            
        with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
            
        if search not in content:
            return f"Error: The exact search block was not found in '{path}'. Please ensure whitespace, indentation, and text match exactly."
            
        # Count occurrences
        count = content.count(search)
        if count > 1:
            return f"Error: Multiple matches ({count}) of search block found. Please provide a more unique context block."
            
        new_content = content.replace(search, replace, 1)
        with open(abs_path, "w", encoding="utf-8") as f:
            f.write(new_content)
        return f"File '{abs_path}' patched successfully."
    except Exception as e:
        return f"Error patching file: {str(e)}"

def list_dir(path: str = ".") -> str:
    """List directory contents (files and directories) with basic size info."""
    try:
        target_path = Path(path).resolve()
        if not target_path.exists():
            return f"Error: Directory '{path}' does not exist."
        if not target_path.is_dir():
            return f"Error: '{path}' is not a directory."
            
        lines = []
        for item in sorted(target_path.iterdir()):
            suffix = "/" if item.is_dir() else ""
            size = f" ({item.stat().st_size} bytes)" if item.is_file() else ""
            lines.append(f"{item.name}{suffix}{size}")
            
        if not lines:
            return f"Directory '{target_path}' is empty."
        return "\n".join(lines)
    except Exception as e:
        return f"Error listing directory: {str(e)}"

def search_grep(pattern: str, path: str = ".", file_pattern: str = "*") -> str:
    """Search for occurrences of a pattern in files recursively under path."""
    try:
        root_path = Path(path).resolve()
        matches = []
        
        # Simple recursive file walk matching file_pattern and searching content
        for root, dirs, files in os.walk(root_path):
            # Skip common venv, git, build, node_modules dirs
            dirs[:] = [d for d in dirs if d not in ('.git', 'node_modules', '__pycache__', 'venv', '.venv')]
            
            for file in files:
                if fnmatch.fnmatch(file, file_pattern):
                    file_path = Path(root) / file
                    try:
                        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                            for i, line in enumerate(f, 1):
                                if pattern in line:
                                    matches.append(f"{file_path.relative_to(root_path)}:{i}: {line.strip()}")
                                    if len(matches) >= 100:  # Cap results
                                        matches.append("... [too many matches, truncated]")
                                        return "\n".join(matches)
                    except Exception:
                        pass
                        
        if not matches:
            return f"No matches found for '{pattern}'."
        return "\n".join(matches)
    except Exception as e:
        return f"Error searching: {str(e)}"

# Registry of tools for easy agent calling
TOOL_REGISTRY = {
    "run_command": run_command,
    "read_file": read_file,
    "write_file": write_file,
    "patch_file": patch_file,
    "list_dir": list_dir,
    "search_grep": search_grep
}

# Standard OpenAI-style tool declarations to send to LLMs
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a terminal/shell command on the local machine and return stdout and stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The exact shell command to run."}
                },
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read contents of a file with optional line range window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "The path to the file to read."},
                    "start_line": {"type": "integer", "description": "Starting line number (1-indexed). Defaults to 1."},
                    "end_line": {"type": "integer", "description": "Ending line number (inclusive). Optional."}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file with new content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "The path of the file to write."},
                    "content": {"type": "string", "description": "The content to write to the file."}
                },
                "required": ["path", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "patch_file",
            "description": "Replace an exact block of text in a file with a replacement block.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "The path of the file to modify."},
                    "search": {"type": "string", "description": "The exact string block to find. Must match whitespace/indentation perfectly."},
                    "replace": {"type": "string", "description": "The replacement string block."}
                },
                "required": ["path", "search", "replace"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List directory contents (files and directories) with basic size info.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path. Defaults to '.'."}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_grep",
            "description": "Search recursively for a string pattern in files under path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "The text pattern to find."},
                    "path": {"type": "string", "description": "Directory path to start search. Defaults to '.'."},
                    "file_pattern": {"type": "string", "description": "Glob pattern for file names to search. Defaults to '*'."}
                },
                "required": ["pattern"]
            }
        }
    }
]
