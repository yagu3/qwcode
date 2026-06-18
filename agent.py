import os
import json
import re
from rich.console import Console
from rich.panel import Panel
from rich.status import Status
from rich.markdown import Markdown
from config import load_config
from tools import TOOL_REGISTRY, TOOL_SCHEMAS

console = Console()

class Agent:
    def __init__(self):
        self.config = load_config()
        self.provider = self.config.get("provider", "local")
        self.model = self.config.get("model", "")
        self.system_prompt = self.config.get("system_prompt", "")
        self.history = []

    def update_config(self):
        self.config = load_config()
        self.provider = self.config.get("provider", "local")
        self.model = self.config.get("model", "")
        self.system_prompt = self.config.get("system_prompt", "")

    def reset_history(self):
        self.history = []

    def _optimize_context(self):
        """Optimizes context memory dynamically to prevent context-overflow crash."""
        if len(self.history) <= 6:
            return
            
        # 1. Compress older tool outputs to save massive token budgets
        for i in range(len(self.history) - 6):
            msg = self.history[i]
            if msg.get("role") == "tool" and msg.get("content"):
                content = msg["content"]
                if len(content) > 500:
                    msg["content"] = content[:500] + "\n... [Output truncated for memory optimization] ..."
        
        # 2. Approximate token usage by character count
        total_chars = sum(len(str(m)) for m in self.history)
        # 8000 characters is roughly 2000 tokens (limit is 2048)
        if total_chars > 8000:
            console.print("[dim yellow]⚡ Re-contextualizing agent memory to optimize speed & context limit...[/dim yellow]")
            # Keep the initial objective (first message) and system prompt
            first_msg = self.history[0]
            # Keep the last 6 turns (the immediate interactive context)
            recent_msgs = self.history[-6:]
            
            new_history = [first_msg]
            new_history.append({
                "role": "system", 
                "content": "[Context Optimizer: Older turns summarized/cleared to maintain extreme speed and context availability.]"
            })
            new_history.extend(recent_msgs)
            self.history = new_history

    def run(self, user_message: str):
        """Main coding agent loop with multi-turn tool execution & rolling context optimization."""
        self.history.append({"role": "user", "content": user_message})
        
        max_turns = 10
        turn = 0
        recent_tool_signatures = []
        
        while turn < max_turns:
            turn += 1
            # Optimize context before calling the model
            self._optimize_context()
            
            label = "Local Model" if self.provider == "local" else "Local Server"
            with Status(f"[bold yellow]Thinking ({label})...[/bold yellow]", console=console) as status:
                try:
                    if self.provider == "local_server":
                        response_text, tool_calls = self._call_local_server()
                    else:
                        response_text, tool_calls = self._call_local_model()
                except Exception as e:
                    console.print(f"[bold red]Inference Error:[/bold red] {str(e)}")
                    return f"Error executing local model: {str(e)}"
            
            # If there are no tool calls, return the text response
            if not tool_calls:
                if response_text:
                    self.history.append({"role": "assistant", "content": response_text})
                    return response_text
                return "No response received from the model."
            
            # Loop detection
            call_sig = [(tc["name"], sorted(tc["arguments"].items()) if isinstance(tc.get("arguments"), dict) else str(tc.get("arguments"))) for tc in tool_calls]
            if recent_tool_signatures and recent_tool_signatures[-1] == call_sig:
                console.print("[bold red]⚠️ Loop Detected: The model is repeatedly calling the same tools. Stopping execution.[/bold red]")
                return "Tool execution halted: Infinite loop prevention triggered."
            recent_tool_signatures.append(call_sig)

            # If we received a response text alongside tool calls, add it and print it
            if response_text:
                console.print(Markdown(response_text))
                self.history.append({"role": "assistant", "content": response_text})
                
            # Process tool calls
            tool_outputs = []
            for tool_call in tool_calls:
                name = tool_call["name"]
                args = tool_call["arguments"]
                call_id = tool_call.get("id", "call_default")
                
                console.print(f"[bold cyan]🔧 Executing Tool:[/bold cyan] [green]{name}[/green] with arguments: [dim]{json.dumps(args)}[/dim]")
                
                if name in TOOL_REGISTRY:
                    try:
                        output = TOOL_REGISTRY[name](**args)
                    except Exception as e:
                        output = f"Error executing tool {name}: {str(e)}"
                else:
                    output = f"Error: Tool '{name}' is not registered."
                
                preview = output[:300] + "..." if len(output) > 300 else output
                console.print(Panel(preview, title=f"Output: {name}", border_style="dim"))
                
                tool_outputs.append({
                    "call_id": call_id,
                    "name": name,
                    "output": output
                })
            
            self._append_tool_history(tool_calls, tool_outputs)
            
        return "Max tool execution turns reached."

    def _parse_json_robust(self, text: str):
        text = text.strip()
        if text.startswith("```"):
            first_newline = text.find("\n")
            if first_newline != -1:
                text = text[first_newline:].strip()
            if text.endswith("```"):
                text = text[:-3].strip()
        
        try:
            return json.loads(text)
        except Exception:
            pass
            
        import ast
        try:
            val = ast.literal_eval(text)
            if isinstance(val, dict):
                return val
        except Exception:
            pass
            
        try:
            cleaned = text.replace('\n', '\\n').replace('\r', '\\r')
            return json.loads(cleaned)
        except Exception:
            pass
            
        return json.loads(text)

    def _call_local_model(self):
        from local_model import generate_local_response
        
        original_prompt = self.system_prompt
        tool_instructions = (
            "\n\nYou have access to the following tools:\n"
            f"{json.dumps(TOOL_SCHEMAS, indent=2)}\n\n"
            "To invoke a tool, output a JSON block wrapped in <tool_call> tags like this:\n"
            "<tool_call>\n{\n  \"name\": \"tool_name\",\n  \"arguments\": {\"arg1\": \"val1\"}\n}\n</tool_call>\n"
            "Output text explaining your thoughts, then call a tool if needed. Do not output anything else in the tool call tag."
        )
        self.system_prompt = original_prompt + tool_instructions
        
        try:
            response_text = generate_local_response(self.system_prompt, self.history)
        finally:
            self.system_prompt = original_prompt
            
        tool_calls = []
        pattern = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
        matches = pattern.findall(response_text)
        
        for match in matches:
            try:
                tc = self._parse_json_robust(match)
                tc_id = f"local_call_{len(tool_calls)}"
                tool_calls.append({
                    "id": tc_id,
                    "name": tc["name"],
                    "arguments": tc["arguments"]
                })
            except Exception as e:
                console.print(f"[bold red]Failed to parse tool call:[/bold red] {match.strip()} - {e}")
                
        clean_text = pattern.sub("", response_text).strip()
        return clean_text, tool_calls

    def _call_local_server(self):
        from openai import OpenAI
        server_url = self.config.get("local_server_url", "http://localhost:8080/v1")
        client = OpenAI(base_url=server_url, api_key="local_server")
        
        messages = [{"role": "system", "content": self.system_prompt}]
        for msg in self.history:
            m = {"role": msg["role"], "content": msg.get("content", "")}
            if "tool_calls" in msg:
                m["tool_calls"] = []
                for tc in msg["tool_calls"]:
                    m["tool_calls"].append({
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["arguments"])
                        }
                    })
            if msg["role"] == "tool":
                m["tool_call_id"] = msg["tool_call_id"]
            messages.append(m)

        cleaned_messages = []
        for m in messages:
            cleaned_m = {k: v for k, v in m.items() if v is not None}
            cleaned_messages.append(cleaned_m)

        response = client.chat.completions.create(
            model=self.model or "local",
            messages=cleaned_messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto"
        )
        
        choice = response.choices[0]
        response_text = choice.message.content
        tool_calls = []
        
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                tool_calls.append({
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": self._parse_json_robust(tc.function.arguments)
                })
                
        return response_text, tool_calls

    def _append_tool_history(self, tool_calls, tool_outputs):
        self.history.append({
            "role": "assistant",
            "content": None,
            "tool_calls": tool_calls
        })
        for output in tool_outputs:
            self.history.append({
                "role": "tool",
                "name": output["name"],
                "tool_call_id": output["call_id"],
                "content": output["output"]
            })
