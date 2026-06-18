import sys
import os
import io

# Force stdout/stderr to use UTF-8 on Windows
if sys.platform == "win32":
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
    except Exception:
        pass

from pathlib import Path
from dotenv import load_dotenv
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table

# Load local environment variables if any
load_dotenv()

from agent import Agent
from config import load_config, save_config

console = Console()

CLI_STYLE = Style.from_dict({
    'prompt': '#00E5FF bold',       # Next-gen Cyan
    'provider': '#FF007F italic',    # Hot Pink
    'model': '#ADFF2F bold',         # Neon Green
})

def show_welcome():
    console.print()
    console.print("[bold #00E5FF]⚡=======================================================⚡[/bold #00E5FF]")
    console.print("[bold #FF007F]           💻 QW CODE — Next-Gen AI Dev Terminal (no cap)[/bold #FF007F]")
    console.print("[bold #ADFF2F]      Ultra-Fast Workspace Agent & Gen-Z Context-Roller[/bold #ADFF2F]")
    console.print("[bold #00E5FF]⚡=======================================================⚡[/bold #00E5FF]")
    console.print(
        "[bold #00E5FF]Commands:[/bold #00E5FF] [bold #FF007F]/help[/bold #FF007F], [bold #FF007F]/config[/bold #FF007F], "
        "[bold #FF007F]/download[/bold #FF007F], [bold #FF007F]/models[/bold #FF007F], [bold #FF007F]/scan[/bold #FF007F], "
        "[bold #FF007F]/reset[/bold #FF007F], [bold #FF007F]/clear[/bold #FF007F], [bold #FF007F]/exit[/bold #FF007F]\n"
        "[dim]Press [bold white]Enter[/bold white] to send. Context-Rolling Optimizer is active.[/dim]"
    )
    console.print()

def show_help():
    table = Table(title="Available Workspace Agent Commands", border_style="cyan")
    table.add_column("Command", style="bold yellow")
    table.add_column("Description", style="white")
    
    table.add_row("/help", "Show this help menu")
    table.add_row("/config", "View or change system config")
    table.add_row("/download <repo> [file]", "Download models from HF")
    table.add_row("/models", "Load or unload models")
    table.add_row("/scan", "Scan system drives for GGUFs")
    table.add_row("/reset", "Reset chat history")
    table.add_row("/clear", "Clear screen")
    table.add_row("/exit", "Exit session")
    
    console.print(table)

def handle_config_command(agent: Agent):
    config = load_config()
    console.print("\n[bold cyan]🔧 Current Configuration:[/bold cyan]")
    
    table = Table(border_style="dim")
    table.add_column("Setting", style="bold yellow")
    table.add_column("Value", style="green")
    
    table.add_row("Provider", config.get("provider", "local"))
    table.add_row("Model", config.get("model", "None Loaded"))
    table.add_row("Local Server URL", config.get("local_server_url", "http://localhost:8080/v1"))
    table.add_row("HF Token", "***" if config.get("hf_token") else "Not Set")
    
    console.print(table)

def handle_download_command(user_input: str):
    parts = user_input.split(" ", 2)
    if len(parts) < 2:
        console.print("[red]Usage: /download <repo_id> [filename][/red]")
        return
    repo_id = parts[1]
    filename = parts[2] if len(parts) > 2 else None
    
    from local_model import download_hf_model
    result = download_hf_model(repo_id, filename)
    console.print(f"[green]{result}[/green]")

def handle_models_command(agent: Agent):
    from local_model import list_downloaded_models, load_local_model, unload_current_model
    
    models = list_downloaded_models()
    if not models:
        console.print("[yellow]No local models loaded. Use [/yellow][cyan]/download[/cyan]")
        return
        
    console.print("\n[bold cyan]📂 Available Models:[/bold cyan]")
    table = Table(border_style="dim")
    table.add_column("ID", style="bold yellow")
    table.add_column("Model Name", style="white")
    table.add_column("Size", style="green")
    
    for i, m in enumerate(models, 1):
        table.add_row(str(i), m["name"], f"{m['size_gb']} GB")
        
    console.print(table)
    choice = input("models> ").strip()
    if not choice:
        return
    if choice.isdigit():
        choice = f"load {choice}"
    if choice == "unload":
        unload_current_model()
        console.print("[green]Model unloaded.[/green]")
    elif choice.startswith("load "):
        try:
            idx = int(choice.split(" ")[1]) - 1
            if 0 <= idx < len(models):
                selected = models[idx]["name"]
                msg = load_local_model(selected)
                console.print(f"[green]{msg}[/green]")
                config = load_config()
                config["provider"] = "local"
                config["model"] = selected
                save_config(config)
                agent.update_config()
            else:
                console.print("[red]Invalid index.[/red]")
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")

def main():
    agent = Agent()
    
    # Background scan
    import threading
    from local_model import scan_drives_for_ggufs
    threading.Thread(target=scan_drives_for_ggufs, args=(True,), daemon=True).start()
    
    show_welcome()
    
    if agent.model:
        from local_model import load_local_model
        msg = load_local_model(agent.model)
        console.print(f"[green]{msg}[/green]")

    history_file = Path.home() / ".qwc_history_repl"
    session = None
    try:
        session = PromptSession(
            history=FileHistory(str(history_file)),
            auto_suggest=AutoSuggestFromHistory(),
            style=Style.from_dict({
                'prompt': '#00E5FF bold',
                'provider': '#FF007F italic',
                'model': '#ADFF2F bold',
            })
        )
    except Exception:
        pass
        
    while True:
        try:
            prompt_html = f"⚡ <prompt>QW Code</prompt> (<provider>{agent.provider}</provider>:<model>{agent.model or 'no model loaded'}</model>) 🚀 "
            
            if session is not None:
                try:
                    user_input = session.prompt(HTML(prompt_html)).strip()
                except (KeyboardInterrupt, EOFError):
                    raise
                except Exception:
                    prompt_str = f"⚡ QW Code ({agent.provider}:{agent.model or 'no model loaded'}) 🚀 "
                    user_input = input(prompt_str).strip()
            else:
                prompt_str = f"⚡ QW Code ({agent.provider}:{agent.model or 'no model loaded'}) 🚀 "
                user_input = input(prompt_str).strip()

            if not user_input:
                continue
                
            if user_input.startswith("/"):
                cmd = user_input.split(" ")[0].lower()
                if cmd in ["/exit", "/quit"]:
                    console.print("[bold yellow]Exiting workspace session...[/bold yellow]")
                    sys.exit(0)
                elif cmd == "/help":
                    show_help()
                elif cmd == "/clear":
                    os.system('cls' if os.name == 'nt' else 'clear')
                    show_welcome()
                elif cmd == "/reset":
                    agent.reset_history()
                    console.print("[bold green]Agent history reset. Workspace cache cleared.[/bold green]")
                elif cmd == "/config":
                    handle_config_command(agent)
                elif cmd == "/download":
                    handle_download_command(user_input)
                elif cmd == "/models":
                    handle_models_command(agent)
                elif cmd == "/scan":
                    from local_model import scan_drives_for_ggufs
                    scan_drives_for_ggufs()
                else:
                    console.print(f"[red]Unknown command: {user_input}[/red]")
                continue

            response = agent.run(user_input)
            
            console.print()
            console.print("[bold #00E5FF]⚡ QW Code:[/bold #00E5FF]")
            console.print(Markdown(response))
            console.print()
            
        except KeyboardInterrupt:
            console.print("\n[yellow]Type /exit to quit.[/yellow]")
            continue
        except EOFError:
            break
        except Exception as e:
            console.print(f"[bold red]Error:[/bold red] {e}")

if __name__ == "__main__":
    main()
