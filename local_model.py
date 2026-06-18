import os
import gc
import subprocess
import time
import requests
import atexit

from pathlib import Path
from rich.console import Console
from huggingface_hub import snapshot_download, hf_hub_download
from config import get_hf_token, load_config

console = Console()

# Cache directory for local models
MODELS_DIR = Path.home() / ".qwc_models"
MODELS_DIR.mkdir(exist_ok=True)

# Loaded model singleton and background server process
_CURRENT_MODEL = None
_CURRENT_TOKENIZER = None
_CURRENT_MODEL_NAME = None
_SERVER_PROCESS = None


def get_hardware_info():
    """Detect available system hardware resources for optimization."""
    info = {"device": "cpu", "vram_gb": 0.0, "cores": os.cpu_count() or 4}
    try:
        import torch
        if torch.cuda.is_available():
            info["device"] = "cuda"
            # Get VRAM in GB
            vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            info["vram_gb"] = round(vram, 2)
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info

def download_hf_model(repo_id: str, filename: str = None) -> str:
    """Download a repository or a specific file (e.g. GGUF) from Hugging Face."""
    try:
        console.print(f"[bold cyan]HF Downloader:[/bold cyan] Fetching [green]{repo_id}[/green]...")
        token = get_hf_token()
        token_arg = token if token else None
        
        # If a single file is specified (e.g. GGUF)
        if filename:
            dest = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                cache_dir=str(MODELS_DIR / "cache"),
                local_dir=str(MODELS_DIR / repo_id.replace("/", "_")),
                local_dir_use_symlinks=False,
                token=token_arg
            )
            return f"Downloaded file '{filename}' from '{repo_id}' to: {dest}"
        else:
            # Download entire repository snapshot
            dest = snapshot_download(
                repo_id=repo_id,
                cache_dir=str(MODELS_DIR / "cache"),
                local_dir=str(MODELS_DIR / repo_id.replace("/", "_")),
                local_dir_use_symlinks=False,
                ignore_patterns=["*.msgpack", "*.h5", "*.ot", "*.bin"], # prioritize safetensors
                token=token_arg
            )
            return f"Downloaded repository '{repo_id}' to: {dest}"
    except Exception as e:
        return f"Error downloading from Hugging Face: {str(e)}"


GGUF_CACHE_FILE = Path.home() / ".qwc_gguf_cache.json"

def is_text_generation_model(model_dir: Path) -> bool:
    """Check if the downloaded HF model is a text-generation Causal LM model."""
    config_path = model_dir / "config.json"
    if not config_path.exists():
        # Fallback check if it contains model weights
        return any(model_dir.glob("*.safetensors")) or any(model_dir.glob("*.bin"))
    try:
        import json
        with open(config_path, "r") as f:
            cfg = json.load(f)
        
        # Check architectures
        archs = cfg.get("architectures", [])
        for arch in archs:
            if any(term in arch for term in ["CausalLM", "LMHeadModel", "GPT", "ModelForSeq2SeqLM"]):
                return True
        
        # Check model_type
        text_gen_types = {"llama", "qwen", "qwen2", "phi3", "phi", "gemma", "gemma2", "mistral", "mixtral", "falcon", "gpt2", "gpt_neox"}
        if cfg.get("model_type") in text_gen_types:
            return True
    except Exception:
        pass
    return False

def is_gguf_text_model(file_path: Path) -> bool:
    """Check if a GGUF file is a text model by reading general metadata terms in header and size."""
    try:
        # Filter out vocabulary or helper files by filename
        name_lower = file_path.name.lower()
        if "vocab" in name_lower:
            return False
            
        # Check size (real text LLMs are at least 100MB, e.g. Qwen-0.5B-Chat is ~350MB)
        size_bytes = file_path.stat().st_size
        if size_bytes < 100 * 1024 * 1024:
            return False

        with open(file_path, "rb") as f:
            header = f.read(1024 * 16) # read first 16KB header space
            if header[:4] != b"GGUF":
                return False
            # Exclude obvious non-text models like stable diffusion or whisper
            for term in [b"whisper", b"diffusion", b"vae", b"unet", b"clip"]:
                if term in header.lower():
                    return False
            # Check for general text architectures
            for term in [b"general.architecture", b"llama", b"qwen", b"gemma", b"phi", b"mistral"]:
                if term in header.lower():
                    return True
    except Exception:
        pass
    return False

def scan_drives_for_ggufs(silent: bool = False):
    """Scan all system drives for text-gen .gguf files, skipping system directories."""
    import string
    import json
    
    drives = []
    if os.name == 'nt':
        import ctypes
        bitmask = ctypes.windll.kernel32.GetLogicalDrives()
        for letter in string.ascii_uppercase:
            if bitmask & 1:
                drives.append(f"{letter}:\\")
            bitmask >>= 1
    else:
        drives = ["/"]
        
    found_files = []
    seen_paths = set()
    skip_dirs = {
        "windows", "program files", "program files (x86)", "appdata", "local",
        "system volume information", "$recycle.bin", ".git", "node_modules", "venv", ".venv"
    }
    
    if not silent:
        console.print("[bold yellow]Scanning all system drives for text-gen GGUF files (this may take a minute)...[/bold yellow]")
    
    for drive in drives:
        if not silent:
            console.print(f"[dim]Scanning drive {drive}...[/dim]")
        for root, dirs, files in os.walk(drive):
            # Prune directories in place to optimize search speed
            dirs[:] = [d for d in dirs if d.lower() not in skip_dirs and not d.startswith('.')]
            
            for file in files:
                if file.endswith(".gguf"):
                    full_path = Path(root) / file
                    path_str = str(full_path.resolve())
                    if path_str not in seen_paths and is_gguf_text_model(full_path):
                        seen_paths.add(path_str)
                        try:
                            size_bytes = full_path.stat().st_size
                            size_gb = round(size_bytes / (1024 ** 3), 2)
                            found_files.append({
                                "name": f"Local GGUF: {file}",
                                "path": path_str,
                                "size_gb": size_gb,
                                "type": "gguf"
                            })
                            if not silent:
                                console.print(f"[green]Found text-gen GGUF:[/green] {file} ({size_gb} GB)")
                        except Exception:
                            pass
                        
    try:
        with open(GGUF_CACHE_FILE, "w") as f:
            json.dump(found_files, f, indent=4)
        if not silent:
            console.print(f"[bold green]Scan complete![/bold green] Found {len(found_files)} text-gen GGUF models. Cache updated.")
    except Exception as e:
        if not silent:
            console.print(f"[red]Failed to save GGUF cache: {e}[/red]")
        
    return found_files

def list_downloaded_models():
    """List downloaded HF text-gen models and scanned GGUF files."""
    models = []
    seen_paths = set()
    
    # 1. Add standard HF downloaded models (filtered for text-gen)
    for item in MODELS_DIR.iterdir():
        if item.is_dir() and item.name != "cache":
            if is_text_generation_model(item):
                files = list(item.glob("**/*"))
                size_bytes = sum(f.stat().st_size for f in files if f.is_file())
                size_gb = round(size_bytes / (1024 ** 3), 2)
                path_str = str(item.resolve())
                seen_paths.add(path_str)
                models.append({
                    "name": item.name.replace("_", "/"),
                    "path": path_str,
                    "size_gb": size_gb,
                    "type": "hf"
                })
            
    # 2. Add cached GGUF models from scanner
    if GGUF_CACHE_FILE.exists():
        try:
            import json
            with open(GGUF_CACHE_FILE, "r") as f:
                scanned_models = json.load(f)
                # Verify that files still exist and are text models
                for sm in scanned_models:
                    p = Path(sm["path"])
                    path_str = str(p.resolve())
                    if path_str not in seen_paths and p.exists() and is_gguf_text_model(p):
                        seen_paths.add(path_str)
                        # Ensure absolute path is used
                        sm["path"] = path_str
                        models.append(sm)
        except Exception:
            pass
            
    return models



def stop_llama_server():
    """Stop the running background llama-server subprocess if active."""
    global _SERVER_PROCESS
    if _SERVER_PROCESS is not None:
        console.print("[dim]Stopping background llama-server...[/dim]")
        try:
            _SERVER_PROCESS.terminate()
            _SERVER_PROCESS.wait(timeout=5)
        except Exception:
            try:
                _SERVER_PROCESS.kill()
            except Exception:
                pass
        _SERVER_PROCESS = None

def start_llama_server(model_path: str, server_path: str, port: int = 8080, silent: bool = False) -> bool:
    """Start the llama-server.exe executable in the background with auto-detection."""
    global _SERVER_PROCESS
    stop_llama_server()
    
    # Auto-detect server_path fallback
    detected_path = None
    candidates = [
        server_path,
        str(Path(__file__).parent / "llama-bin-tqp" / "llama-server.exe"),
        str(Path(__file__).parent / "llama-bin-tqp" / "llama-server"),
        "E:\\qwcode\\llama-bin-tqp\\llama-server.exe",
        "D:\\projects\\lara\\llama-bin-tqp\\llama-server.exe",
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            detected_path = cand
            break
            
    if not detected_path:
        if not silent:
            console.print(f"[bold red]Error:[/bold red] llama-server executable not found. Looked in: {candidates}. Please configure the correct path in `/config`.")
        return False
        
    cmd = [
        detected_path,
        "--model", model_path,
        "--port", str(port),
        "--n-gpu-layers", "-1",  # Max settings (utilize GPU if possible)
        "--ctx-size", "2048"
    ]
    
    if not silent:
        console.print(f"[bold yellow]Launching llama-server in background...[/bold yellow]")
    try:
        # Redirect stdout/stderr to null to avoid spamming the prompt console
        _SERVER_PROCESS = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        )
        
        # Wait for the server to become ready by pinging the models endpoint
        url = f"http://localhost:{port}/v1/models"
        max_attempts = 30
        for i in range(max_attempts):
            time.sleep(1)
            try:
                r = requests.get(url, timeout=1)
                if r.status_code == 200:
                    if not silent:
                        console.print(f"[bold green]llama-server is ready on port {port}![/bold green]")
                    return True
            except Exception:
                pass
            # Check if process crashed early
            if _SERVER_PROCESS.poll() is not None:
                if not silent:
                    console.print("[bold red]Error:[/bold red] llama-server process terminated unexpectedly during startup.")
                return False
                
        if not silent:
            console.print("[bold red]Error:[/bold red] llama-server did not become ready in time.")
        return False
    except Exception as e:
        if not silent:
            console.print(f"[bold red]Error starting llama-server:[/bold red] {e}")
        return False

def load_local_model(model_name: str):
    """Load and optimize the selected model dynamically based on hardware limits."""
    global _CURRENT_MODEL, _CURRENT_TOKENIZER, _CURRENT_MODEL_NAME
    
    # If already loaded, skip reloading
    if _CURRENT_MODEL_NAME == model_name and (_CURRENT_MODEL is not None or _SERVER_PROCESS is not None):
        return f"Model '{model_name}' is already loaded and active."
        
    # Free existing memory
    unload_current_model()
    
    all_models = list_downloaded_models()
    model_info = next((m for m in all_models if m["name"] == model_name), None)
    if not model_info:
        return f"Error: Model '{model_name}' is not found in downloaded HF folder or scanned cache."
 
    hw = get_hardware_info()
    console.print(f"[bold cyan]Hardware Detected:[/bold cyan] Device: [green]{hw['device'].upper()}[/green], VRAM: [green]{hw['vram_gb']} GB[/green], CPU Cores: [green]{hw['cores']}[/green]")
    console.print("[bold yellow]Optimizing and Loading Model (MAX Settings)...[/bold yellow]")
 
    # Check GGUF type
    if model_info.get("type") == "gguf":
        # Load GGUF directly using native llama-cpp-python bindings for better VRAM optimization and CPU fallback
        try:
            from llama_cpp import Llama
        except ImportError:
            return "Error: llama-cpp-python is not installed. Please install it using 'pip install llama-cpp-python' to run GGUF models locally."

        try:
            # -1 offloads all layers to CUDA GPU if GPU is present
            n_gpu_layers = -1 if hw["device"] == "cuda" else 0
            
            # If the model size exceeds VRAM (minus headroom), start with a safe partial offload limit
            if hw["device"] == "cuda" and model_info["size_gb"] >= (hw["vram_gb"] - 1.5):
                n_gpu_layers = 15 # Safe partial offload to avoid Out-Of-Memory
                console.print(f"[yellow]Model size ({model_info['size_gb']} GB) is near/exceeds VRAM limit ({hw['vram_gb']} GB). Using safe partial offload: n_gpu_layers={n_gpu_layers}[/yellow]")
            else:
                console.print(f"[bold yellow]Loading GGUF natively with n_gpu_layers={n_gpu_layers}...[/bold yellow]")
            
            try:
                model = Llama(
                    model_path=model_info["path"],
                    n_ctx=2048,
                    n_gpu_layers=n_gpu_layers,
                    verbose=False
                )
            except Exception as first_err:
                if n_gpu_layers != 0:
                    console.print(f"[yellow]Failed loading on GPU ({first_err}). Retrying with pure CPU offload (n_gpu_layers=0)...[/yellow]")
                    model = Llama(
                        model_path=model_info["path"],
                        n_ctx=2048,
                        n_gpu_layers=0,
                        verbose=False
                    )
                else:
                    raise first_err
                    
            _CURRENT_MODEL = model
            _CURRENT_TOKENIZER = "gguf_native"
            _CURRENT_MODEL_NAME = model_name
            return f"Successfully loaded GGUF model '{model_name}'."
        except Exception as e:
            return f"Error loading GGUF model: {str(e)}"



    # Standard PyTorch / SafeTensors model loading
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError:
        return "Error: PyTorch or Transformers libraries are missing."

    model_dir = Path(model_info["path"])

    try:
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Optimization configuration
        kwargs = {
            "pretrained_model_name_or_path": str(model_dir),
            "trust_remote_code": True,
        }

        # Apply optimal device and quantization configs
        if hw["device"] == "cuda":
            # If we have GPU
            kwargs["device_map"] = "auto"
            
            # Determine best float precision
            if torch.cuda.is_bf16_supported():
                kwargs["torch_dtype"] = torch.bfloat16
            else:
                kwargs["torch_dtype"] = torch.float16

            # If VRAM is constrained (e.g. less than 12GB), load in quantized mode (4-bit/8-bit)
            if hw["vram_gb"] < 14.0:
                console.print("[yellow]Low/Medium VRAM detected relative to standard LLMs. Enabling 4-bit Quantization (bitsandbytes) to maximize performance...[/yellow]")
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16 if not torch.cuda.is_bf16_supported() else torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True
                )
                kwargs["quantization_config"] = quantization_config
            else:
                console.print("[green]High VRAM detected. Running model in native FP16/BF16 precision...[/green]")
                
            kwargs["attn_implementation"] = "sdpa"
        else:
            # CPU Optimized Loading
            console.print("[yellow]No CUDA GPU found. Loading on CPU with thread optimizations...[/yellow]")
            torch.set_num_threads(max(1, hw["cores"] - 1))
            kwargs["device_map"] = "cpu"
            kwargs["torch_dtype"] = torch.float32

        model = AutoModelForCausalLM.from_pretrained(**kwargs)
        
        # Save to singleton
        _CURRENT_MODEL = model
        _CURRENT_TOKENIZER = tokenizer
        _CURRENT_MODEL_NAME = model_name
        
        return f"Successfully loaded '{model_name}' on {hw['device'].upper()} with optimized hardware settings."
        
    except Exception as e:
        unload_current_model()
        return f"Error loading model: {str(e)}"

def unload_current_model():
    """Unload model and free GPU/CPU memory."""
    global _CURRENT_MODEL, _CURRENT_TOKENIZER, _CURRENT_MODEL_NAME
    # Stop background llama-server process if active
    stop_llama_server()
    
    if _CURRENT_MODEL is not None:
        console.print("[dim]Unloading active model and freeing memory...[/dim]")
        if _CURRENT_MODEL != "llama_server_process":
            del _CURRENT_MODEL
            del _CURRENT_TOKENIZER
        _CURRENT_MODEL = None
        _CURRENT_TOKENIZER = None
        _CURRENT_MODEL_NAME = None
        
        # Collect garbage and empty CUDA cache
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

def generate_local_response(prompt: str, messages: list) -> str:
    """Generate tokens locally from the loaded model model singleton."""
    global _CURRENT_MODEL, _CURRENT_TOKENIZER
    if _CURRENT_MODEL is None or _CURRENT_TOKENIZER is None:
        return "Error: No local model is currently loaded. Load one using `/models` command or configuration."

    try:
        # Build prompt chat template
        formatted_msgs = []
        for m in messages:
            # Map role
            role = m["role"]
            if role == "tool":
                role = "user" # Map tool result logs as user context inputs
            formatted_msgs.append({"role": role, "content": m.get("content") or ""})

        # GGUF background llama-server completions
        if _CURRENT_TOKENIZER == "local_server_backend":
            from openai import OpenAI
            client = OpenAI(base_url="http://localhost:8080/v1", api_key="local_server")
            response = client.chat.completions.create(
                model="local",
                messages=formatted_msgs,
                max_tokens=2048,
                temperature=0.7,
                top_p=0.9
            )
            return response.choices[0].message.content

        # GGUF native completions
        if _CURRENT_TOKENIZER == "gguf_native":
            response = _CURRENT_MODEL.create_chat_completion(
                messages=formatted_msgs,
                max_tokens=2048,
                temperature=0.7,
                top_p=0.9
            )
            return response["choices"][0]["message"]["content"]

        # Apply chat template for PyTorch transformers
        input_ids = _CURRENT_TOKENIZER.apply_chat_template(
            formatted_msgs,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(_CURRENT_MODEL.device)

        # Generate response
        outputs = _CURRENT_MODEL.generate(
            input_ids,
            max_new_tokens=2048,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=_CURRENT_TOKENIZER.eos_token_id
        )

        response_ids = outputs[0][input_ids.shape[-1]:]
        response = _CURRENT_TOKENIZER.decode(response_ids, skip_special_tokens=True)
        return response
    except Exception as e:
        return f"Generation failed: {str(e)}"

atexit.register(stop_llama_server)



