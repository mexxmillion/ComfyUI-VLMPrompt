"""
ComfyUI-VLMPrompt: Standalone VLM prompt generator using GGUF models.
Supports Qwen3.5 and Gemma 4 via JamePeng's llama-cpp-python fork.
"""

import base64
import gc
import inspect
import io
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

import folder_paths
from .output_cleaner import clean_output

NODE_DIR = Path(__file__).parent
MODELS_CONFIG_PATH = NODE_DIR / "models.json"
PROMPTS_CONFIG_PATH = NODE_DIR / "system_prompts.json"
POSE_BANK_PATH = NODE_DIR / "pose_bank.json"

# ---------------------------------------------------------------------------
# Config loaders
# ---------------------------------------------------------------------------

def _load_models_config():
    if not MODELS_CONFIG_PATH.exists():
        return {"base_dir": "llm/GGUF", "models": {}}
    try:
        with open(MODELS_CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f) or {"base_dir": "llm/GGUF", "models": {}}
    except Exception as exc:
        print(f"[VLMPrompt] models.json load failed: {exc}")
        return {"base_dir": "llm/GGUF", "models": {}}


def _load_prompts_config():
    presets = ["Custom"]
    prompts = {}
    if PROMPTS_CONFIG_PATH.exists():
        try:
            with open(PROMPTS_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f) or {}
            presets = data.get("_preset_prompts") or presets
            prompts = data.get("prompts") or {}
        except Exception as exc:
            print(f"[VLMPrompt] system_prompts.json load failed: {exc}")
    return presets, prompts


MODELS_CATALOG = _load_models_config()
PRESET_NAMES, PRESET_PROMPTS = _load_prompts_config()


def _load_pose_bank():
    if not POSE_BANK_PATH.exists():
        return {}
    try:
        with open(POSE_BANK_PATH, "r", encoding="utf-8") as f:
            return json.load(f) or {}
    except Exception as exc:
        print(f"[VLMPrompt] pose_bank.json load failed: {exc}")
        return {}


POSE_BANK = _load_pose_bank()


def _random_pose_hint(seed: int | None = None) -> str:
    """Pick a random action + expression + micro-movement from the pose bank."""
    rng = random.Random(seed)
    parts = []
    actions = POSE_BANK.get("teasing_actions") or []
    expressions = POSE_BANK.get("facial_expressions") or []
    micros = POSE_BANK.get("body_micro_movements") or []
    if actions:
        parts.append(f"She {rng.choice(actions)}")
    if expressions:
        parts.append(rng.choice(expressions))
    if micros:
        parts.append(f"with a {rng.choice(micros)}")
    return ", ".join(parts) + "." if parts else ""


# ---------------------------------------------------------------------------
# Handler registry
# ---------------------------------------------------------------------------

_HANDLER_MAP = {
    "qwen35": "Qwen35ChatHandler",
    "gemma4": "Gemma4ChatHandler",
    "qwen3vl": "Qwen3VLChatHandler",
    "qwen25vl": "Qwen25VLChatHandler",
    "qwen2vl": "Qwen2VLChatHandler",
}

_QWEN_THINKING_HANDLERS = {"qwen35", "qwen3vl", "qwen25vl", "qwen2vl"}
_THINKING_TOGGLES = ("<|think_on|>", "<|think_off|>", "/no_think", "no_think")


def _has_thinking_toggle(text: str) -> bool:
    lowered = (text or "").lower()
    return any(toggle in lowered for toggle in _THINKING_TOGGLES)


def _disable_qwen_thinking(system_prompt: str, user_prompt: str) -> tuple[str, str]:
    """Prefer fixed Qwen template control, with /no_think as a fallback."""
    system_prompt = system_prompt or ""
    user_prompt = user_prompt or ""
    combined = f"{system_prompt}\n{user_prompt}"
    if not _has_thinking_toggle(combined):
        system_prompt = f"<|think_off|>\n{system_prompt}".strip()
        user_prompt = f"/no_think\n\n{user_prompt}".strip()
    return system_prompt, user_prompt


def _get_chat_handler_class(handler_key: str):
    class_name = _HANDLER_MAP.get(handler_key)
    if not class_name:
        raise ValueError(f"[VLMPrompt] Unknown handler key: {handler_key}")
    try:
        mod = __import__("llama_cpp.llama_chat_format", fromlist=[class_name])
        return getattr(mod, class_name)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            f"[VLMPrompt] Chat handler '{class_name}' not available. "
            f"Install JamePeng's llama-cpp-python fork >= 0.3.30."
        ) from exc


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _resolve_base_dir(base_dir_value: str) -> Path:
    p = Path(base_dir_value)
    if p.is_absolute():
        return p
    return Path(folder_paths.models_dir) / p


def _filter_kwargs(fn, kwargs: dict) -> dict:
    try:
        sig = inspect.signature(fn)
    except Exception:
        return dict(kwargs)
    params = list(sig.parameters.values())
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return dict(kwargs)
    allowed = {
        p.name for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return {k: v for k, v in kwargs.items() if k in allowed}


def _tensor_to_base64_png(tensor) -> str | None:
    if tensor is None:
        return None
    if tensor.ndim == 4:
        tensor = tensor[0]
    arr = (tensor * 255).clamp(0, 255).to(torch.uint8).cpu().numpy()
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _sample_video_frames(video, count: int):
    if video is None:
        return []
    if video.ndim != 4:
        return [video]
    total = int(video.shape[0])
    count = max(int(count), 1)
    if total <= count:
        return [video[i] for i in range(total)]
    idx = np.linspace(0, total - 1, count, dtype=int)
    return [video[i] for i in idx]


def _pick_device(choice: str) -> str:
    if choice == "auto":
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if choice.startswith("cuda") and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _download_file(repo_id: str, filename: str, target_path: Path):
    if target_path.exists():
        print(f"[VLMPrompt] Cached: {target_path}")
        return
    target_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[VLMPrompt] Downloading {filename} from {repo_id} -> {target_path}")
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="model",
        local_dir=str(target_path.parent),
        local_dir_use_symlinks=False,
    )
    dl_path = Path(downloaded)
    if dl_path.exists() and dl_path.resolve() != target_path.resolve():
        dl_path.replace(target_path)
    if not target_path.exists():
        raise FileNotFoundError(f"[VLMPrompt] Download failed: {target_path}")
    print(f"[VLMPrompt] Download complete: {target_path}")


# ---------------------------------------------------------------------------
# VLM Engine
# ---------------------------------------------------------------------------

class VLMEngine:
    def __init__(self):
        self.llm = None
        self.chat_handler = None
        self.current_signature = None
        self.handler_key: str | None = None

    def clear(self):
        """Full VRAM purge."""
        self.llm = None
        self.chat_handler = None
        self.current_signature = None
        self.handler_key = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        print("[VLMPrompt] VRAM purged")

    def _load_model(
        self,
        model_name: str,
        device: str = "auto",
        ctx: int | None = None,
        n_batch: int | None = None,
        gpu_layers: int | None = None,
        image_max_tokens: int | None = None,
        top_k: int | None = None,
        pool_size: int | None = None,
        vision_mode: bool = True,
    ):
        from llama_cpp import Llama

        all_models = MODELS_CATALOG.get("models") or {}
        entry = all_models.get(model_name)
        if not entry:
            raise ValueError(f"[VLMPrompt] Model '{model_name}' not found in models.json")

        base_dir = _resolve_base_dir(MODELS_CATALOG.get("base_dir") or "llm/GGUF")
        defaults = entry.get("defaults") or {}

        # Resolve paths
        repo_id = entry["repo_id"]
        model_filename = entry["model_file"]
        mmproj_filename = entry.get("mmproj_file")
        mmproj_repo = entry.get("mmproj_repo_id") or repo_id

        # Use repo name as subdirectory
        repo_dirname = repo_id.split("/")[-1] if "/" in repo_id else repo_id
        target_dir = base_dir / repo_dirname

        model_path = target_dir / Path(model_filename).name
        mmproj_path = target_dir / Path(mmproj_filename).name if mmproj_filename else None

        # Download if needed
        if not model_path.exists():
            _download_file(repo_id, model_filename, model_path)

        if mmproj_path and not mmproj_path.exists():
            _download_file(mmproj_repo, mmproj_filename, mmproj_path)

        # Resolve parameters
        device_kind = _pick_device(device)
        n_ctx = int(ctx) if ctx is not None else int(defaults.get("context_length", 8192))
        n_batch_val = int(n_batch) if n_batch is not None else int(defaults.get("n_batch", 512))
        n_gpu_layers = int(gpu_layers) if gpu_layers is not None else int(defaults.get("gpu_layers", -1))
        img_max = int(image_max_tokens) if image_max_tokens is not None else int(defaults.get("image_max_tokens", 4096))
        top_k_val = int(top_k) if top_k is not None else int(defaults.get("top_k", 0))
        pool_size_val = int(pool_size) if pool_size is not None else int(defaults.get("pool_size", 4194304))

        if device_kind != "cuda":
            n_gpu_layers = 0

        # Check signature to avoid redundant reload
        signature = (
            str(model_path), str(mmproj_path or ""), vision_mode,
            n_ctx, n_batch_val, n_gpu_layers, img_max, top_k_val, pool_size_val,
        )
        if self.llm is not None and self.current_signature == signature:
            return

        self.clear()

        # Load chat handler for vision (skip entirely in text-only mode)
        has_mmproj = vision_mode and mmproj_path is not None and mmproj_path.exists()
        self.chat_handler = None
        self.handler_key = entry.get("handler", "qwen35")
        if has_mmproj:
            handler_key = self.handler_key
            handler_cls = _get_chat_handler_class(handler_key)
            # Base kwargs all handlers accept
            handler_kwargs = {
                "clip_model_path": str(mmproj_path),
                "verbose": False,
            }
            # Handler-specific kwargs
            if handler_key == "gemma4":
                handler_kwargs["enable_thinking"] = False  # Don't waste tokens on thinking
            elif handler_key == "qwen3vl":
                handler_kwargs["image_max_tokens"] = img_max
                handler_kwargs["force_reasoning"] = False
            elif handler_key == "qwen35":
                handler_kwargs["image_max_tokens"] = img_max
                handler_kwargs["enable_thinking"] = False
            else:
                handler_kwargs["image_max_tokens"] = img_max
            self.chat_handler = handler_cls(**handler_kwargs)

        # Load LLM
        llm_kwargs = {
            "model_path": str(model_path),
            "n_ctx": n_ctx,
            "n_gpu_layers": n_gpu_layers,
            "n_batch": n_batch_val,
            "swa_full": True,
            "verbose": False,
            "pool_size": pool_size_val,
            "top_k": top_k_val,
        }
        if has_mmproj and self.chat_handler is not None:
            llm_kwargs["chat_handler"] = self.chat_handler
            llm_kwargs["image_min_tokens"] = 1024
            llm_kwargs["image_max_tokens"] = img_max

        print(f"[VLMPrompt] Loading: {model_path.name} (device={device_kind}, gpu_layers={n_gpu_layers}, ctx={n_ctx})")
        llm_kwargs = _filter_kwargs(getattr(Llama, "__init__", Llama), llm_kwargs)
        self.llm = Llama(**llm_kwargs)
        self.current_signature = signature

    def _invoke(
        self,
        system_prompt: str,
        user_prompt: str,
        images_b64: list[str],
        max_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        seed: int,
        stop_tokens: list[str] | None = None,
    ) -> str:
        # Suppress thinking for text-only Qwen calls. Fixed chat templates honor
        # <|think_off|>; older templates often honor /no_think.
        if self.chat_handler is None and self.handler_key in _QWEN_THINKING_HANDLERS:
            system_prompt, user_prompt = _disable_qwen_thinking(system_prompt, user_prompt)

        # Build message content
        if images_b64 and self.chat_handler is not None:
            content = [{"type": "text", "text": user_prompt}]
            for img in images_b64:
                if img:
                    content.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{img}"},
                    })
        else:
            content = user_prompt

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ]

        stop = stop_tokens or ["<|im_end|>", "<|im_start|>"]

        start = time.perf_counter()
        result = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            repeat_penalty=float(repetition_penalty),
            seed=int(seed),
            stop=stop,
        )
        elapsed = max(time.perf_counter() - start, 1e-6)

        usage = result.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        if isinstance(completion_tokens, int) and completion_tokens > 0:
            tok_s = completion_tokens / elapsed
            parts = [f"completion={completion_tokens}"]
            if isinstance(prompt_tokens, int):
                parts.insert(0, f"prompt={prompt_tokens}")
            print(f"[VLMPrompt] Tokens: {', '.join(parts)}, time={elapsed:.2f}s, speed={tok_s:.2f} tok/s")

        text = (result.get("choices") or [{}])[0].get("message", {}).get("content", "")
        return clean_output(str(text or ""))

    def run(
        self,
        model_name: str,
        preset_prompt: str,
        custom_prompt: str,
        image,
        video,
        frame_count: int,
        max_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        seed: int,
        keep_model_loaded: bool,
        system_prompt: str = "",
        device: str = "auto",
        ctx: int | None = None,
        n_batch: int | None = None,
        gpu_layers: int | None = None,
        image_max_tokens: int | None = None,
        top_k: int | None = None,
        pool_size: int | None = None,
    ) -> tuple[str]:
        torch.manual_seed(int(seed))

        # Encode images first so we know if we're in vision or text-only mode
        images_b64: list[str] = []
        if image is not None:
            img = _tensor_to_base64_png(image)
            if img:
                images_b64.append(img)
        if video is not None:
            for frame in _sample_video_frames(video, int(frame_count)):
                img = _tensor_to_base64_png(frame)
                if img:
                    images_b64.append(img)

        vision_mode = bool(images_b64)

        # Resolve prompt text
        prompt = PRESET_PROMPTS.get(preset_prompt, "")
        if custom_prompt and custom_prompt.strip():
            prompt = custom_prompt.strip()
        if not prompt:
            prompt = "Describe this image in detail." if vision_mode else "Generate a creative prompt."

        # Dialogue for TTS: preset becomes system prompt, custom_prompt is the user request
        if preset_prompt == "🗣️ Dialogue for TTS":
            system_prompt = PRESET_PROMPTS.get(preset_prompt, "")
            if custom_prompt and custom_prompt.strip():
                prompt = custom_prompt.strip()
            else:
                prompt = "Say something interesting."

        # NSFW preset: inject random pose hint when user gives minimal/no custom prompt
        is_nsfw_preset = preset_prompt == "NSFW I2V Tease"
        user_words = len(custom_prompt.split()) if custom_prompt else 0
        if is_nsfw_preset and user_words < 8 and POSE_BANK:
            pose_hint = _random_pose_hint(seed)
            if custom_prompt and custom_prompt.strip():
                # Short user hint — append pose bank suggestion as inspiration
                prompt = (
                    f"{custom_prompt.strip()}\n\n"
                    f"Use this as additional inspiration for the sequence: {pose_hint}"
                )
            else:
                # No user input at all — pose bank drives the action
                prompt = (
                    f"Generate a teasing video from this image. "
                    f"Use this action as the base: {pose_hint}"
                )
            print(f"[VLMPrompt] Pose bank injected: {pose_hint[:80]}...")

        # Get stop tokens from model config
        all_models = MODELS_CATALOG.get("models") or {}
        entry = all_models.get(model_name) or {}
        stop_tokens = entry.get("stop_tokens")

        try:
            self._load_model(
                model_name=model_name,
                device=device,
                ctx=ctx,
                n_batch=n_batch,
                gpu_layers=gpu_layers,
                image_max_tokens=image_max_tokens,
                top_k=top_k,
                pool_size=pool_size,
                vision_mode=vision_mode,
            )

            if images_b64 and self.chat_handler is None:
                print("[VLMPrompt] Warning: images provided but no mmproj loaded; images will be ignored")

            if system_prompt and system_prompt.strip():
                system_msg = system_prompt.strip()
            elif vision_mode:
                system_msg = "You are a descriptive vision-language assistant. Be detailed and elaborate."
            else:
                system_msg = "You are a creative text assistant. Be detailed and elaborate."

            text = self._invoke(
                system_prompt=system_msg,
                user_prompt=prompt,
                images_b64=images_b64 if self.chat_handler is not None else [],
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                seed=seed,
                stop_tokens=stop_tokens,
            )
            return (text,)
        finally:
            if not keep_model_loaded:
                self.clear()


# ---------------------------------------------------------------------------
# Singleton engine instance (shared across node invocations)
# ---------------------------------------------------------------------------

_engine = VLMEngine()

# ---------------------------------------------------------------------------
# ComfyUI Nodes
# ---------------------------------------------------------------------------

class VLMPromptNode:
    """Simple VLM prompt generator. Image/video inputs are optional — works with text-only too."""

    @classmethod
    def INPUT_TYPES(cls):
        all_models = MODELS_CATALOG.get("models") or {}
        model_keys = sorted(all_models.keys()) or ["(edit models.json)"]

        presets = PRESET_NAMES or ["Custom"]
        default_preset = "Wan I2V Prompt" if "Wan I2V Prompt" in presets else presets[0]

        return {
            "required": {
                "model_name": (model_keys, {"default": model_keys[0]}),
                "preset_prompt": (presets, {"default": default_preset}),
                "system_prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "System prompt — sets the model's role/behavior. Leave empty for default.",
                }),
                "custom_prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "User prompt — your instructions. Overrides preset if filled.",
                }),
                "max_tokens": ("INT", {"default": 768, "min": 64, "max": 4096}),
                "keep_model_loaded": ("BOOLEAN", {"default": False}),
                "seed": ("INT", {"default": 1, "min": 1, "max": 2**32 - 1}),
            },
            "optional": {
                "image": ("IMAGE",),
                "video": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "process"
    CATEGORY = "VLMPrompt"

    def process(self, model_name, preset_prompt, system_prompt, custom_prompt, max_tokens, keep_model_loaded, seed, image=None, video=None):
        return _engine.run(
            model_name=model_name,
            preset_prompt=preset_prompt,
            custom_prompt=custom_prompt,
            system_prompt=system_prompt,
            image=image,
            video=video,
            frame_count=16,
            max_tokens=max_tokens,
            temperature=0.6,
            top_p=0.9,
            repetition_penalty=1.2,
            seed=seed,
            keep_model_loaded=keep_model_loaded,
        )


class VLMPromptAdvancedNode:
    """Advanced VLM prompt generator with full parameter control."""

    @classmethod
    def INPUT_TYPES(cls):
        all_models = MODELS_CATALOG.get("models") or {}
        model_keys = sorted(all_models.keys()) or ["(edit models.json)"]

        presets = PRESET_NAMES or ["Custom"]
        default_preset = "Wan I2V Prompt" if "Wan I2V Prompt" in presets else presets[0]

        num_gpus = torch.cuda.device_count()
        gpu_list = [f"cuda:{i}" for i in range(num_gpus)]
        device_options = ["auto", "cpu"] + gpu_list

        return {
            "required": {
                "model_name": (model_keys, {"default": model_keys[0]}),
                "device": (device_options, {"default": "auto"}),
                "preset_prompt": (presets, {"default": default_preset}),
                "system_prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "System prompt — sets the model's role/behavior. Leave empty for default.",
                }),
                "custom_prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "User prompt — your instructions. Overrides preset if filled.",
                }),
                "max_tokens": ("INT", {"default": 768, "min": 64, "max": 4096}),
                "temperature": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 2.0, "step": 0.05}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.05}),
                "repetition_penalty": ("FLOAT", {"default": 1.2, "min": 0.5, "max": 2.0, "step": 0.05}),
                "frame_count": ("INT", {"default": 16, "min": 1, "max": 64}),
                "ctx": ("INT", {"default": 8192, "min": 1024, "max": 131072, "step": 512}),
                "n_batch": ("INT", {"default": 512, "min": 64, "max": 32768, "step": 64}),
                "gpu_layers": ("INT", {"default": -1, "min": -1, "max": 200}),
                "image_max_tokens": ("INT", {"default": 4096, "min": 256, "max": 1024000, "step": 256}),
                "top_k": ("INT", {"default": 0, "min": 0, "max": 32768}),
                "pool_size": ("INT", {"default": 4194304, "min": 1048576, "max": 10485760, "step": 524288}),
                "keep_model_loaded": ("BOOLEAN", {"default": False}),
                "seed": ("INT", {"default": 1, "min": 1, "max": 2**32 - 1}),
            },
            "optional": {
                "image": ("IMAGE",),
                "video": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "process"
    CATEGORY = "VLMPrompt"

    def process(
        self,
        model_name, device, preset_prompt, system_prompt, custom_prompt, max_tokens,
        temperature, top_p, repetition_penalty, frame_count,
        ctx, n_batch, gpu_layers, image_max_tokens, top_k, pool_size,
        keep_model_loaded, seed, image=None, video=None,
    ):
        return _engine.run(
            model_name=model_name,
            preset_prompt=preset_prompt,
            custom_prompt=custom_prompt,
            system_prompt=system_prompt,
            image=image,
            video=video,
            frame_count=frame_count,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
            keep_model_loaded=keep_model_loaded,
            device=device,
            ctx=ctx,
            n_batch=n_batch,
            gpu_layers=gpu_layers,
            image_max_tokens=image_max_tokens,
            top_k=top_k,
            pool_size=pool_size,
        )


# ---------------------------------------------------------------------------
# Mappings
# ---------------------------------------------------------------------------

NODE_CLASS_MAPPINGS = {
    "VLMPrompt": VLMPromptNode,
    "VLMPromptAdvanced": VLMPromptAdvancedNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VLMPrompt": "VLM Prompt (GGUF)",
    "VLMPromptAdvanced": "VLM Prompt Advanced (GGUF)",
}
