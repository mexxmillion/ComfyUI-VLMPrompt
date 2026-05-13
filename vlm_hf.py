"""
ComfyUI-VLMPrompt: HuggingFace/transformers backend.
Loads VLMs (Qwen3.5, etc.) natively via PyTorch — fast GPU inference, no llama.cpp.
"""

import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image

import folder_paths
from .output_cleaner import clean_output

NODE_DIR = Path(__file__).parent
MODELS_HF_CONFIG_PATH = NODE_DIR / "models_hf.json"
PROMPTS_CONFIG_PATH   = NODE_DIR / "system_prompts.json"

# ---------------------------------------------------------------------------
# Config loaders
# ---------------------------------------------------------------------------

def _load_hf_models_config():
    if not MODELS_HF_CONFIG_PATH.exists():
        return {"base_dir": "LLM/HF", "models": {}}
    try:
        with open(MODELS_HF_CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f) or {"base_dir": "LLM/HF", "models": {}}
    except Exception as exc:
        print(f"[VLMPromptHF] models_hf.json load failed: {exc}")
        return {"base_dir": "LLM/HF", "models": {}}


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
            print(f"[VLMPromptHF] system_prompts.json load failed: {exc}")
    return presets, prompts


HF_MODELS_CATALOG = _load_hf_models_config()
PRESET_NAMES, PRESET_PROMPTS = _load_prompts_config()

QUANTIZATION_OPTIONS = ["None (FP16/BF16)", "8-bit", "4-bit"]
_THINKING_TOGGLES = ("<|think_on|>", "<|think_off|>", "/no_think", "no_think")

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _resolve_base_dir(base_dir_value: str) -> Path:
    p = Path(base_dir_value)
    if p.is_absolute():
        return p
    return Path(folder_paths.models_dir) / p


def _tensor_to_pil(tensor) -> Image.Image | None:
    if tensor is None:
        return None
    if tensor.ndim == 4:
        tensor = tensor[0]
    arr = (tensor.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _sample_video_frames(video, count: int) -> list:
    if video is None:
        return []
    total = int(video.shape[0])
    count = max(int(count), 1)
    if total <= count:
        return [video[i] for i in range(total)]
    idx = np.linspace(0, total - 1, count, dtype=int)
    return [video[i] for i in idx]


def _has_thinking_toggle(text: str) -> bool:
    lowered = (text or "").lower()
    return any(toggle in lowered for toggle in _THINKING_TOGGLES)


def _disable_qwen_thinking(system_prompt: str, user_prompt: str) -> tuple[str, str]:
    system_prompt = system_prompt or ""
    user_prompt = user_prompt or ""
    combined = f"{system_prompt}\n{user_prompt}"
    if not _has_thinking_toggle(combined):
        system_prompt = f"<|think_off|>\n{system_prompt}".strip()
        user_prompt = f"/no_think\n\n{user_prompt}".strip()
    return system_prompt, user_prompt


def _ensure_model(repo_id: str, base_dir: Path) -> str:
    repo_name = repo_id.split("/")[-1]
    target = base_dir / repo_name
    if target.exists() and (any(target.glob("*.safetensors")) or any(target.glob("*.bin"))):
        print(f"[VLMPromptHF] Using cached model: {target}")
        return str(target)
    target.mkdir(parents=True, exist_ok=True)
    print(f"[VLMPromptHF] Downloading {repo_id} -> {target}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target),
        local_dir_use_symlinks=False,
        ignore_patterns=["*.md", ".git*"],
    )
    return str(target)


def _build_quant_config(quantization: str):
    """Returns (quant_config, torch_dtype)."""
    try:
        from transformers import BitsAndBytesConfig
    except ImportError:
        print("[VLMPromptHF] BitsAndBytesConfig not available — falling back to FP16")
        return None, torch.float16

    if quantization == "4-bit":
        cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        return cfg, None
    if quantization == "8-bit":
        return BitsAndBytesConfig(load_in_8bit=True), None
    # FP16/BF16
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    return None, dtype


# ---------------------------------------------------------------------------
# HF VLM Engine
# ---------------------------------------------------------------------------

class VLMEngineHF:
    def __init__(self):
        self.model = None
        self.processor = None
        self.current_signature = None

    def clear(self):
        if self.model is not None:
            try:
                self.model.cpu()
            except Exception:
                pass
        self.model = None
        self.processor = None
        self.current_signature = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        print("[VLMPromptHF] VRAM purged")

    def _load_model(self, model_name: str, quantization: str, device: str):
        try:
            from transformers import AutoModelForImageTextToText as _AutoModel
        except ImportError:
            from transformers import AutoModelForVision2Seq as _AutoModel
        from transformers import AutoProcessor

        all_models = HF_MODELS_CATALOG.get("models") or {}
        entry = all_models.get(model_name)
        if not entry:
            raise ValueError(f"[VLMPromptHF] Model '{model_name}' not found in models_hf.json")

        base_dir = _resolve_base_dir(HF_MODELS_CATALOG.get("base_dir") or "LLM/HF")
        repo_id = entry["repo_id"]

        signature = (model_name, quantization, device)
        if self.model is not None and self.current_signature == signature:
            return

        self.clear()

        model_path = _ensure_model(repo_id, base_dir)
        quant_config, dtype = _build_quant_config(quantization)

        load_kwargs = {
            "attn_implementation": "sdpa",
            "use_safetensors": True,
        }
        if quant_config:
            load_kwargs["quantization_config"] = quant_config
        else:
            load_kwargs["torch_dtype"] = dtype

        # BitsAndBytes needs device_map; plain dtype can go direct
        if quant_config:
            load_kwargs["device_map"] = "auto"
        else:
            load_kwargs["device_map"] = device if device != "auto" else "auto"

        print(f"[VLMPromptHF] Loading {model_name} ({quantization}, device={device})")
        self.model = _AutoModel.from_pretrained(model_path, **load_kwargs).eval()
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.current_signature = signature
        print(f"[VLMPromptHF] Model ready")

    @torch.no_grad()
    def _invoke(
        self,
        model_name: str,
        system_prompt: str,
        prompt: str,
        images: list,
        video_frames: list,
        max_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        seed: int,
    ) -> str:
        torch.manual_seed(seed)

        entry = (HF_MODELS_CATALOG.get("models") or {}).get(model_name, {})
        stop_thinking = entry.get("stop_thinking", False)
        if stop_thinking:
            system_prompt, prompt = _disable_qwen_thinking(system_prompt, prompt)

        content = []
        for img in images:
            content.append({"type": "image", "image": img})
        if video_frames:
            content.append({"type": "video", "video": video_frames})
        content.append({"type": "text", "text": prompt})

        conversation = []
        if system_prompt and system_prompt.strip():
            conversation.append({"role": "system", "content": system_prompt.strip()})
        conversation.append({"role": "user", "content": content})

        chat_kwargs = {"tokenize": False, "add_generation_prompt": True}
        if stop_thinking:
            try:
                chat_kwargs["enable_thinking"] = False
            except Exception:
                pass

        try:
            chat_text = self.processor.apply_chat_template(conversation, **chat_kwargs)
        except TypeError:
            chat_text = self.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)

        imgs = [item["image"] for item in content if item["type"] == "image"]
        vids = [[f for f in content if f.get("type") == "video"][0]["video"]] if video_frames else None

        inputs = self.processor(
            text=chat_text,
            images=imgs or None,
            videos=vids,
            return_tensors="pt",
        )
        model_device = next(self.model.parameters()).device
        inputs = {k: v.to(model_device) if torch.is_tensor(v) else v for k, v in inputs.items()}

        gen_kwargs = {
            "max_new_tokens": int(max_tokens),
            "repetition_penalty": float(repetition_penalty),
            "do_sample": True,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "pad_token_id": self.processor.tokenizer.eos_token_id,
        }

        start = time.perf_counter()
        output_ids = self.model.generate(**inputs, **gen_kwargs)
        elapsed = time.perf_counter() - start

        input_len = inputs["input_ids"].shape[-1]
        new_tokens = output_ids[0, input_len:]
        n_tok = len(new_tokens)
        if n_tok > 0:
            print(f"[VLMPromptHF] {n_tok} tokens in {elapsed:.2f}s ({n_tok/elapsed:.1f} tok/s)")

        text = self.processor.tokenizer.decode(new_tokens, skip_special_tokens=True)

        return clean_output(text.strip())

    def run(
        self,
        model_name: str,
        quantization: str,
        preset_prompt: str,
        custom_prompt: str,
        system_prompt: str,
        image,
        video,
        frame_count: int,
        max_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        seed: int,
        keep_model_loaded: bool,
        device: str = "auto",
    ) -> tuple[str]:
        # Resolve prompt
        prompt = PRESET_PROMPTS.get(preset_prompt, "")
        if custom_prompt and custom_prompt.strip():
            prompt = custom_prompt.strip()
        if not prompt:
            prompt = "Describe this image in detail."

        # Dialogue for TTS: preset becomes system instructions, custom_prompt is user request
        if preset_prompt == "🗣️ Dialogue for TTS":
            tts_instructions = PRESET_PROMPTS.get(preset_prompt, "")
            if custom_prompt and custom_prompt.strip():
                prompt = custom_prompt.strip()
            else:
                prompt = "Say something interesting."
            system_prompt = tts_instructions

        # Collect images
        images = []
        if image is not None:
            pil = _tensor_to_pil(image)
            if pil:
                images.append(pil)

        vframes = []
        if video is not None:
            for frame in _sample_video_frames(video, frame_count):
                pil = _tensor_to_pil(frame)
                if pil:
                    vframes.append(pil)

        try:
            self._load_model(model_name, quantization, device)
            text = self._invoke(
                model_name=model_name,
                system_prompt=system_prompt,
                prompt=prompt,
                images=images,
                video_frames=vframes,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                seed=seed,
            )
            return (text,)
        finally:
            if not keep_model_loaded:
                self.clear()


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_engine_hf = VLMEngineHF()

# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

class VLMPromptHFNode:
    """VLM prompt generator using HuggingFace transformers (PyTorch native, fast)."""

    @classmethod
    def INPUT_TYPES(cls):
        all_models = HF_MODELS_CATALOG.get("models") or {}
        model_keys = sorted(all_models.keys()) or ["(edit models_hf.json)"]
        presets = PRESET_NAMES or ["Custom"]
        default_preset = "Wan I2V Prompt" if "Wan I2V Prompt" in presets else presets[0]
        return {
            "required": {
                "model_name":    (model_keys, {"default": model_keys[0]}),
                "quantization":  (QUANTIZATION_OPTIONS, {"default": "None (FP16/BF16)"}),
                "preset_prompt": (presets, {"default": default_preset}),
                "system_prompt": ("STRING", {"default": "", "multiline": True,
                    "tooltip": "System prompt override. Leave empty for default."}),
                "custom_prompt": ("STRING", {"default": "", "multiline": True,
                    "tooltip": "User prompt. Overrides preset if filled."}),
                "max_tokens":         ("INT",     {"default": 768, "min": 64, "max": 4096}),
                "keep_model_loaded":  ("BOOLEAN", {"default": False}),
                "seed":               ("INT",     {"default": 1, "min": 1, "max": 2**32 - 1}),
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

    def process(self, model_name, quantization, preset_prompt, system_prompt,
                custom_prompt, max_tokens, keep_model_loaded, seed, image=None, video=None):
        return _engine_hf.run(
            model_name=model_name,
            quantization=quantization,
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


class VLMPromptHFAdvancedNode:
    """VLM prompt generator (HF transformers) with full parameter control."""

    @classmethod
    def INPUT_TYPES(cls):
        all_models = HF_MODELS_CATALOG.get("models") or {}
        model_keys = sorted(all_models.keys()) or ["(edit models_hf.json)"]
        presets = PRESET_NAMES or ["Custom"]
        default_preset = "Wan I2V Prompt" if "Wan I2V Prompt" in presets else presets[0]

        num_gpus = torch.cuda.device_count()
        device_options = ["auto", "cpu"] + [f"cuda:{i}" for i in range(num_gpus)]

        return {
            "required": {
                "model_name":         (model_keys, {"default": model_keys[0]}),
                "quantization":       (QUANTIZATION_OPTIONS, {"default": "None (FP16/BF16)"}),
                "device":             (device_options, {"default": "auto"}),
                "preset_prompt":      (presets, {"default": default_preset}),
                "system_prompt":      ("STRING", {"default": "", "multiline": True}),
                "custom_prompt":      ("STRING", {"default": "", "multiline": True}),
                "max_tokens":         ("INT",   {"default": 768,  "min": 64,  "max": 4096}),
                "temperature":        ("FLOAT", {"default": 0.6,  "min": 0.0, "max": 2.0,  "step": 0.05}),
                "top_p":              ("FLOAT", {"default": 0.9,  "min": 0.0, "max": 1.0,  "step": 0.05}),
                "repetition_penalty": ("FLOAT", {"default": 1.2,  "min": 0.5, "max": 2.0,  "step": 0.05}),
                "frame_count":        ("INT",   {"default": 16,   "min": 1,   "max": 64}),
                "keep_model_loaded":  ("BOOLEAN", {"default": False}),
                "seed":               ("INT",   {"default": 1,    "min": 1,   "max": 2**32 - 1}),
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

    def process(self, model_name, quantization, device, preset_prompt, system_prompt,
                custom_prompt, max_tokens, temperature, top_p, repetition_penalty,
                frame_count, keep_model_loaded, seed, image=None, video=None):
        return _engine_hf.run(
            model_name=model_name,
            quantization=quantization,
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
        )


# ---------------------------------------------------------------------------
# Mappings
# ---------------------------------------------------------------------------

NODE_CLASS_MAPPINGS = {
    "VLMPromptHF":         VLMPromptHFNode,
    "VLMPromptHFAdvanced": VLMPromptHFAdvancedNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VLMPromptHF":         "VLM Prompt HF (PyTorch)",
    "VLMPromptHFAdvanced": "VLM Prompt HF Advanced (PyTorch)",
}
