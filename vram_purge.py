"""
VRAM Purge node — insert anywhere in a workflow to force a full GPU memory cleanup.
Can be used inline (passthrough) or as a starting trigger node.
"""

import gc
import torch
import comfy.model_management


def _do_purge():
    """Full VRAM cleanup."""
    comfy.model_management.unload_all_models()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated() / (1024 ** 3)
        reserved = torch.cuda.memory_reserved() / (1024 ** 3)
        print(f"[VRAMPurge] Done. Allocated: {allocated:.2f} GB, Reserved: {reserved:.2f} GB")
    else:
        print("[VRAMPurge] Done (no CUDA)")


class VRAMPurge:
    """Inline VRAM purge. Wire any value through — it passes unchanged after purging."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "passthrough": ("*",),
            },
        }

    RETURN_TYPES = ("*",)
    RETURN_NAMES = ("passthrough",)
    FUNCTION = "purge"
    CATEGORY = "VLMPrompt"

    def purge(self, passthrough=None):
        _do_purge()
        return (passthrough,)


class VRAMPurgeTrigger:
    """Starting-point VRAM purge. No input needed — outputs a trigger signal
    you wire to any input on your first node to force execution order.

    Wiring example:
        VRAMPurgeTrigger [trigger] ──► ModelLoader [model_name]
        (connect trigger to any STRING/INT input, it won't affect the value
         because ComfyUI resolves the real input — it just forces this node
         to run first)

    Or better — wire it to a Reroute node, then to your workflow start.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "purge_on_start": ("BOOLEAN", {"default": True, "tooltip": "Enable/disable the purge"}),
            },
        }

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("trigger_text", "trigger_int")
    FUNCTION = "purge"
    CATEGORY = "VLMPrompt"

    def purge(self, purge_on_start=True):
        if purge_on_start:
            _do_purge()
        else:
            print("[VRAMPurge] Skipped (disabled)")
        # Output dummy values that can wire into any STRING or INT input
        return ("", 0)


NODE_CLASS_MAPPINGS = {
    "VRAMPurge": VRAMPurge,
    "VRAMPurgeTrigger": VRAMPurgeTrigger,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VRAMPurge": "VRAM Purge (Inline)",
    "VRAMPurgeTrigger": "VRAM Purge (Start)",
}
