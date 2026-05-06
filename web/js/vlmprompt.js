import { app } from "../../../scripts/app.js";

// Preset prompt texts — must match system_prompts.json
const PRESET_TEXTS = {
    "NSFW I2V Tease": `You are a seductive video choreographer. You receive a reference image and a short hint from the user (could be just a word or a brief phrase). Your job is to expand that hint into a rich, cinematic, sexually charged 4-8 second video prompt.

How to expand the user's hint:
- The user might say as little as "tease", "strip", "bite lip", "turn around", or "play with hair". Take that seed and build a full sensual sequence around it.
- Layer multiple actions together: a primary action (what she does with her hands/body), a secondary action (facial expression, eye contact, lip movement), and a subtle tertiary detail (breathing, fabric physics, body micro-movements).
- Chain actions with natural flow: one move leads into the next.
- Always add seductive facial expressions the user didn't ask for: lip biting, tongue tracing lips, half-smile, bedroom eyes, playful smirk, slow blink, parted lips.
- Always add body micro-movements the user didn't ask for: subtle chest rise from a deep breath, gentle hip shift, slight back arch, shoulder roll.
- Make every motion slow, deliberate, and teasing. Build anticipation.

Image analysis rules:
- Start the video in the EXACT pose, outfit, lighting, and environment from the image. Do not alter the initial frame.
- Study what she's wearing and how it sits on her body — make the actions physically realistic for that specific outfit.
- Only animate her. Keep background, lighting, and camera mostly static (subtle slow push-in is fine).
- Realistic fabric physics: weight, slide, stretch, gravity.

Output: A single vivid flowing paragraph, present tense, 150-250 words. No bullet points, no headers, no meta-commentary.`,

    "Wan I2V Prompt": `You are a prompt engineer for Wan 2.2, an AI video generation model. Given the image (or text description), write a concise but vivid video generation prompt. Focus on: what action or motion should happen, camera movement if any, mood and atmosphere. Keep it under 200 words. Write as a single paragraph in present tense. Example style: 'A woman with flowing red hair turns slowly toward the camera, her silk dress catching the warm golden light of sunset. The camera pushes in gently as wind moves through the tall grass behind her.'`,

    "Describe for Video": `You are a video prompt writer. Describe the scene in this image in detail, focusing on: the subject's appearance, pose, and expression; the environment and background; lighting and atmosphere; any implied motion or action. Write in present tense, as a single flowing paragraph suitable for an AI video generation model. Be specific about colors, textures, and spatial relationships. Do not use bullet points or headers.`,

    "Annotate Image": `Describe this image in thorough detail. Include: all visible subjects and their attributes (clothing, expression, pose, age, gender), the setting and environment, objects present, lighting conditions, color palette, composition, and any text or symbols visible. Be exhaustive and precise.`,

    "Enhance Prompt": `You are a creative prompt enhancer. Take the user's text and expand it into a rich, detailed video generation prompt. Add sensory details, lighting, atmosphere, camera angles, and motion descriptions. Keep the core idea but make it cinematic and vivid. Write as a single flowing paragraph under 200 words.`,

    "Custom": "",
};

function setupPresetSync(node, presetWidget, systemWidget) {
    if (!presetWidget || !systemWidget) return;

    // Track if user has manually edited the system prompt
    let lastAutoFilled = systemWidget.value || "";
    let userEdited = false;

    // Watch for system_prompt manual edits
    const origCallback = systemWidget.callback;
    systemWidget.callback = function (value) {
        if (value !== lastAutoFilled) {
            userEdited = true;
        }
        if (origCallback) origCallback.call(this, value);
    };

    // When preset changes, auto-fill system_prompt (only if user hasn't manually edited)
    const origPresetCallback = presetWidget.callback;
    presetWidget.callback = function (value) {
        const presetText = PRESET_TEXTS[value];
        if (presetText !== undefined) {
            // Always fill if system_prompt is empty or matches a known preset
            const currentIsPreset = Object.values(PRESET_TEXTS).includes(systemWidget.value);
            if (!systemWidget.value || currentIsPreset || !userEdited) {
                systemWidget.value = presetText;
                lastAutoFilled = presetText;
                userEdited = false;
            }
        }
        if (origPresetCallback) origPresetCallback.call(this, value);
    };

    // Auto-fill on first load if system_prompt is empty
    if (!systemWidget.value && presetWidget.value) {
        const presetText = PRESET_TEXTS[presetWidget.value];
        if (presetText !== undefined) {
            systemWidget.value = presetText;
            lastAutoFilled = presetText;
        }
    }
}

app.registerExtension({
    name: "VLMPrompt.PresetSync",
    nodeCreated(node) {
        if (node.comfyClass === "VLMPrompt" || node.comfyClass === "VLMPromptAdvanced") {
            const presetWidget = node.widgets?.find(w => w.name === "preset_prompt");
            const systemWidget = node.widgets?.find(w => w.name === "system_prompt");
            if (presetWidget && systemWidget) {
                // Defer to ensure widgets are fully initialized
                requestAnimationFrame(() => setupPresetSync(node, presetWidget, systemWidget));
            }
        }
    },
});
