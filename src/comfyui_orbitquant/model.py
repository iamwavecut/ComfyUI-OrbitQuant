"""Resolve model revisions and validate requests before allocating GPU memory."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from .catalog import CATALOG, TURBO_SIGMAS, Recipe


@dataclass(frozen=True)
class ModelHandle:
    recipe: Recipe
    location: str
    revision: str | None
    python_executable: str = ""

    def to_dict(self):
        return {**asdict(self), "recipe": self.recipe.to_dict()}

    @classmethod
    def from_dict(cls, data):
        return cls(**{**data, "recipe": Recipe(**data["recipe"])})


def resolve_model(
    model: str,
    model_path: str = "",
    repo_id: str = "",
    revision: str = "main",
    python_executable: str = "",
) -> ModelHandle:
    if model not in CATALOG:
        raise ValueError(f"Unknown model recipe: {model}")
    recipe = CATALOG[model]
    if model_path.strip():
        path = Path(model_path).expanduser().resolve()
        if not path.is_dir():
            raise ValueError(f"Model directory does not exist: {path}")
        validate_layout(path, recipe.adapter)
        return ModelHandle(recipe, str(path), None, python_executable.strip())
    from huggingface_hub import HfApi

    location = repo_id.strip() or model
    info = HfApi().model_info(location, revision=revision.strip() or "main")
    return ModelHandle(recipe, location, info.sha, python_executable.strip())


def read_json(path: Path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


# Adapter: release name, manifest key, its expected value, files the runtime reads.
RELEASE_LAYOUTS = {
    "ideogram46": (
        "Ideogram 4.6",
        "source_model",
        "ideogram-ai/Ideogram-4.6-dev",
        (
            "ideogram46_orbitquant.py",
            "transformer/model.safetensors",
            "text_encoder/model.safetensors",
            "vae/diffusion_pytorch_model.safetensors",
        ),
    ),
    "pi_h3": (
        "pi-H3",
        "format",
        "pi-h3-orbitquant-w4a8",
        (
            "h3video_runtime.py",
            "text_encoder/model.safetensors",
            "transformer_2step/model.safetensors",
            "transformer_4step/model.safetensors",
        ),
    ),
    "kandinsky_image_sr": (
        "Kandinsky ImageSR 2.0",
        "format",
        "kandinsky-image-sr-orbitquant",
        ("kandinsky_image_sr_orbitquant.py", "transformer/model.safetensors"),
    ),
    "kandinsky6_vsr": (
        "Kandinsky 6.0 VSR 2.0",
        "format",
        "kandinsky6-vsr-orbitquant",
        ("kandinsky6_vsr_orbitquant.py", "transformer/model.safetensors"),
    ),
}


def validate_layout(path: Path, adapter: str):
    if adapter == "kandinsky6":
        config = read_json(path / "config.json")
        encoder = read_json(path / "text_encoder/config.json")
        if config.get("_class_name") != "Kandinsky6Transformer3DModel":
            raise ValueError("Selected recipe requires a Kandinsky 6 transformer")
        if encoder.get("model_type") != "qwen2_5_vl":
            raise ValueError("Kandinsky release requires the Qwen2.5-VL text_encoder")
        read_json(path / "artifact_metadata.json")["source_model"]["revision"]
        quantized = [config, encoder]
    elif adapter.endswith("_component") or adapter == "ideogram4":
        index = read_json(path / "model_index.json")
        expected = {
            "flux_component": "flux",
            "flux2_component": "flux2",
            "wan_component": "wan",
            "z_image_component": "z_image",
            "ideogram4": "universal",
        }[adapter]
        if index.get("_class_name") != "OrbitQuantComponentArtifact":
            raise ValueError("Selected recipe requires an OrbitQuant component artifact")
        if index.get("target_policy") != expected:
            raise ValueError(f"Selected recipe requires target_policy={expected}")
        if adapter == "ideogram4" and index.get("source_model_id") != "fal/ideogram-v4-instant":
            raise ValueError("Selected recipe requires the Ideogram Instant source")
        return
    elif adapter == "minimax_h3":
        from .minimax_h3 import MiniMaxH3Release

        MiniMaxH3Release.from_path(path)
        return
    elif adapter == "yue2":
        if read_json(path / "config.json").get("model_type") != "yue2":
            raise ValueError("Selected recipe requires a YuE2 release")
        if not (path / "src/run.py").is_file():
            raise ValueError("YuE2 release is missing src/run.py")
        return
    elif adapter == "flux3":
        manifest = read_json(path / "manifest.json")
        if manifest.get("format") != "flux3-orbitquant":
            raise ValueError("Selected recipe requires a FLUX.3 Klein OrbitQuant release")
        for name in ("flux3_orbitquant.py", "ae.safetensors", "dit/model.safetensors"):
            if not (path / name).is_file():
                raise ValueError(f"FLUX.3 Klein release is missing {name}")
        quantized = [
            read_json(path / "dit/quantization_config.json"),
            read_json(path / "text_encoder/config.json").get("quantization_config", {}),
        ]
        if any(config.get("quant_method") != "orbitquant" for config in quantized):
            raise ValueError("The selected component is not an OrbitQuant checkpoint")
        return
    elif adapter == "moss_image":
        manifest = read_json(path / "manifest.json")
        if manifest.get("format") != "moss-image-orbitquant":
            raise ValueError("Selected recipe requires a MOSS-Image OrbitQuant release")
        required = (
            "moss_orbitquant.py",
            "pipeline_moss_image.py",
            "transformer/model.safetensors",
        )
        for name in required:
            if not (path / name).is_file():
                raise ValueError(f"MOSS-Image release is missing {name}")
        quantized = [
            read_json(path / "transformer/quantization_config.json"),
            read_json(path / "text_encoder/config.json").get("quantization_config", {}),
        ]
        if any(config.get("quant_method") != "orbitquant" for config in quantized):
            raise ValueError("The selected component is not an OrbitQuant checkpoint")
        return
    elif adapter == "fibo2":
        manifest = read_json(path / "manifest.json")
        if manifest.get("format") != "fibo2-orbitquant":
            raise ValueError("Selected recipe requires a Fibo 2.0 OrbitQuant release")
        for name in (
            "fibo2_orbitquant.py",
            "transformer/model.safetensors",
            "fonts/DejaVuSans.ttf",
        ):
            if not (path / name).is_file():
                raise ValueError(f"Fibo 2.0 release is missing {name}")
        quantized = [
            read_json(path / "transformer/quantization_config.json"),
            read_json(path / "text_encoder/config.json").get("quantization_config", {}),
        ]
        if any(config.get("quant_method") != "orbitquant" for config in quantized):
            raise ValueError("The selected component is not an OrbitQuant checkpoint")
        return
    elif adapter == "minimax_h3_image":
        manifest = read_json(path / "manifest.json")
        if manifest.get("format") != "minimax-h3-image-orbitquant":
            raise ValueError("Selected recipe requires a MiniMax-H3-Image OrbitQuant release")
        for name in (
            "minimax_h3_image_orbitquant.py",
            "transformer/model.safetensors",
            "transformer/modulation.json",
            "text_encoder/config.json",
        ):
            if not (path / name).is_file():
                raise ValueError(f"MiniMax-H3-Image release is missing {name}")
        quantized = [
            read_json(path / "transformer/quantization_config.json"),
            read_json(path / "text_encoder/config.json").get("quantization_config", {}),
        ]
        if any(config.get("quant_method") != "orbitquant" for config in quantized):
            raise ValueError("The selected component is not an OrbitQuant checkpoint")
        return
    elif adapter == "vimoo":
        manifest = read_json(path / "manifest.json")
        if manifest.get("format") != "vimoo-orbitquant":
            raise ValueError("Selected recipe requires a Vimoo OrbitQuant release")
        for name in (
            "vimoo_orbitquant.py",
            "modular_model_index.json",
            "transformer/model.safetensors",
            "text_encoder/model.safetensors",
        ):
            if not (path / name).is_file():
                raise ValueError(f"Vimoo release is missing {name}")
        quantized = [
            read_json(path / "transformer/quantization_config.json"),
            read_json(path / "text_encoder/config.json").get("quantization_config", {}),
        ]
        if any(config.get("quant_method") != "orbitquant" for config in quantized):
            raise ValueError("The selected component is not an OrbitQuant checkpoint")
        return
    elif adapter == "drama3":
        manifest = read_json(path / "orbitquant_manifest.json")
        if manifest.get("format") != "drama3-orbitquant":
            raise ValueError("Selected recipe requires a Drama 3 OrbitQuant release")
        required = (
            "run_tts.py",
            "drama3_orbitquant.py",
            "codec.pth",
            "model.safetensors.index.json",
        )
        for name in required:
            if not (path / name).is_file():
                raise ValueError(f"Drama 3 release is missing {name}")
        return
    elif adapter in RELEASE_LAYOUTS:
        name, key, expected, required = RELEASE_LAYOUTS[adapter]
        if read_json(path / "manifest.json").get(key) != expected:
            raise ValueError(f"Selected recipe requires a {name} OrbitQuant release")
        for file in required:
            if not (path / file).is_file():
                raise ValueError(f"{name} release is missing {file}")
        return
    elif adapter == "ace_music":
        for name in (
            "run_ace_oq.py",
            "ace_oq.py",
            "ace_oq_worker.py",
            "dit-orbitquant/model.safetensors",
            "dit-orbitquant/orbitquant_manifest.json",
        ):
            if not (path / name).is_file():
                raise ValueError(f"ACE Music OrbitQuant release is missing {name}")
        return
    elif adapter == "boogu":
        config = read_json(path / "transformer/config.json")
        if config.get("_class_name") != "BooguImageTransformer2DModel":
            raise ValueError("Selected recipe requires a Boogu transformer")
        quantized = [config]
    else:
        expected = {
            "flux2": "Flux2KleinPipeline",
            "krea2": "Krea2Pipeline",
            "qwen_image21": "QwenImage21Pipeline",
        }[adapter]
        if read_json(path / "model_index.json").get("_class_name") != expected:
            raise ValueError(f"Selected recipe requires {expected}")
        quantized = [
            read_json(path / f"{component}/config.json")
            for component in ("transformer", "text_encoder")
        ]
    for config in quantized:
        if config.get("quantization_config", {}).get("quant_method") != "orbitquant":
            raise ValueError("The selected component is not an OrbitQuant checkpoint")


def generation_options(
    handle: ModelHandle,
    media_type: str,
    *,
    prompt: str,
    seed: int,
    width: int = 0,
    height: int = 0,
    steps: int = 0,
    frames: int = 0,
    profile: str = "default",
    allocator_cap_gib: float = 0,
    references: list[str] | None = None,
    lyrics: str = "",
    speakers: list[dict] | None = None,
    duration_seconds: float = 0,
) -> dict:
    recipe = handle.recipe
    _check_media_type(recipe, media_type)
    if not prompt.strip():
        raise ValueError("Prompt must not be empty")
    if not 0 <= seed < 2**63:
        raise ValueError("Seed must be between 0 and 2**63 - 1")
    if any(value < 0 for value in (width, height, steps, frames)):
        raise ValueError(
            "Dimensions, steps and frames cannot be negative; zero uses model defaults"
        )
    explicit_size = bool(width or height)
    width, height, steps, frames = (
        width or recipe.width,
        height or recipe.height,
        steps or recipe.steps,
        frames or recipe.frames,
    )
    multiple = 32 if recipe.adapter in {"minimax_h3", "minimax_h3_image"} else 16
    # An edit without explicit dimensions keeps the first reference image's size.
    if recipe.adapter in {"flux3", "fibo2", "ideogram46"} and references and not explicit_size:
        width = height = 0
    elif recipe.adapter == "pi_h3":
        if not explicit_size:
            # The runtime picks the 480p landscape canvas, or the first frame's aspect.
            width = height = 0
        elif (width, height) not in PI_H3_CANVASES:
            raise ValueError(
                "pi-H3 sizes: 832 x 480 or 1024 x 576, landscape or portrait; zero uses 480p"
            )
    elif media_type != "audio" and (width % multiple or height % multiple):
        raise ValueError(f"Width and height must be positive multiples of {multiple}")
    if recipe.adapter in {"kandinsky6", "wan_component", "vimoo"} and frames % 4 != 1:
        raise ValueError("Frame count must be 4n + 1, for example 121 or 81")
    if recipe.adapter == "minimax_h3" and not 120 <= frames <= 360:
        raise ValueError("MiniMax H3 requires 120 to 360 frames")
    if recipe.adapter == "minimax_h3" and steps < 2:
        raise ValueError("MiniMax H3 requires at least two sigma points")
    if recipe.adapter == "minimax_h3_image" and steps != 6:
        raise ValueError("MiniMax-H3-Image is distilled to 6 steps")
    if recipe.adapter == "qwen_image21" and steps not in TURBO_SIGMAS:
        raise ValueError("Turbo Image supports 4, 5, 6, 7 or 8 steps")
    if recipe.adapter == "kandinsky6" and steps != 10:
        raise ValueError("The released Kandinsky distilled profiles use 10 steps")
    if recipe.adapter == "pi_h3" and steps not in (2, 4):
        raise ValueError("pi-H3 runs 2 or 4 steps")
    if recipe.adapter == "pi_h3" and not (124 <= frames <= 243 and (frames - 5) % 17 == 0):
        raise ValueError("pi-H3 frame counts are 17n + 5, from 124 to 243")
    if references and not recipe.reference_images:
        raise ValueError(f"Reference images are not supported by the {recipe.adapter} adapter")
    if recipe.adapter == "flux3" and len(references or []) > 10:
        raise ValueError("FLUX.3 Klein accepts at most 10 reference images")
    if recipe.adapter == "fibo2" and len(references or []) > 4:
        raise ValueError("Fibo 2.0 accepts at most 4 reference images")
    if recipe.adapter == "minimax_h3" and len(references or []) > 1:
        raise ValueError("MiniMax H3 accepts one reference image")
    if recipe.adapter == "minimax_h3_image" and len(references or []) > 16:
        raise ValueError("MiniMax-H3-Image accepts at most 16 reference images")
    if recipe.adapter == "vimoo" and len(references or []) > 1:
        raise ValueError("Vimoo accepts one reference image (the first frame of image to video)")
    profiles = {
        "kandinsky6": ("fast", "low-memory", "exact"),
        "minimax_h3": ("balanced", "speed", "minimum_vram"),
        "yue2": ("exact", "fast", "lowmem", "turbo"),
        "drama3": ("default", "eager", "cpu-offload"),
        "flux3": ("default", "model-offload", "int8-attention"),
        "moss_image": ("default", "model-offload", "int8-attention"),
        "fibo2": ("default", "model-offload", "int8-attention"),
        "vimoo": ("default", "model-offload", "int8-attention"),
        "minimax_h3_image": ("default", "model-offload", "int8-attention"),
        "ideogram46": ("default", "model-offload"),
        "pi_h3": ("keyframes", "subjects"),
        "ace_music": ("default", "low-vram"),
    }.get(recipe.adapter, ("default",))
    profile = profiles[0] if profile == "default" and recipe.adapter != "drama3" else profile
    if profile not in profiles:
        raise ValueError(f"{recipe.adapter} profiles: {', '.join(profiles)}")
    if recipe.adapter == "pi_h3":
        limit = 2 if profile == "keyframes" else 9
        if len(references or []) > limit:
            raise ValueError(
                "pi-H3 takes a first and a last frame (keyframes) or up to 9 subject images"
            )
    if not math.isfinite(allocator_cap_gib) or allocator_cap_gib < 0:
        raise ValueError("Allocator cap must be finite and nonnegative")
    if allocator_cap_gib and recipe.adapter not in {"kandinsky6", "pi_h3"}:
        raise ValueError("The allocator cap is available for Kandinsky 6 and pi-H3 only")
    if not math.isfinite(duration_seconds) or not 0 <= duration_seconds <= 600:
        raise ValueError("Duration must be between 0 and 600 seconds")
    if duration_seconds and recipe.adapter != "ace_music":
        raise ValueError("The duration is available for ACE Music only")
    if recipe.adapter == "yue2" and not lyrics.strip():
        raise ValueError("YuE2 requires lyrics")
    speakers = speakers or []
    if speakers and recipe.adapter != "drama3":
        raise ValueError(f"Speaker references are not supported by the {recipe.adapter} adapter")
    if len(speakers) > 16:
        raise ValueError("Drama 3 accepts at most 16 speaker references")
    if any(not str(speaker.get("text", "")).strip() for speaker in speakers):
        raise ValueError("Each speaker reference needs the text spoken in its audio")
    if recipe.adapter == "drama3" and not 1 <= frames <= 8192:
        raise ValueError("Drama 3 frame limit must be between 1 and 8192")
    return dict(
        prompt=prompt,
        seed=seed,
        width=width,
        height=height,
        steps=steps,
        frames=frames,
        profile=profile,
        allocator_cap_gib=allocator_cap_gib,
        references=references or [],
        lyrics=lyrics,
        speakers=speakers,
        duration_seconds=duration_seconds,
    )


PI_H3_CANVASES = {(832, 480), (480, 832), (1024, 576), (576, 1024)}
GENERATOR_NODES = {
    "image": "OrbitQuant Generate Image",
    "video": "OrbitQuant Generate Model Video",
    "audio": "OrbitQuant Generate Audio",
    "image_upscale": "OrbitQuant Upscale Image",
    "video_upscale": "OrbitQuant Upscale Video",
}
UPSCALE_SCALES = {"kandinsky_image_sr": (1.0, 2.0, 4.0), "kandinsky6_vsr": (2.0, 2.25, 4.0)}
UPSCALE_PROFILES = {
    "kandinsky_image_sr": ("default", "bf16-vae"),
    "kandinsky6_vsr": ("fast", "tiles", "24gb", "16gb"),
}


def _check_media_type(recipe: Recipe, media_type: str):
    if recipe.media_type != media_type:
        node = GENERATOR_NODES[recipe.media_type]
        raise ValueError(f"This model produces {recipe.media_type}; use {node}")


def upscale_options(
    handle: ModelHandle,
    media_type: str,
    *,
    scale: float,
    seed: int = 0,
    creativity: int = 4,
    profile: str = "default",
) -> dict:
    recipe = handle.recipe
    _check_media_type(recipe, media_type)
    scales = UPSCALE_SCALES[recipe.adapter]
    if float(scale) not in scales:
        raise ValueError(f"{recipe.adapter} scales: {', '.join(f'{s:g}' for s in scales)}")
    if not 0 <= seed < 2**63:
        raise ValueError("Seed must be between 0 and 2**63 - 1")
    if not 0 <= creativity <= 8:
        raise ValueError("Creativity must be between 0 and 8")
    profiles = UPSCALE_PROFILES[recipe.adapter]
    profile = profiles[0] if profile == "default" else profile
    if profile not in profiles:
        raise ValueError(f"{recipe.adapter} profiles: {', '.join(profiles)}")
    return dict(scale=float(scale), seed=seed, creativity=creativity, profile=profile)
