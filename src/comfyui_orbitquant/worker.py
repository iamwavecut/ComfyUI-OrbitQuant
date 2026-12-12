"""Isolated generation process used by the ComfyUI model nodes."""

from __future__ import annotations

import argparse
import contextlib
import errno
import functools
import gc
import importlib
import importlib.util
import inspect
import json
import os
import runpy
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

# File invocation also works with a separate model environment and an installed wheel.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from comfyui_orbitquant.catalog import (
    ACE_MUSIC_SOURCE,
    BOOGU_SOURCE,
    IDEOGRAM_COMPONENTS,
    TURBO_SIGMAS,
)
from comfyui_orbitquant.model import ModelHandle, read_json, validate_layout


def check_environment(adapter: str):
    """Reject incompatible environments before downloading model weights."""
    if adapter == "flux3":
        if importlib.util.find_spec("flux3") is None:
            raise RuntimeError(
                "FLUX.3 Klein runs on Black Forest Labs' native flux3 package. Install the "
                "revision pinned in the model card with --no-deps into the selected model "
                "environment (python_executable in OrbitQuant Model Loader)."
            )
        return
    if adapter == "moss_image":
        import diffusers
        import transformers

        if not hasattr(diffusers, "AutoencoderKLFlux2") or not hasattr(
            transformers, "Qwen3_5TextModel"
        ):
            raise RuntimeError(
                "MOSS-Image needs diffusers>=0.38 (AutoencoderKLFlux2) and a Transformers "
                "release with Qwen3.5 (5.12 or newer) in the selected model environment."
            )
        return
    if adapter == "fibo2":
        import diffusers
        import transformers

        if not hasattr(diffusers, "BriaFibo2Pipeline") or not hasattr(
            transformers, "Qwen3VLForConditionalGeneration"
        ):
            raise RuntimeError(
                "Fibo 2.0 needs a diffusers release with BriaFibo2Pipeline (0.42 or newer, or the "
                "main branch) and Transformers 5.20 or newer in the selected model environment."
            )
        return
    if adapter == "minimax_h3_image":
        import diffusers

        if not hasattr(diffusers, "MiniMaxH3ImageTransformer2DModel"):
            raise RuntimeError(
                "MiniMax-H3-Image needs the Diffusers revision pinned in the model card "
                "(requirements.txt of the release) in the selected model environment."
            )
        return
    if adapter == "vimoo":
        import diffusers

        if not hasattr(diffusers, "VimooTransformer3DModel"):
            raise RuntimeError(
                "Vimoo needs the Vimoo-AI Diffusers fork pinned in the model card "
                "(requirements.txt of the release) in the selected model environment."
            )
        return
    if adapter == "drama3":
        if importlib.util.find_spec("fish_speech") is None:
            raise RuntimeError(
                "Drama 3 needs its separate runtime. Run install_runtime.py from the model "
                "card, then select that environment's python in OrbitQuant Model Loader."
            )
        return
    if adapter in SEPARATE_RUNTIMES:
        missing = [name for name in SEPARATE_RUNTIMES[adapter][1] if not _has_module(name)]
        if missing:
            raise RuntimeError(
                f"{SEPARATE_RUNTIMES[adapter][0]} needs {', '.join(missing)} in the selected model "
                "environment. Install the release requirements from its model card, then select "
                "that environment's python in OrbitQuant Model Loader."
            )
        if adapter == "ideogram46" and not all(os.environ.get(key) for key in HIVE_KEYS):
            raise RuntimeError(
                "Ideogram 4.6 screens the prompt, the reference images and the output with Hive "
                f"moderation, as its release does. Set {' and '.join(HIVE_KEYS)} in the "
                "environment that starts ComfyUI."
            )
        return
    if adapter == "yue2":
        import torch

        if (
            sys.version_info[:2] != (3, 12)
            or torch.__version__.split("+")[0] != "2.10.0"
            or torch.version.cuda != "12.8"
        ):
            raise RuntimeError(
                "YuE2 requires its separate Python 3.12 / Torch 2.10.0 CUDA 12.8 environment. "
                "Set python_executable in OrbitQuant Model Loader; see the YuE2 model card."
            )
        return
    import diffusers

    if adapter == "minimax_h3":
        import diffusers.modular_pipelines as modular

        if not hasattr(modular, "MiniMaxH3Ref2VABlocks"):
            raise RuntimeError(
                "MiniMax H3 requires the Diffusers revision pinned in its model card. "
                "Select the MiniMax model environment with python_executable."
            )
        return

    names = {
        "kandinsky6": "Kandinsky6TI2VAPipeline",
        "flux_component": "FluxPipeline",
        "flux2_component": "Flux2KleinPipeline",
        "flux2": "Flux2KleinPipeline",
        "z_image_component": "ZImagePipeline",
        "wan_component": "WanPipeline",
        "ideogram4": "Ideogram4Pipeline",
        "krea2": "Krea2Pipeline",
        "qwen_image21": "QwenImage21Pipeline",
    }
    if adapter in names and not hasattr(diffusers, names[adapter]):
        raise RuntimeError(
            f"This Diffusers installation does not provide {names[adapter]}. "
            "Install the model environment listed in the ComfyUI-OrbitQuant README, "
            "then select its python_executable in OrbitQuant Model Loader."
        )
    if adapter == "boogu" and importlib.util.find_spec("boogu") is None:
        raise RuntimeError("Install the Boogu package in the selected model environment")


# Adapter: release name, modules its runtime imports.
SEPARATE_RUNTIMES = {
    "ideogram46": ("Ideogram 4.6", ("ideogram4.modeling_ideogram4_6", "accelerate")),
    "pi_h3": ("pi-H3", ("lakonlab", "offload_extra", "av")),
    "kandinsky_image_sr": ("Kandinsky ImageSR 2.0", ("kandinsky_image_sr",)),
    "kandinsky6_vsr": (
        "Kandinsky 6.0 VSR 2.0",
        ("diffusers.pipelines.kandinsky6.pipeline_kandinsky6_sr", "av"),
    ),
    "ace_music": ("ACE Music v1 Flash", ("acemusic.generate", "vllm")),
}
HIVE_KEYS = ("HIVE_TEXT_MODERATION_KEY", "HIVE_VISUAL_MODERATION_KEY")


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


# A serving worker (``--serve``) keeps the last loaded model between requests.
RESULT_PREFIX = "ORBITQUANT-RESULT "
_SERVING = False
_LOADED: dict = {}


def cached(key, load):
    """The model for ``key``: a serving worker loads it once and releases the previous one."""
    if not _SERVING:
        return load()
    if _LOADED.get("key") == key:
        return _LOADED["value"]
    release_cached()
    value = load()
    _LOADED.update(key=key, value=value)
    return value


def release_cached():
    if not _LOADED:
        return
    _LOADED.clear()
    gc.collect()
    import torch

    torch.cuda.empty_cache()


def resolve_files(handle: ModelHandle) -> Path:
    if handle.revision is None:
        path = Path(handle.location)
    else:
        from huggingface_hub import constants, snapshot_download

        # Legacy checksums cover every published file, including card assets.
        legacy = (
            handle.recipe.adapter.endswith("_component") or handle.recipe.adapter == "ideogram4"
        )
        ignore = (
            None
            if legacy
            else [
                "assets/*",
                "benchmark/*",
                "evaluation/*",
                "evidence/*",
                "examples/*",
                "samples/*",
                "src/evaluation_harness/*",
                "src/kernel-source/*",
                ".git*",
            ]
        )
        path = Path(
            snapshot_download(
                handle.location,
                revision=handle.revision,
                ignore_patterns=ignore,
            )
        )
        if handle.recipe.adapter in {"yue2", "minimax_h3", "drama3", "ace_music"}:
            # These runtimes resolve sibling modules and kernels relative to __file__.
            # Hub blob symlinks lose that structure. Hard links preserve it without
            # duplicating checkpoint data on the same filesystem.
            destination = (
                Path(constants.HF_HOME)
                / "comfyui-orbitquant-runtime"
                / handle.location.replace("/", "--")
                / handle.revision
            )
            materialize_runtime(path, destination)
            path = destination
    validate_layout(path, handle.recipe.adapter)
    return path


def materialize_runtime(source: Path, destination: Path):
    for file in source.rglob("*"):
        if not file.is_file():
            continue
        target = destination / file.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(file.resolve(), target)
        except FileExistsError:
            continue
        except OSError as exc:
            if exc.errno not in {errno.EXDEV, errno.EPERM, errno.EACCES, errno.ENOTSUP}:
                raise
            temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
            shutil.copyfile(file, temporary)
            temporary.replace(target)


def configure_kandinsky(pipe, profile: str):
    from orbitquant.runtime.kandinsky6 import (
        install_kandinsky6_attention,
        install_kandinsky6_norm_fusion,
        install_kandinsky6_pointwise,
        install_kandinsky6_projection_reuse,
        install_kandinsky6_qk_norm,
    )
    from orbitquant.runtime.kandinsky6_video import (
        install_kandinsky6_video_io,
        install_kandinsky6_video_norm,
    )

    if profile != "exact":
        install_kandinsky6_attention(pipe.transformer)
    install_kandinsky6_pointwise(pipe.transformer)
    install_kandinsky6_projection_reuse(pipe.transformer)
    if profile != "exact":
        install_kandinsky6_norm_fusion(pipe.transformer)
        install_kandinsky6_qk_norm(pipe.transformer)
    install_kandinsky6_video_io(pipe)
    if profile == "exact":
        pipe.vae.enable_tiling()
    else:
        install_kandinsky6_video_norm(pipe)
        pipe.vae.enable_tiling(
            tile_sample_min_height=272,
            tile_sample_min_width=320,
            tile_sample_stride_height=240,
            tile_sample_stride_width=288,
        )
    if profile == "low-memory":
        decode = pipe.vae.decode

        def decode_after_reclaim(*args, **kwargs):
            pipe.maybe_free_model_hooks()
            return decode(*args, **kwargs)

        pipe.vae.decode = decode_after_reclaim
    pipe.enable_model_cpu_offload()
    return pipe


def _ideogram_pipeline_class():
    module = importlib.import_module("diffusers.pipelines.ideogram4.pipeline_ideogram4")
    cls = module.Ideogram4Pipeline
    if "unconditional_transformer" in cls._optional_components:
        return cls
    from comfyui_orbitquant._ideogram_patch import patch_source

    # Apply the released compatibility patch in this process only. Never edit site-packages.
    namespace = dict(vars(module))
    source = patch_source(inspect.getsource(module))
    exec(compile(source, module.__file__, "exec"), namespace)
    return namespace["Ideogram4Pipeline"]


def stage_ideogram_text_encoder(pipe):
    # Ideogram calls encoder submodules directly, bypassing model offload hooks.
    # Place the encoder explicitly for this stage, then release it before denoising.
    encode_prompt = pipe.encode_prompt

    def encode_on_cuda(*args, **kwargs):
        pipe.text_encoder.to("cuda")
        try:
            return encode_prompt(*args, **kwargs)
        finally:
            pipe.text_encoder.to("cpu")

    pipe.encode_prompt = encode_on_cuda


def load_pipeline(path: Path, adapter: str, profile: str):
    import diffusers
    import orbitquant  # noqa: F401 -- registers the quantizers
    import torch

    dtype = torch.float16 if adapter == "qwen_image21" else torch.bfloat16
    if adapter == "kandinsky6":
        from transformers import Qwen2_5_VLForConditionalGeneration

        source = read_json(path / "artifact_metadata.json")["source_model"]
        transformer = diffusers.Kandinsky6Transformer3DModel.from_pretrained(
            path, torch_dtype=dtype
        )
        encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path,
            subfolder="text_encoder",
            dtype=dtype,
        )
        pipe = diffusers.Kandinsky6TI2VAPipeline.from_pretrained(
            source["repo_id"],
            revision=source["revision"],
            transformer=transformer,
            text_encoder=encoder,
            torch_dtype=dtype,
        )
        return configure_kandinsky(pipe, profile)
    if adapter.endswith("_component"):
        from orbitquant.pipeline import load_quantized_pipeline_from_artifact

        cls = {
            "flux_component": diffusers.FluxPipeline,
            "flux2_component": diffusers.Flux2KleinPipeline,
            "z_image_component": diffusers.ZImagePipeline,
            "wan_component": diffusers.WanPipeline,
        }[adapter]
        pipe = load_quantized_pipeline_from_artifact(
            path,
            pipeline_cls=cls,
            torch_dtype=dtype,
            runtime_mode="auto_fused",
        )
    elif adapter == "ideogram4":
        from orbitquant.artifacts import load_orbitquant_artifact

        index = read_json(path / "model_index.json")
        cls = diffusers.Ideogram4Transformer2DModel
        config = cls.load_config(
            index["source_model_id"], subfolder="transformer", revision=index["source_revision"]
        )
        old_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dtype)
            transformer = cls.from_config(config)
        finally:
            torch.set_default_dtype(old_dtype)
        load_orbitquant_artifact(transformer, path, runtime_mode="auto_fused")
        pipe = _ideogram_pipeline_class().from_pretrained(
            IDEOGRAM_COMPONENTS[0],
            revision=IDEOGRAM_COMPONENTS[1],
            transformer=transformer,
            unconditional_transformer=None,
            torch_dtype=dtype,
        )
    elif adapter == "boogu":
        from boogu.models.transformers.transformer_boogu import BooguImageTransformer2DModel
        from boogu.pipelines.boogu.pipeline_boogu_turbo import BooguImageTurboPipeline
        from boogu.schedulers.scheduling_flow_match_euler_discrete_time_shifting import (
            FlowMatchEulerDiscreteScheduler,
        )
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForImageTextToText, AutoProcessor

        source = Path(
            snapshot_download(
                BOOGU_SOURCE[0],
                revision=BOOGU_SOURCE[1],
                allow_patterns=[
                    "mllm/*",
                    "processor/*",
                    "scheduler/*",
                    "vae/*",
                    "model_index.json",
                ],
            )
        )
        pipe = BooguImageTurboPipeline(
            transformer=BooguImageTransformer2DModel.from_pretrained(
                path, subfolder="transformer", torch_dtype=dtype
            ),
            vae=diffusers.AutoencoderKL.from_pretrained(source / "vae", torch_dtype=dtype),
            scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(source / "scheduler"),
            mllm=AutoModelForImageTextToText.from_pretrained(
                source / "mllm", torch_dtype=dtype, trust_remote_code=True
            ),
            processor=AutoProcessor.from_pretrained(source / "processor", trust_remote_code=True),
        )
    else:
        name = {
            "flux2": "Flux2KleinPipeline",
            "krea2": "Krea2Pipeline",
            "qwen_image21": "QwenImage21Pipeline",
        }[adapter]
        pipe = getattr(diffusers, name).from_pretrained(path, torch_dtype=dtype)
    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    pipe.enable_model_cpu_offload()
    if adapter == "ideogram4":
        stage_ideogram_text_encoder(pipe)
    return pipe


def pipeline_arguments(handle: ModelHandle, options: dict) -> dict:
    recipe = handle.recipe
    args = dict(
        prompt=options["prompt"],
        width=options["width"],
        height=options["height"],
        num_inference_steps=options["steps"],
    )
    if recipe.adapter == "ideogram4":
        # Ideogram's structured captions are optional; wrap plain text without inventing details.
        try:
            caption = json.loads(options["prompt"])
        except json.JSONDecodeError:
            caption = {"high_level_description": options["prompt"]}
        if not isinstance(caption, dict) or "high_level_description" not in caption:
            raise ValueError("Ideogram JSON prompts need high_level_description")
        args.update(prompt=json.dumps(caption, ensure_ascii=False), mu=0.0, std=1.75)
    elif recipe.adapter == "qwen_image21":
        args.update(
            sigmas=TURBO_SIGMAS[options["steps"]],
            output_resolution=max(options["width"], options["height"]),
        )
    elif recipe.adapter == "boogu":
        args.pop("prompt")
        args.update(
            instruction=[options["prompt"]],
            negative_instruction="",
            empty_instruction="",
            text_guidance_scale=1.0,
            image_guidance_scale=1.0,
            empty_instruction_guidance_scale=0.0,
            use_dmd_student_inference=True,
            dmd_conditioning_sigma=0.001,
            align_res=False,
        )
    else:
        args["guidance_scale"] = 0.0 if recipe.adapter == "krea2" else recipe.guidance
    if recipe.media_type == "video":
        args["num_frames"] = options["frames"]
    if options["references"]:
        from PIL import Image

        images = [Image.open(p).convert("RGB") for p in options["references"]]
        if recipe.adapter == "boogu":
            args.update(input_images=images, input_image_paths=options["references"])
        else:
            args["image"] = images
    return args


def _run_yue2(path: Path, options: dict, destination: Path):
    check_environment("yue2")
    prompt_path = destination / "yue2-request.json"
    prompt_path.write_text(
        json.dumps(
            {"style": options["prompt"], "lyrics": options["lyrics"], "seed": options["seed"]}
        ),
        encoding="utf-8",
    )
    old_argv = sys.argv
    try:
        sys.argv = [
            str(path / "src/run.py"),
            "--prompt",
            str(prompt_path),
            "--output",
            str(destination),
            "--profile",
            "fast",
            "--fuse-rms-quant",
            "--kv-cache-dtype",
            "int8",
            "--mode",
            options["profile"],
            "--ode-steps",
            str(options["steps"]),
        ]
        runpy.run_path(str(path / "src/run.py"), run_name="__main__")
    finally:
        sys.argv = old_argv
    return {"audio": str(destination / "audio.wav")}


def _count_calls(function, on_call):
    # wraps keeps the signature visible: the MiniMax-H3-Image pipeline passes only the inputs that
    # inspect.signature(transformer.forward) names.
    @functools.wraps(function)
    def counted(*args, **kwargs):
        on_call()
        return function(*args, **kwargs)

    return counted


def _run_flux3(path: Path, options: dict, destination: Path):
    from PIL import Image

    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    from flux3_orbitquant import Klein

    profile = options["profile"]
    model = cached(
        ("flux3", str(path), profile),
        lambda: Klein(
            path,
            offload=profile == "model-offload",
            attention="int8" if profile == "int8-attention" else "cudnn",
        ),
    )
    dit = model.pipeline.dits["distilled"]
    done = {"steps": 0}

    def step():
        done["steps"] += 1
        temporary = destination / "progress.tmp"
        temporary.write_text(json.dumps({"step": done["steps"], "total": options["steps"]}))
        temporary.replace(destination / "progress.json")

    # A kept model is wrapped once; each request installs its own progress callback.
    if not hasattr(dit, "oq_progress"):
        dit.oq_progress = {"step": None}
        dit.forward = _count_calls(dit.forward, lambda: dit.oq_progress["step"]())
    dit.oq_progress["step"] = step
    images = [Image.open(p).convert("RGB") for p in options["references"]]
    import torch

    torch.cuda.synchronize()
    start = time.perf_counter()
    image = model.generate(
        options["prompt"],
        images,
        options["width"] or None,
        options["height"] or None,
        options["steps"],
        options["seed"],
    )
    torch.cuda.synchronize()
    image_path = destination / "image.png"
    image.save(image_path)
    return {"image": str(image_path), "pipeline_seconds": time.perf_counter() - start}


def _run_moss_image(path: Path, options: dict, destination: Path, guidance: float):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    from moss_orbitquant import load_pipeline

    profile = options["profile"]
    pipe = cached(
        ("moss_image", str(path), profile),
        lambda: load_pipeline(
            path,
            offload=profile == "model-offload",
            attention="int8" if profile == "int8-attention" else "cudnn",
        ),
    )
    transformer = pipe.transformer
    done = {"calls": 0}
    # Classifier-free guidance runs the transformer twice per step.
    forwards = 2 if guidance != 1.0 else 1

    def call():
        done["calls"] += 1
        if done["calls"] % forwards:
            return
        temporary = destination / "progress.tmp"
        temporary.write_text(
            json.dumps({"step": done["calls"] // forwards, "total": options["steps"]})
        )
        temporary.replace(destination / "progress.json")

    # A kept model is wrapped once; each request installs its own progress callback.
    if not hasattr(transformer, "oq_progress"):
        transformer.oq_progress = {"call": None}
        transformer.forward = _count_calls(
            transformer.forward, lambda: transformer.oq_progress["call"]()
        )
    transformer.oq_progress["call"] = call
    import torch

    torch.cuda.synchronize()
    start = time.perf_counter()
    image = pipe(
        options["prompt"],
        height=options["height"],
        width=options["width"],
        num_inference_steps=options["steps"],
        guidance_scale=guidance,
        uncond_skip_layers=[22],
        generator=torch.Generator("cpu").manual_seed(options["seed"]),
    ).images[0]
    torch.cuda.synchronize()
    image_path = destination / "image.png"
    image.save(image_path)
    return {"image": str(image_path), "pipeline_seconds": time.perf_counter() - start}


def _run_fibo2(path: Path, options: dict, destination: Path, guidance: float):
    from PIL import Image

    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    from fibo2_orbitquant import NEGATIVE_EDIT, NEGATIVE_T2I, fonts, load_pipeline

    profile = options["profile"]
    pipe = cached(
        ("fibo2", str(path), profile),
        lambda: load_pipeline(
            path,
            offload=profile == "model-offload",
            attention="int8" if profile == "int8-attention" else "cudnn",
        ),
    )
    transformer = pipe.transformer
    done = {"calls": 0}
    # Classifier-free guidance runs the transformer twice per step.
    forwards = 2 if guidance > 1.0 else 1

    def call():
        done["calls"] += 1
        if done["calls"] % forwards:
            return
        temporary = destination / "progress.tmp"
        temporary.write_text(
            json.dumps({"step": done["calls"] // forwards, "total": options["steps"]})
        )
        temporary.replace(destination / "progress.json")

    # A kept model is wrapped once; each request installs its own progress callback.
    if not hasattr(transformer, "oq_progress"):
        transformer.oq_progress = {"call": None}
        transformer.forward = _count_calls(
            transformer.forward, lambda: transformer.oq_progress["call"]()
        )
    transformer.oq_progress["call"] = call
    images = [Image.open(p).convert("RGB") for p in options["references"]]
    kwargs = {}
    if images:
        kwargs["image"] = images if len(images) > 1 else images[0]
    if options["width"] and options["height"]:
        kwargs.update(width=options["width"], height=options["height"])
    if guidance > 1.0:
        kwargs["negative_prompt"] = NEGATIVE_EDIT if images else NEGATIVE_T2I
    import torch

    torch.cuda.synchronize()
    start = time.perf_counter()
    image = pipe(
        prompt=options["prompt"],
        num_inference_steps=options["steps"],
        guidance_scale=guidance,
        fonts=fonts(path),
        generator=torch.Generator("cpu").manual_seed(options["seed"]),
        **kwargs,
    ).images[0]
    torch.cuda.synchronize()
    image_path = destination / "image.png"
    image.save(image_path)
    return {"image": str(image_path), "pipeline_seconds": time.perf_counter() - start}


def _run_minimax_h3_image(path: Path, options: dict, destination: Path):
    from PIL import Image

    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    from minimax_h3_image_orbitquant import load_pipeline

    profile = options["profile"]
    pipe = cached(
        ("minimax_h3_image", str(path), profile),
        lambda: load_pipeline(
            path,
            offload=profile == "model-offload",
            attention="int8" if profile == "int8-attention" else "cudnn",
        ),
    )
    transformer = pipe.transformer
    done = {"calls": 0}

    def call():
        done["calls"] += 1
        temporary = destination / "progress.tmp"
        temporary.write_text(json.dumps({"step": done["calls"], "total": options["steps"]}))
        temporary.replace(destination / "progress.json")

    # A kept model is wrapped once; each request installs its own progress callback.
    if not hasattr(transformer, "oq_progress"):
        transformer.oq_progress = {"call": None}
        transformer.forward = _count_calls(
            transformer.forward, lambda: transformer.oq_progress["call"]()
        )
    transformer.oq_progress["call"] = call
    images = [Image.open(p).convert("RGB") for p in options["references"]]
    kwargs = {}
    if images:
        kwargs["image"] = images if len(images) > 1 else images[0]
    import torch

    torch.cuda.synchronize()
    start = time.perf_counter()
    image = pipe(
        prompt=options["prompt"],
        height=options["height"],
        width=options["width"],
        generator=torch.Generator("cpu").manual_seed(options["seed"]),
        output="images",
        **kwargs,
    )[0]
    torch.cuda.synchronize()
    image_path = destination / "image.png"
    image.save(image_path)
    return {"image": str(image_path), "pipeline_seconds": time.perf_counter() - start}


def _run_vimoo(path: Path, options: dict, destination: Path):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    from vimoo_orbitquant import load_pipeline

    profile = options["profile"]
    task = "i2v" if options["references"] else "t2v"
    pipe = cached(
        ("vimoo", str(path), profile, task),
        lambda: load_pipeline(
            path,
            task=task,
            offload=profile == "model-offload",
            attention="int8" if profile == "int8-attention" else "cudnn",
        ),
    )
    transformer = pipe.transformer
    done = {"calls": 0}

    # Vimoo batches its guidance branches: one transformer call per step.
    def call():
        done["calls"] += 1
        temporary = destination / "progress.tmp"
        temporary.write_text(json.dumps({"step": done["calls"], "total": options["steps"]}))
        temporary.replace(destination / "progress.json")

    if not hasattr(transformer, "oq_progress"):
        transformer.oq_progress = {"call": None}
        transformer.forward = _count_calls(
            transformer.forward, lambda: transformer.oq_progress["call"]()
        )
    transformer.oq_progress["call"] = call
    import numpy as np
    import torch

    kwargs = dict(pipe.vimoo_defaults)
    if options["references"]:
        from diffusers.utils import load_image

        kwargs["reference_image"] = load_image(options["references"][0])
    kwargs.update(
        prompt=options["prompt"],
        width=options["width"],
        height=options["height"],
        num_frames=options["frames"],
        num_inference_steps=options["steps"],
        generator=torch.Generator("cpu").manual_seed(options["seed"]),
        output_type="np",
        output="videos",
    )
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        video = pipe(**kwargs)[0]
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    frames = (np.clip(np.asarray(video), 0, 1) * 255).round().astype(np.uint8)
    import imageio.v2 as imageio

    video_path = destination / "video.mp4"
    imageio.mimwrite(str(video_path), list(frames), fps=pipe.vimoo_defaults["fps"], quality=9)
    return {"video": str(video_path), "pipeline_seconds": seconds}


def _write_progress(destination: Path, step: int, total: int):
    temporary = destination / "progress.tmp"
    temporary.write_text(json.dumps({"step": step, "total": total}))
    temporary.replace(destination / "progress.json")


def _import_release(path: Path):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def _run_ideogram46(path: Path, options: dict, destination: Path):
    from PIL import Image

    _import_release(path)
    from ideogram4.safety import moderate_image, moderate_prompt
    from ideogram46_orbitquant import load_pipeline

    text_key, visual_key = (os.environ[key] for key in HIVE_KEYS)
    references = [Image.open(p).convert("RGB") for p in options["references"]]
    if moderate_prompt(options["prompt"], text_key):
        raise ValueError("Hive moderation rejected the prompt")
    if any(moderate_image(reference, visual_key) for reference in references):
        raise ValueError("Hive moderation rejected a reference image")
    profile = options["profile"]
    pipe = cached(
        ("ideogram46", str(path), profile),
        lambda: load_pipeline(path, offload=profile == "model-offload"),
    )
    transformer = pipe.conditional_transformer
    done = {"calls": 0}

    # Sampling is CFG-free: one transformer pass per step.
    def call():
        done["calls"] += 1
        _write_progress(destination, done["calls"], options["steps"])

    if not hasattr(transformer, "oq_progress"):
        transformer.oq_progress = {"call": None}
        transformer.forward = _count_calls(
            transformer.forward, lambda: transformer.oq_progress["call"]()
        )
    transformer.oq_progress["call"] = call
    size = {}
    if options["width"] and options["height"]:
        size = dict(width=options["width"], height=options["height"])
    import torch

    torch.cuda.synchronize()
    start = time.perf_counter()
    image = pipe(
        options["prompt"],
        reference_images=[references],
        num_steps=options["steps"],
        seed=options["seed"],
        **size,
    )[0]
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if moderate_image(image, visual_key):
        raise ValueError("Hive moderation rejected the generated image")
    image_path = destination / "image.png"
    image.save(image_path)
    return {"image": str(image_path), "pipeline_seconds": seconds}


PI_H3_DEFAULT_BUDGET_GIB = 9


def _run_pi_h3(path: Path, options: dict, destination: Path):
    from huggingface_hub import snapshot_download
    from PIL import Image

    _import_release(path)
    import h3video_runtime as runtime

    budget = int((options["allocator_cap_gib"] or PI_H3_DEFAULT_BUDGET_GIB) * 2**30)

    def load():
        base = read_json(path / "manifest.json")["base_components"]
        source = snapshot_download(
            base["repo"],
            revision=base["revision"],
            allow_patterns=[f"{name}/*" for name in base["paths"]],
        )
        return runtime.VideoEngine(
            path, Path(source), budget_bytes=budget, prefetch=True, readahead_bytes=1 << 30
        )

    engine = cached(("pi_h3", str(path), budget), load)
    images = [Image.open(p).convert("RGB") for p in options["references"]]
    kwargs = {}
    if images and options["profile"] == "subjects":
        kwargs["references"] = images
    elif images:
        kwargs["image"] = images[0]
        if len(images) > 1:
            kwargs["last_image"] = images[1]
    if options["width"] and options["height"]:
        kwargs["size"] = "576p" if max(options["width"], options["height"]) == 1024 else "480p"
        kwargs["orientation"] = (
            "portrait" if options["height"] > options["width"] else "landscape"
        )
    import torch

    start = time.perf_counter()
    try:
        frames, audio, sample_rate, report = engine.generate(
            options["prompt"],
            seed=options["seed"],
            steps=options["steps"],
            frames=options["frames"],
            **kwargs,
        )
    finally:
        # Blocks return to their memory-mapped host views and the GPU memory to the driver.
        engine.release()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    _write_progress(destination, options["steps"], options["steps"])
    video_path = destination / "video.mp4"
    runtime.write_mp4(video_path, frames, audio, sample_rate)
    return {
        "video": str(video_path),
        "pipeline_seconds": seconds,
        "engine_report": json.loads(json.dumps(report, default=str)),
    }


def _run_kandinsky_image_sr(path: Path, options: dict, destination: Path):
    from PIL import Image

    _import_release(path)
    from kandinsky_image_sr_orbitquant import load_pipeline

    profile = options["profile"]
    pipe = cached(
        ("kandinsky_image_sr", str(path), profile),
        lambda: load_pipeline(path, int8_vae=profile != "bf16-vae"),
    )
    import torch

    outputs = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        for index, source in enumerate(options["inputs"]):
            image = Image.open(source).convert("RGB")
            result = pipe(
                image, upscale_factor=int(options["scale"]), creativity=options["creativity"]
            ).images[0]
            output = destination / f"image-{index}.png"
            result.save(output)
            outputs.append(str(output))
            _write_progress(destination, index + 1, len(options["inputs"]))
    torch.cuda.synchronize()
    return {"images": outputs, "pipeline_seconds": time.perf_counter() - start}


def _run_kandinsky6_vsr(path: Path, options: dict, destination: Path):
    _import_release(path)
    from kandinsky6_vsr_orbitquant import load_pipeline, read_video, upscale, write_video

    pipe = cached(
        ("kandinsky6_vsr", str(path), options["profile"]),
        lambda: load_pipeline(path, profile=options["profile"]),
    )
    frames, fps = read_video(options["inputs"][0])
    # The model takes 4n + 1 frames; the tail beyond the last such count is dropped.
    usable = (len(frames) - 1) // 4 * 4 + 1
    import torch

    torch.cuda.synchronize()
    start = time.perf_counter()
    result = upscale(pipe, frames[:usable], options["scale"], seed=options["seed"])
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    _write_progress(destination, 1, 1)
    video_path = destination / "video.mp4"
    write_video(result, video_path, fps)
    return {
        "video": str(video_path),
        "pipeline_seconds": seconds,
        "frames": usable,
        "frames_dropped": len(frames) - usable,
        "fps": fps,
    }


ACE_MUSIC_ATTRIBUTION = "ACE Music (https://acemusic.ai)"


def ace_music_arguments(path: Path, models: Path, options: dict, destination: Path) -> list[str]:
    """Command line of the release's run_ace_oq.py for one request."""
    arguments = [
        str(path / "run_ace_oq.py"),
        "--models",
        str(models),
        "--bits",
        "4",
        "--caption",
        options["prompt"],
        "--lyrics",
        options["lyrics"],
        # ACE Music draws its seeds as 32-bit values.
        "--seed",
        str(options["seed"] % 2**32),
        "--out",
        str(destination / "runs"),
    ]
    if options["duration_seconds"]:
        arguments += ["--duration", f"{options['duration_seconds']:g}"]
    return arguments


def _run_ace_music(path: Path, options: dict, destination: Path):
    from huggingface_hub import snapshot_download

    models = Path(
        snapshot_download(
            ACE_MUSIC_SOURCE[0],
            revision=ACE_MUSIC_SOURCE[1],
            allow_patterns=["config.json", "dit/*", "decoder/*", "lm-int4/*"],
        )
    )
    os.environ.setdefault("ACEMUSIC_SPLIT_VOCAB", "1")
    os.environ["ACEMUSIC_LOW_VRAM"] = "1" if options["profile"] == "low-vram" else "0"
    old_argv = sys.argv
    start = time.perf_counter()
    try:
        sys.argv = ace_music_arguments(path, models, options, destination)
        runpy.run_path(str(path / "run_ace_oq.py"), run_name="__main__")
    finally:
        sys.argv = old_argv
    seconds = time.perf_counter() - start
    songs = sorted((destination / "runs").glob("*/music.wav"))
    if not songs:
        raise RuntimeError("ACE Music did not write music.wav")
    _write_progress(destination, 1, 1)
    return {
        "audio": str(songs[-1]),
        "pipeline_seconds": seconds,
        "seed_used": options["seed"] % 2**32,
        "attribution": ACE_MUSIC_ATTRIBUTION,
    }


def drama3_arguments(path: Path, options: dict, destination: Path) -> list[str]:
    """Command line of the release's run_tts.py for one request."""
    arguments = [
        str(path / "run_tts.py"),
        "--model",
        str(path),
        "--text",
        options["prompt"],
        "--output",
        str(destination / "audio.wav"),
        "--seed",
        str(options["seed"]),
        "--max-new-tokens",
        str(options["frames"]),
    ]
    for speaker in options["speakers"]:
        arguments += ["--reference-audio", speaker["path"], "--reference-text", speaker["text"]]
    profile = options["profile"]
    # The CUDA-graph path can run to the frame limit on multi-speaker dialogue.
    if profile == "eager" or (profile == "default" and "<|speaker:" in options["prompt"]):
        arguments.append("--eager")
    elif profile == "cpu-offload":
        arguments.append("--cpu-offload")
    return arguments


def _run_drama3(path: Path, options: dict, destination: Path):
    check_environment("drama3")
    old_argv = sys.argv
    start = time.perf_counter()
    try:
        sys.argv = drama3_arguments(path, options, destination)
        sys.path.insert(0, str(path))
        runpy.run_path(str(path / "run_tts.py"), run_name="__main__")
    finally:
        sys.argv = old_argv
    temporary = destination / "progress.tmp"
    temporary.write_text(json.dumps({"step": 1, "total": 1}))
    temporary.replace(destination / "progress.json")
    seconds = time.perf_counter() - start
    return {"audio": str(destination / "audio.wav"), "pipeline_seconds": seconds}


RELEASE_RUNNERS = {
    "ideogram46": _run_ideogram46,
    "pi_h3": _run_pi_h3,
    "kandinsky_image_sr": _run_kandinsky_image_sr,
    "kandinsky6_vsr": _run_kandinsky6_vsr,
    "ace_music": _run_ace_music,
}


def run(request: dict) -> dict:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Published OrbitQuant media recipes require an NVIDIA CUDA GPU")
    handle = ModelHandle.from_dict(request["model"])
    options = request["options"]
    adapter = handle.recipe.adapter
    check_environment(adapter)
    destination = Path(request["destination"])
    destination.mkdir(parents=True, exist_ok=True)
    if adapter == "kandinsky6":
        cap = options["allocator_cap_gib"] or (7.25 if options["profile"] == "low-memory" else 0)
        if cap:
            total = torch.cuda.get_device_properties(0).total_memory
            fraction = cap * 2**30 / total
            if fraction > 1:
                raise ValueError("Allocator cap exceeds physical GPU memory")
            torch.cuda.set_per_process_memory_fraction(fraction)
        torch.backends.cudnn.benchmark = False
    path = resolve_files(handle)
    if adapter == "yue2":
        return _run_yue2(path, options, destination)
    if adapter == "flux3":
        return _run_flux3(path, options, destination)
    if adapter == "moss_image":
        return _run_moss_image(path, options, destination, handle.recipe.guidance)
    if adapter == "fibo2":
        return _run_fibo2(path, options, destination, handle.recipe.guidance)
    if adapter == "minimax_h3_image":
        return _run_minimax_h3_image(path, options, destination)
    if adapter == "vimoo":
        return _run_vimoo(path, options, destination)
    if adapter == "drama3":
        return _run_drama3(path, options, destination)
    if adapter in RELEASE_RUNNERS:
        return RELEASE_RUNNERS[adapter](path, options, destination)
    if adapter == "minimax_h3":
        from comfyui_orbitquant.minimax_h3 import MiniMaxH3Release, MiniMaxH3Runner

        refs = options["references"]
        result = MiniMaxH3Runner(MiniMaxH3Release.from_path(path)).run(
            output_dir=destination,
            filename="video.mp4",
            prompt=options["prompt"],
            task="ref2va" if refs else "t2va",
            reference_path=refs[0] if refs else "",
            inference_profile=options["profile"],
            seed=options["seed"],
            width=options["width"],
            height=options["height"],
            num_frames=options["frames"],
            steps=options["steps"],
        )
        return {"video": str(result.output_path)}
    pipe = cached(
        (adapter, str(path), options["profile"]),
        lambda: load_pipeline(path, adapter, options["profile"]),
    )
    kwargs = pipeline_arguments(handle, options)
    kwargs["generator"] = torch.Generator(device="cuda").manual_seed(options["seed"])

    def progress(step, total):
        temporary = destination / "progress.tmp"
        temporary.write_text(json.dumps({"step": step + 1, "total": total}))
        temporary.replace(destination / "progress.json")

    def callback(pipeline, step, timestep, callback_kwargs):
        progress(step, pipeline.num_timesteps)
        return callback_kwargs

    if "callback_on_step_end" in inspect.signature(pipe.__call__).parameters:
        kwargs["callback_on_step_end"] = callback
    elif adapter == "boogu":
        kwargs["step_func"] = progress
    torch.cuda.synchronize()
    start = time.perf_counter()
    # Krea's text cache checks tensor version counters, which inference tensors lack.
    context = torch.no_grad if adapter == "krea2" else torch.inference_mode
    with context():
        output = pipe(**kwargs)
    torch.cuda.synchronize()
    result = {"pipeline_seconds": time.perf_counter() - start}
    if handle.recipe.media_type == "image":
        image_path = destination / "image.png"
        output.images[0].save(image_path)
        result["image"] = str(image_path)
    else:
        from diffusers.utils import encode_video

        video_path = destination / "video.mp4"
        audio_options = {}
        if adapter == "kandinsky6":
            audio_options = dict(
                audio=output.audio[0][None],
                audio_sample_rate=pipe.audio_sample_rate,
            )
        encode_video(
            output.frames[0], fps=handle.recipe.fps, output_path=str(video_path), **audio_options
        )
        result["video"] = str(video_path)
    return result


def serve():
    """Run requests read from stdin (one request.json path per line) in this process, keeping
    the last model loaded; each request ends with one ``RESULT_PREFIX`` status line."""
    global _SERVING
    _SERVING = True
    os.environ.setdefault("ORBITQUANT_STRICT_PACKED", "1")
    for line in sys.stdin:
        request_path = line.strip()
        if not request_path:
            continue
        start = time.perf_counter()
        status = {"request": request_path, "ok": True}
        try:
            request = read_json(Path(request_path))
            result = run(request)
            result.update(
                model=request["model"],
                options=request["options"],
                process_seconds=time.perf_counter() - start,
                kept_loaded=True,
            )
            Path(request["result"]).write_text(json.dumps(result, indent=2), encoding="utf-8")
        except Exception as error:  # the model stays loaded for the next request
            traceback.print_exc()
            status.update(ok=False, error=f"{type(error).__name__}: {error}")
        print(RESULT_PREFIX + json.dumps(status), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path, nargs="?")
    parser.add_argument("--serve", action="store_true")
    args = parser.parse_args()
    if args.serve:
        return serve()
    if args.request is None:
        parser.error("a request path or --serve is required")
    request = read_json(args.request)
    stop = threading.Event()

    def heartbeat():
        while not stop.wait(60):
            print("OrbitQuant generation is running", flush=True)

    threading.Thread(target=heartbeat, daemon=True).start()
    os.environ.setdefault("ORBITQUANT_STRICT_PACKED", "1")
    start = time.perf_counter()
    try:
        result = run(request)
        result.update(
            model=request["model"],
            options=request["options"],
            process_seconds=time.perf_counter() - start,
        )
        Path(request["result"]).write_text(json.dumps(result, indent=2), encoding="utf-8")
    finally:
        stop.set()
    with contextlib.suppress(Exception):
        import torch

        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
