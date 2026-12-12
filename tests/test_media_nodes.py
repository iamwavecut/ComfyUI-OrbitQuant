import importlib
import json
from types import SimpleNamespace

import pytest

from comfyui_orbitquant import media_nodes, model, worker
from comfyui_orbitquant.catalog import CATALOG, TURBO_SIGMAS
from comfyui_orbitquant.model import ModelHandle, generation_options, upscale_options


def handle(adapter="kandinsky6"):
    recipe = next(r for r in CATALOG.values() if r.adapter == adapter)
    return ModelHandle(recipe, recipe.repo_id, "immutable-sha")


def options(adapter="kandinsky6", **kwargs):
    h = handle(adapter)
    return generation_options(
        h,
        h.recipe.media_type,
        prompt="A fox in snow",
        seed=42,
        lyrics="[verse]\nA small test song",
        **kwargs,
    )


@pytest.mark.parametrize("recipe", CATALOG.values(), ids=CATALOG.keys())
def test_all_published_recipes_have_valid_defaults(recipe):
    h = ModelHandle(recipe, recipe.repo_id, "sha")
    if recipe.media_type.endswith("_upscale"):
        scale = model.UPSCALE_SCALES[recipe.adapter][-1]
        result = upscale_options(h, recipe.media_type, scale=scale)
        assert result["profile"] == model.UPSCALE_PROFILES[recipe.adapter][0]
    else:
        result = generation_options(h, recipe.media_type, prompt="test", seed=0, lyrics="test")
        assert result["steps"] == recipe.steps
        assert result["width"] == recipe.width
    assert ModelHandle.from_dict(h.to_dict()) == h


def test_catalog_covers_all_public_model_families():
    assert len(CATALOG) == 40
    assert {r.adapter for r in CATALOG.values()} == {
        "kandinsky6",
        "flux_component",
        "flux2_component",
        "z_image_component",
        "wan_component",
        "flux2",
        "ideogram4",
        "krea2",
        "qwen_image21",
        "boogu",
        "minimax_h3",
        "yue2",
        "flux3",
        "drama3",
        "moss_image",
        "fibo2",
        "vimoo",
        "minimax_h3_image",
        "ideogram46",
        "pi_h3",
        "kandinsky_image_sr",
        "kandinsky6_vsr",
        "ace_music",
    }
    assert not any("lab" in name or "packed-matmul" in name for name in CATALOG)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"width": 319}, "multiples"),
        ({"width": -16}, "negative"),
        ({"frames": 120}, "4n"),
        ({"steps": 8}, "10 steps"),
        ({"allocator_cap_gib": float("nan")}, "finite"),
        ({"allocator_cap_gib": float("inf")}, "finite"),
        ({"profile": "speed"}, "profiles"),
        ({"references": ["ref.png"]}, "Reference"),
    ],
)
def test_kandinsky_rejects_invalid_requests_before_loading(kwargs, message):
    with pytest.raises(ValueError, match=message):
        options(**kwargs)


def test_kandinsky_320p_and_low_memory():
    result = options(width=576, height=320, profile="low-memory", allocator_cap_gib=7)
    assert (result["width"], result["height"], result["frames"]) == (576, 320, 121)
    assert result["allocator_cap_gib"] == 7


def test_mismatched_generator_fails_before_network_or_comfy_import():
    with pytest.raises(ValueError, match="produces video; use OrbitQuant Generate Model Video"):
        media_nodes.OrbitQuantGenerateImage().generate(handle(), "test", 1)
    with pytest.raises(ValueError, match="use OrbitQuant Upscale Image"):
        media_nodes.OrbitQuantGenerateImage().generate(handle("kandinsky_image_sr"), "test", 1)
    with pytest.raises(ValueError, match="use OrbitQuant Generate Image"):
        media_nodes.OrbitQuantUpscaleImage().upscale(handle("flux2"), [], "4", 4)


def test_private_variant_uses_selected_recipe_and_pinned_revision(monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    calls = []

    class Api:
        def model_info(self, repo, revision):
            calls.append((repo, revision))
            return SimpleNamespace(sha="resolved-revision")

    monkeypatch.setattr(hub, "HfApi", Api)
    recipe = handle("qwen_image21").recipe.repo_id
    h = model.resolve_model(recipe, repo_id="example/private-variant", revision="v1")
    assert calls == [("example/private-variant", "v1")]
    assert h.recipe.adapter == "qwen_image21"
    assert h.revision == "resolved-revision"


def test_local_model_does_not_contact_hub(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(model, "validate_layout", lambda p, a: calls.append((p, a)))
    h = model.resolve_model(handle().recipe.repo_id, str(tmp_path))
    assert h.revision is None
    assert calls == [(tmp_path, "kandinsky6")]


def test_kandinsky_layout_checks_both_components(tmp_path):
    (tmp_path / "text_encoder").mkdir()
    config = {
        "_class_name": "Kandinsky6Transformer3DModel",
        "quantization_config": {"quant_method": "orbitquant"},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "artifact_metadata.json").write_text(
        json.dumps({"source_model": {"revision": "x"}})
    )
    encoder = {"model_type": "qwen2_5_vl", "quantization_config": {"quant_method": "orbitquant"}}
    (tmp_path / "text_encoder/config.json").write_text(json.dumps(encoder))
    model.validate_layout(tmp_path, "kandinsky6")
    encoder["quantization_config"]["quant_method"] = "other"
    (tmp_path / "text_encoder/config.json").write_text(json.dumps(encoder))
    with pytest.raises(ValueError, match="not an OrbitQuant"):
        model.validate_layout(tmp_path, "kandinsky6")


@pytest.mark.parametrize("adapter", ["flux_component", "z_image_component", "wan_component"])
def test_component_recipe_rejects_wrong_policy(adapter, tmp_path):
    (tmp_path / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "OrbitQuantComponentArtifact",
                "target_policy": "other",
            }
        )
    )
    with pytest.raises(ValueError, match="target_policy"):
        model.validate_layout(tmp_path, adapter)


@pytest.mark.parametrize("count", [4, 5, 6, 7, 8])
def test_turbo_image_uses_distilled_sigmas(count):
    args = worker.pipeline_arguments(handle("qwen_image21"), options("qwen_image21", steps=count))
    assert args["sigmas"] == TURBO_SIGMAS[count]
    assert "guidance_scale" not in args


def test_invalid_turbo_schedule_and_video_frame_count():
    with pytest.raises(ValueError, match="4, 5, 6"):
        options("qwen_image21", steps=3)
    with pytest.raises(ValueError, match="4n"):
        options("wan_component", frames=80)
    with pytest.raises(ValueError, match="120 to 360"):
        options("minimax_h3", frames=81)


def test_ideogram_plain_caption_and_no_cfg():
    args = worker.pipeline_arguments(handle("ideogram4"), options("ideogram4"))
    assert json.loads(args["prompt"]) == {"high_level_description": "A fox in snow"}
    assert args["mu"] == 0 and args["std"] == 1.75
    assert "guidance_scale" not in args and "guidance_schedule" not in args


def test_boogu_uses_instruction_and_dmd_contract():
    args = worker.pipeline_arguments(handle("boogu"), options("boogu"))
    assert args["instruction"] == ["A fox in snow"]
    assert "prompt" not in args
    assert args["use_dmd_student_inference"] is True
    assert args["dmd_conditioning_sigma"] == 0.001


@pytest.mark.parametrize("profile", ["fast", "low-memory", "exact"])
def test_kandinsky_installs_runtime_before_offload(monkeypatch, profile):
    pytest.importorskip("orbitquant")
    runtime = importlib.import_module("orbitquant.runtime.kandinsky6")
    video = importlib.import_module("orbitquant.runtime.kandinsky6_video")
    calls = []
    for mod in (runtime, video):
        for name in dir(mod):
            if name.startswith("install_kandinsky6_"):
                monkeypatch.setattr(mod, name, lambda *a, _name=name, **kw: calls.append(_name))
    pipe = SimpleNamespace(
        transformer=object(),
        vae=SimpleNamespace(
            enable_tiling=lambda **kw: calls.append(("tiles", kw)),
            decode=lambda x: calls.append(("decode", x)),
        ),
        enable_model_cpu_offload=lambda: calls.append("offload"),
        maybe_free_model_hooks=lambda: calls.append("reclaim"),
    )
    worker.configure_kandinsky(pipe, profile)
    assert calls[-1] == "offload"
    pipe.vae.decode("latent")
    if profile == "low-memory":
        assert calls[-2:] == ["reclaim", ("decode", "latent")]
    if profile == "exact":
        assert ("tiles", {}) in calls
        assert "install_kandinsky6_attention" not in calls
        assert "install_kandinsky6_qk_norm" not in calls
    else:
        assert "install_kandinsky6_attention" in calls


def test_video_export_keeps_kandinsky_audio(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch, "Generator", lambda **kw: SimpleNamespace(manual_seed=lambda x: x))
    monkeypatch.setattr(worker, "resolve_files", lambda h: tmp_path)
    monkeypatch.setattr(worker, "check_environment", lambda a: None)
    audio = torch.zeros(1, 44100)
    output = SimpleNamespace(frames=[["frame"]], audio=audio)

    class Pipe:
        audio_sample_rate = 44100

        def __call__(self, **kw):
            assert torch.is_inference_mode_enabled()
            calls.append(kw)
            return output

    monkeypatch.setattr(worker, "load_pipeline", lambda *a: Pipe())
    monkeypatch.setattr(
        diffusers.utils, "encode_video", lambda *a, **kw: calls.append(kw), raising=False
    )
    worker.run({"model": handle().to_dict(), "options": options(), "destination": str(tmp_path)})
    assert calls[-1]["audio_sample_rate"] == 44100
    assert calls[-1]["audio"].shape == (1, 44100)
    assert calls[0]["num_frames"] == 121


def test_image_output_is_comfy_float_bhwc(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    image = pytest.importorskip("PIL.Image")
    path = tmp_path / "out.png"
    image.new("RGB", (32, 16), (255, 0, 128)).save(path)
    monkeypatch.setattr(media_nodes, "_generate", lambda *a, **kw: (path, "report"))
    result, report = media_nodes.OrbitQuantGenerateImage().generate(handle("flux2"), "x", 0)
    assert result.shape == (1, 16, 32, 3) and result.dtype == torch.float32
    assert result.max() == 1 and result.min() == 0 and report == "report"


def test_audio_output_is_comfy_bct(monkeypatch, tmp_path):
    import sys

    torch = pytest.importorskip("torch")
    path = tmp_path / "out.wav"
    decoded = torch.linspace(-0.5, 0.5, 9600).reshape(2, 4800)

    def load(filename):
        assert filename == str(path)
        return decoded, 48000

    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_audio", SimpleNamespace(load=load))
    monkeypatch.setattr(media_nodes, "_generate", lambda *a, **kw: (path, "report"))
    audio, _ = media_nodes.OrbitQuantGenerateAudio().generate(handle("yue2"), "x", 0, "lyrics")
    assert audio["waveform"].shape == (1, 2, 4800)
    assert audio["sample_rate"] == 48000
    assert torch.equal(audio["waveform"][0], decoded)


def test_interrupt_stops_worker_and_does_not_report_success(monkeypatch, tmp_path):
    stopped = []

    class Process:
        pid = 12345

        def poll(self):
            return None

    monkeypatch.setattr(media_nodes.subprocess, "Popen", lambda *a, **kw: Process())
    monkeypatch.setattr(media_nodes, "_stop_process", lambda p: stopped.append(p.pid))

    def interrupt():
        raise InterruptedError("cancelled")

    with pytest.raises(InterruptedError):
        media_nodes.run_worker({"destination": str(tmp_path)}, "", interrupt)
    assert stopped == [12345]


def test_download_pins_all_components_to_resolved_revision(monkeypatch, tmp_path):
    hub = pytest.importorskip("huggingface_hub")
    calls = []
    monkeypatch.setattr(
        hub, "snapshot_download", lambda *a, **kw: calls.append((a, kw)) or tmp_path
    )
    monkeypatch.setattr(worker, "validate_layout", lambda *a: None)
    worker.resolve_files(handle())
    assert calls[0][1]["revision"] == "immutable-sha"
    assert "assets/*" in calls[0][1]["ignore_patterns"]


def test_legacy_download_preserves_checksum_coverage(monkeypatch, tmp_path):
    hub = pytest.importorskip("huggingface_hub")
    calls = []
    monkeypatch.setattr(hub, "snapshot_download", lambda *a, **kw: calls.append(kw) or tmp_path)
    monkeypatch.setattr(worker, "validate_layout", lambda *a: None)
    worker.resolve_files(handle("ideogram4"))
    assert calls[0]["ignore_patterns"] is None


@pytest.mark.parametrize("adapter", ["yue2", "minimax_h3", "ace_music"])
def test_bundled_runtime_download_preserves_paths(monkeypatch, tmp_path, adapter):
    hub = pytest.importorskip("huggingface_hub")
    calls = []
    monkeypatch.setattr(hub, "snapshot_download", lambda *a, **kw: tmp_path)
    monkeypatch.setattr(worker, "materialize_runtime", lambda *a: calls.append(a))
    monkeypatch.setattr(worker, "validate_layout", lambda *a: None)
    worker.resolve_files(handle(adapter))
    assert calls[0][0] == tmp_path
    assert calls[0][1].name == "immutable-sha"
    assert calls[0][1].parent.name == handle(adapter).location.replace("/", "--")


def test_materialize_runtime_resolves_siblings_without_copying_weights(tmp_path):
    source = tmp_path / "snapshot"
    source.mkdir()
    blob = tmp_path / "blob"
    blob.write_text("data")
    (source / "run.py").symlink_to(blob)
    destination = tmp_path / "runtime"
    worker.materialize_runtime(source, destination)
    worker.materialize_runtime(source, destination)
    result = destination / "run.py"
    assert result.resolve().parent == destination
    assert result.stat().st_ino == blob.stat().st_ino
    assert result.read_text() == "data"


def test_preflight_rejects_old_diffusers_before_model_download(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace())
    with pytest.raises(RuntimeError, match="Kandinsky6TI2VAPipeline"):
        worker.check_environment("kandinsky6")


def test_yue_preflight_checks_cuda_build(monkeypatch):
    import sys

    monkeypatch.setattr(sys, "version_info", (3, 12, 0))
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(__version__="2.10.0", version=SimpleNamespace(cuda="13.0")),
    )
    with pytest.raises(RuntimeError, match="CUDA 12.8"):
        worker.check_environment("yue2")


@pytest.mark.parametrize("fails", [False, True])
def test_ideogram_encoder_runs_on_gpu_and_offloads_on_error(fails):
    calls = []

    def encode(*args, **kwargs):
        assert calls[-1] == "cuda"
        if fails:
            raise ValueError("bad caption")
        return "embeddings"

    pipe = SimpleNamespace(
        text_encoder=SimpleNamespace(to=lambda device: calls.append(device)),
        encode_prompt=encode,
    )
    worker.stage_ideogram_text_encoder(pipe)
    if fails:
        with pytest.raises(ValueError, match="bad caption"):
            pipe.encode_prompt("caption")
    else:
        assert pipe.encode_prompt("caption") == "embeddings"
    assert calls == ["cuda", "cpu"]


def test_krea_generation_keeps_version_counters_for_text_cache(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    seen = []

    class Pipeline:
        def __call__(self, **kwargs):
            text = torch.ones(2)
            version = text._version
            text.add_(1)
            assert text._version > version
            assert not torch.is_grad_enabled()
            seen.append(True)
            return SimpleNamespace(images=[SimpleNamespace(save=lambda p: p.touch())])

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch, "Generator", lambda **kw: SimpleNamespace(manual_seed=lambda s: s))
    monkeypatch.setattr(worker, "check_environment", lambda a: None)
    monkeypatch.setattr(worker, "resolve_files", lambda h: tmp_path)
    monkeypatch.setattr(worker, "load_pipeline", lambda *a: Pipeline())
    result = worker.run(
        {
            "model": handle("krea2").to_dict(),
            "options": options("krea2"),
            "destination": str(tmp_path),
        }
    )
    assert seen and result["image"] == str(tmp_path / "image.png")


def test_flux3_edit_keeps_first_reference_size_unless_dimensions_are_set():
    follow = options("flux3", references=["a.png"])
    assert (follow["width"], follow["height"], follow["steps"]) == (0, 0, 16)
    fixed = options("flux3", references=["a.png"], width=768, height=512)
    assert (fixed["width"], fixed["height"]) == (768, 512)
    text_to_image = options("flux3")
    assert (text_to_image["width"], text_to_image["height"]) == (1024, 1024)
    with pytest.raises(ValueError, match="at most 10"):
        options("flux3", references=["a.png"] * 11)
    with pytest.raises(ValueError, match="multiples"):
        options("flux3", width=1000, height=1024)


def test_flux3_layout_checks_the_release_manifest_and_both_components(tmp_path):
    for name in ("flux3_orbitquant.py", "ae.safetensors", "dit/model.safetensors"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "text_encoder").mkdir()
    quantized = {"quant_method": "orbitquant"}
    (tmp_path / "dit/quantization_config.json").write_text(json.dumps(quantized))
    encoder = {"quantization_config": quantized}
    (tmp_path / "text_encoder/config.json").write_text(json.dumps(encoder))
    with pytest.raises(FileNotFoundError):
        model.validate_layout(tmp_path, "flux3")
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "other"}))
    with pytest.raises(ValueError, match="FLUX.3 Klein"):
        model.validate_layout(tmp_path, "flux3")
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "flux3-orbitquant"}))
    model.validate_layout(tmp_path, "flux3")
    (tmp_path / "text_encoder/config.json").write_text(json.dumps({}))
    with pytest.raises(ValueError, match="not an OrbitQuant"):
        model.validate_layout(tmp_path, "flux3")


def test_moss_image_defaults_profiles_and_text_only_input():
    result = options("moss_image")
    assert (result["width"], result["height"], result["steps"]) == (1024, 1024, 50)
    assert CATALOG["WaveCut/MOSS-Image-SFT-OrbitQuant-W4A8"].guidance == 3.0
    assert options("moss_image", profile="model-offload")["profile"] == "model-offload"
    assert options("moss_image", profile="int8-attention")["profile"] == "int8-attention"
    with pytest.raises(ValueError, match="Reference"):
        options("moss_image", references=["a.png"])
    with pytest.raises(ValueError, match="multiples"):
        options("moss_image", width=1000)


def test_moss_image_layout_checks_the_release_manifest_and_both_components(tmp_path):
    for name in ("moss_orbitquant.py", "pipeline_moss_image.py", "transformer/model.safetensors"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "text_encoder").mkdir()
    quantized = {"quant_method": "orbitquant"}
    (tmp_path / "transformer/quantization_config.json").write_text(json.dumps(quantized))
    text_encoder = {"quantization_config": quantized}
    (tmp_path / "text_encoder/config.json").write_text(json.dumps(text_encoder))
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "flux3-orbitquant"}))
    with pytest.raises(ValueError, match="MOSS-Image"):
        model.validate_layout(tmp_path, "moss_image")
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "moss-image-orbitquant"}))
    model.validate_layout(tmp_path, "moss_image")
    (tmp_path / "pipeline_moss_image.py").unlink()
    with pytest.raises(ValueError, match="missing pipeline_moss_image.py"):
        model.validate_layout(tmp_path, "moss_image")


def test_image_prompts_skip_the_dynamic_prompt_pass_that_breaks_json_captions():
    image = media_nodes.OrbitQuantGenerateImage.INPUT_TYPES()["required"]["prompt"][1]
    video = media_nodes._inputs("video")["required"]["prompt"][1]
    assert image["dynamicPrompts"] is False
    assert video["dynamicPrompts"] is True


def test_fibo2_defaults_profiles_and_references():
    dev = CATALOG["WaveCut/Fibo-2.0-dev-OrbitQuant-W4A8"]
    turbo = CATALOG["WaveCut/Fibo-2.0-edit-turbo-OrbitQuant-W4A8"]
    assert (dev.steps, dev.guidance, turbo.steps, turbo.guidance) == (50, 5.0, 4, 1.0)
    result = options("fibo2")
    assert (result["width"], result["height"]) == (1024, 1024)
    assert options("fibo2", profile="model-offload")["profile"] == "model-offload"
    assert options("fibo2", profile="int8-attention")["profile"] == "int8-attention"
    # An edit without explicit dimensions lets the pipeline size the output from the image.
    edit = options("fibo2", references=["a.png", "b.png"])
    assert (edit["width"], edit["height"], edit["references"]) == (0, 0, ["a.png", "b.png"])
    assert options("fibo2", references=["a.png"], width=1024, height=768)["height"] == 768
    with pytest.raises(ValueError, match="at most 4"):
        options("fibo2", references=["a.png"] * 5)


def test_fibo2_layout_checks_the_release_manifest_and_both_components(tmp_path):
    for name in ("fibo2_orbitquant.py", "transformer/model.safetensors", "fonts/DejaVuSans.ttf"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "text_encoder").mkdir()
    quantized = {"quant_method": "orbitquant"}
    (tmp_path / "transformer/quantization_config.json").write_text(json.dumps(quantized))
    (tmp_path / "text_encoder/config.json").write_text(json.dumps({"quantization_config": {}}))
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "moss-image-orbitquant"}))
    with pytest.raises(ValueError, match="Fibo 2.0"):
        model.validate_layout(tmp_path, "fibo2")
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "fibo2-orbitquant"}))
    with pytest.raises(ValueError, match="not an OrbitQuant"):
        model.validate_layout(tmp_path, "fibo2")
    text_config = {"quantization_config": quantized}
    (tmp_path / "text_encoder/config.json").write_text(json.dumps(text_config))
    model.validate_layout(tmp_path, "fibo2")
    (tmp_path / "fonts/DejaVuSans.ttf").unlink()
    with pytest.raises(ValueError, match="missing fonts/DejaVuSans.ttf"):
        model.validate_layout(tmp_path, "fibo2")


def test_vimoo_defaults_profiles_and_first_frame_reference():
    lite = CATALOG["WaveCut/Vimoo-1.0-Lite-OrbitQuant-W4A8"]
    full = CATALOG["WaveCut/Vimoo-1.0-OrbitQuant-W4A8"]
    assert (lite.width, lite.height, lite.frames, lite.steps, lite.fps) == (1280, 720, 121, 50, 24)
    assert (full.media_type, full.guidance, lite.guidance) == ("video", 4.5, 4.0)
    result = options("vimoo")
    assert (result["frames"], result["profile"], result["references"]) == (121, "default", [])
    assert options("vimoo", profile="model-offload")["profile"] == "model-offload"
    assert options("vimoo", profile="int8-attention")["profile"] == "int8-attention"
    assert options("vimoo", references=["a.png"], frames=61)["references"] == ["a.png"]
    with pytest.raises(ValueError, match="one reference"):
        options("vimoo", references=["a.png", "b.png"])
    with pytest.raises(ValueError, match="4n"):
        options("vimoo", frames=60)
    with pytest.raises(ValueError, match="profiles"):
        options("vimoo", profile="fast")


def test_video_node_offers_the_vimoo_profiles_and_keep_loaded():
    inputs = media_nodes.OrbitQuantGenerateModelVideo.INPUT_TYPES()
    assert {"model-offload", "int8-attention"} <= set(inputs["required"]["profile"][0])
    assert inputs["optional"]["keep_loaded"][1]["default"] is False


def test_vimoo_layout_checks_the_release_manifest_and_both_components(tmp_path):
    files = (
        "vimoo_orbitquant.py",
        "modular_model_index.json",
        "transformer/model.safetensors",
        "text_encoder/model.safetensors",
    )
    for name in files:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    quantized = {"quant_method": "orbitquant"}
    (tmp_path / "transformer/quantization_config.json").write_text(json.dumps(quantized))
    (tmp_path / "text_encoder/config.json").write_text(json.dumps({"quantization_config": {}}))
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "fibo2-orbitquant"}))
    with pytest.raises(ValueError, match="Vimoo OrbitQuant"):
        model.validate_layout(tmp_path, "vimoo")
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "vimoo-orbitquant"}))
    with pytest.raises(ValueError, match="not an OrbitQuant"):
        model.validate_layout(tmp_path, "vimoo")
    text_config = {"quantization_config": quantized}
    (tmp_path / "text_encoder/config.json").write_text(json.dumps(text_config))
    model.validate_layout(tmp_path, "vimoo")
    (tmp_path / "vimoo_orbitquant.py").unlink()
    with pytest.raises(ValueError, match="missing vimoo_orbitquant.py"):
        model.validate_layout(tmp_path, "vimoo")


def test_minimax_h3_image_defaults_steps_and_references():
    recipe = CATALOG["WaveCut/MiniMax-H3-Image-OrbitQuant-W4A8"]
    defaults = (recipe.width, recipe.height, recipe.steps, recipe.media_type)
    assert defaults == (2048, 2048, 6, "image")
    result = options("minimax_h3_image")
    assert (result["width"], result["height"], result["steps"]) == (2048, 2048, 6)
    assert result["profile"] == "default"
    assert options("minimax_h3_image", profile="model-offload")["profile"] == "model-offload"
    assert options("minimax_h3_image", profile="int8-attention")["profile"] == "int8-attention"
    references = [f"{i}.png" for i in range(16)]
    assert options("minimax_h3_image", references=references)["references"] == references
    with pytest.raises(ValueError, match="at most 16"):
        options("minimax_h3_image", references=references + ["16.png"])
    with pytest.raises(ValueError, match="6 steps"):
        options("minimax_h3_image", steps=8)
    with pytest.raises(ValueError, match="profiles"):
        options("minimax_h3_image", profile="fast")


def test_minimax_h3_image_layout_checks_the_manifest_and_both_components(tmp_path):
    files = (
        "minimax_h3_image_orbitquant.py",
        "transformer/model.safetensors",
        "transformer/modulation.json",
    )
    for name in files:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    quantized = {"quant_method": "orbitquant"}
    (tmp_path / "transformer/quantization_config.json").write_text(json.dumps(quantized))
    (tmp_path / "text_encoder").mkdir()
    (tmp_path / "text_encoder/config.json").write_text(json.dumps({"quantization_config": {}}))
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "vimoo-orbitquant"}))
    with pytest.raises(ValueError, match="MiniMax-H3-Image OrbitQuant"):
        model.validate_layout(tmp_path, "minimax_h3_image")
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "minimax-h3-image-orbitquant"}))
    with pytest.raises(ValueError, match="not an OrbitQuant"):
        model.validate_layout(tmp_path, "minimax_h3_image")
    text_config = {"quantization_config": quantized}
    (tmp_path / "text_encoder/config.json").write_text(json.dumps(text_config))
    model.validate_layout(tmp_path, "minimax_h3_image")
    (tmp_path / "transformer/modulation.json").unlink()
    with pytest.raises(ValueError, match="missing transformer/modulation.json"):
        model.validate_layout(tmp_path, "minimax_h3_image")


def test_drama3_defaults_and_speaker_rules():
    result = options("drama3", speakers=[{"path": "voice.wav", "text": "Hello."}])
    assert (result["frames"], result["steps"], result["profile"]) == (500, 0, "default")
    with pytest.raises(ValueError, match="text spoken"):
        options("drama3", speakers=[{"path": "voice.wav", "text": " "}])
    with pytest.raises(ValueError, match="at most 16"):
        options("drama3", speakers=[{"path": "v.wav", "text": "x"}] * 17)
    with pytest.raises(ValueError, match="profiles"):
        options("drama3", profile="turbo")
    with pytest.raises(ValueError, match="not supported"):
        options("yue2", speakers=[{"path": "v.wav", "text": "x"}])


def test_drama3_layout_requires_runtime_files(tmp_path):
    (tmp_path / "orbitquant_manifest.json").write_text(json.dumps({"format": "drama3-orbitquant"}))
    with pytest.raises(ValueError, match="missing run_tts.py"):
        model.validate_layout(tmp_path, "drama3")
    for name in ("run_tts.py", "drama3_orbitquant.py", "codec.pth", "model.safetensors.index.json"):
        (tmp_path / name).write_text("x")
    model.validate_layout(tmp_path, "drama3")


def test_drama3_command_line_selects_runtime_flags(tmp_path):
    base = options("drama3", speakers=[{"path": "ref.wav", "text": "Hello."}])
    args = worker.drama3_arguments(tmp_path, base, tmp_path / "out")
    assert args[:2] == [str(tmp_path / "run_tts.py"), "--model"]
    assert args[args.index("--reference-audio") + 1] == "ref.wav"
    assert args[args.index("--reference-text") + 1] == "Hello."
    assert args[args.index("--max-new-tokens") + 1] == "500"
    assert "--eager" not in args and "--cpu-offload" not in args
    dialogue = dict(base, prompt="<|speaker:0|> Hi. <|speaker:1|> Hello.")
    assert "--eager" in worker.drama3_arguments(tmp_path, dialogue, tmp_path / "out")
    offload = dict(base, profile="cpu-offload")
    assert "--cpu-offload" in worker.drama3_arguments(tmp_path, offload, tmp_path / "out")


def test_audio_node_pairs_connected_speakers_with_their_text():
    inputs = media_nodes._inputs("audio")
    assert [k for k in inputs["optional"] if k.startswith("speaker_audio_")] == [
        f"speaker_audio_{i}" for i in range(1, media_nodes.SPEAKER_SLOTS + 1)
    ]
    slots = {"speaker_audio_1": "a", "speaker_text_1": "one", "speaker_text_2": "orphan",
             "speaker_audio_3": "c", "speaker_text_3": "three"}
    assert media_nodes._collect_speakers(slots) == [("a", "one"), ("c", "three")]


def test_reference_audio_is_written_as_pcm_wav(tmp_path):
    torch = pytest.importorskip("torch")
    import wave

    audio = {"waveform": torch.tensor([[[0.0, 0.5, -0.5, 1.5]]]), "sample_rate": 24000}
    media_nodes._write_wav(tmp_path / "voice.wav", audio)
    with wave.open(str(tmp_path / "voice.wav")) as handle:
        assert (handle.getnchannels(), handle.getframerate(), handle.getnframes()) == (1, 24000, 4)
        frames = handle.readframes(4)
    assert list(memoryview(frames).cast("h")) == [0, 16384, -16384, 32767]


def test_flux3_offload_profile_is_limited_to_flux3():
    assert options("flux3", profile="model-offload")["profile"] == "model-offload"
    assert options("flux3", profile="int8-attention")["profile"] == "int8-attention"
    with pytest.raises(ValueError, match="profiles"):
        options("flux3", profile="eager")
    with pytest.raises(ValueError, match="profiles"):
        options("krea2", profile="model-offload")
    assert "profile" in media_nodes._inputs("image")["optional"]


FAKE_SERVER = """
import json, os, sys
PREFIX = "ORBITQUANT-RESULT "
for line in sys.stdin:
    path = line.strip()
    request = json.load(open(path))
    print("log line for", os.path.basename(os.path.dirname(path)), flush=True)
    ok = request["options"].get("fail") is None
    if ok:
        json.dump({"image": "x", "pid": os.getpid()}, open(request["result"], "w"))
    status = {"request": path, "ok": ok}
    if not ok:
        status["error"] = "ValueError: bad request"
    print(PREFIX + json.dumps(status), flush=True)
"""


def _kept_request(tmp_path, name, **options):
    destination = tmp_path / name
    destination.mkdir()
    return {"destination": str(destination), "result": str(destination / "result.json"),
            "options": options}


def _kept(tmp_path, name, interrupt=lambda: None, **options):
    request = _kept_request(tmp_path, name, **options)
    return media_nodes.run_worker(request, "", interrupt, keep_loaded=True)


@pytest.fixture
def fake_server(monkeypatch, tmp_path):
    script = tmp_path / "server.py"
    script.write_text(FAKE_SERVER)
    monkeypatch.setattr(media_nodes, "WORKER_SCRIPT", script)
    yield
    media_nodes.stop_serving()


def test_kept_worker_serves_consecutive_requests_in_one_process(fake_server, tmp_path):
    first = _kept(tmp_path, "a")
    second = _kept(tmp_path, "b")
    assert first["pid"] == second["pid"]
    assert "log line for b" in (tmp_path / "b" / "generation.log").read_text()


def test_kept_worker_failure_raises_and_keeps_the_process(fake_server, tmp_path):
    first = _kept(tmp_path, "a")
    with pytest.raises(RuntimeError, match="bad request"):
        _kept(tmp_path, "b", fail=True)
    third = _kept(tmp_path, "c")
    assert first["pid"] == third["pid"]


def test_interrupt_stops_the_kept_worker(fake_server, tmp_path):
    _kept(tmp_path, "a")
    worker = next(iter(media_nodes._SERVING.values()))

    def interrupt():
        raise InterruptedError("cancelled")

    with pytest.raises(InterruptedError):
        _kept(tmp_path, "b", interrupt)
    assert not media_nodes._SERVING
    assert worker.process.poll() is not None


def test_a_run_without_keep_loaded_stops_the_kept_worker(fake_server, monkeypatch, tmp_path):
    _kept(tmp_path, "a")
    worker = next(iter(media_nodes._SERVING.values()))
    monkeypatch.setattr(media_nodes, "_run_once", lambda *a: None)
    with pytest.raises(RuntimeError, match="did not return a result"):
        media_nodes.run_worker(_kept_request(tmp_path, "b"), "", lambda: None)
    assert not media_nodes._SERVING
    assert worker.process.poll() is not None


def test_serving_cache_loads_once_per_key_and_releases_on_change(monkeypatch):
    monkeypatch.setattr(worker, "_SERVING", True)
    monkeypatch.setattr(worker, "_LOADED", {})
    loads = []
    monkeypatch.setattr(worker, "release_cached", lambda: loads.append("release"))
    assert worker.cached("a", lambda: loads.append("a") or "A") == "A"
    assert worker.cached("a", lambda: loads.append("a") or "A") == "A"
    assert worker.cached("b", lambda: loads.append("b") or "B") == "B"
    assert loads == ["release", "a", "release", "b"]


def test_one_shot_worker_does_not_cache(monkeypatch):
    monkeypatch.setattr(worker, "_SERVING", False)
    loads = []
    worker.cached("a", lambda: loads.append(1))
    worker.cached("a", lambda: loads.append(1))
    assert loads == [1, 1]


def test_call_counter_keeps_the_signature_of_the_wrapped_forward():
    # The MiniMax-H3-Image pipeline passes only the inputs that the transformer's forward names.
    import inspect

    calls = []

    class Model:
        def forward(self, hidden_states, token_tags, return_dict=True):
            return hidden_states, token_tags

    counted = worker._count_calls(Model().forward, lambda: calls.append(1))
    names = list(inspect.signature(counted).parameters)
    assert names == ["hidden_states", "token_tags", "return_dict"]
    assert counted(1, token_tags=2) == (1, 2)
    assert calls == [1]


def test_ideogram46_defaults_references_and_profiles():
    result = options("ideogram46")
    assert (result["width"], result["height"], result["steps"]) == (1024, 1024, 12)
    assert options("ideogram46", references=["a.png", "b.png"])["width"] == 0
    assert options("ideogram46", references=["a.png"], width=768, height=512)["width"] == 768
    assert options("ideogram46", profile="model-offload")["profile"] == "model-offload"
    with pytest.raises(ValueError, match="profiles"):
        options("ideogram46", profile="int8-attention")


def test_ideogram46_requires_hive_moderation_keys(monkeypatch):
    monkeypatch.setattr(worker, "_has_module", lambda name: True)
    monkeypatch.delenv("HIVE_TEXT_MODERATION_KEY", raising=False)
    monkeypatch.setenv("HIVE_VISUAL_MODERATION_KEY", "set")
    with pytest.raises(RuntimeError, match="HIVE_TEXT_MODERATION_KEY"):
        worker.check_environment("ideogram46")
    monkeypatch.setenv("HIVE_TEXT_MODERATION_KEY", "set")
    worker.check_environment("ideogram46")


def test_release_runtimes_report_missing_modules(monkeypatch):
    monkeypatch.setattr(worker, "_has_module", lambda name: name != "offload_extra")
    with pytest.raises(RuntimeError, match="pi-H3 needs offload_extra"):
        worker.check_environment("pi_h3")


def test_pi_h3_sizes_steps_frames_and_reference_modes():
    result = options("pi_h3")
    assert (result["width"], result["height"], result["steps"], result["frames"]) == (
        0,
        0,
        2,
        124,
    )
    assert result["profile"] == "keyframes"
    assert options("pi_h3", width=576, height=1024, steps=4, frames=243)["height"] == 1024
    with pytest.raises(ValueError, match="pi-H3 sizes"):
        options("pi_h3", width=1024, height=1024)
    with pytest.raises(ValueError, match="2 or 4 steps"):
        options("pi_h3", steps=3)
    with pytest.raises(ValueError, match="17n"):
        options("pi_h3", frames=125)
    with pytest.raises(ValueError, match="17n"):
        options("pi_h3", frames=260)
    assert len(options("pi_h3", references=["a", "b"])["references"]) == 2
    with pytest.raises(ValueError, match="first and a last frame"):
        options("pi_h3", references=["a", "b", "c"])
    assert len(options("pi_h3", profile="subjects", references=["a"] * 9)["references"]) == 9
    with pytest.raises(ValueError, match="up to 9"):
        options("pi_h3", profile="subjects", references=["a"] * 10)
    assert options("pi_h3", allocator_cap_gib=12)["allocator_cap_gib"] == 12


def test_ace_music_duration_profiles_and_command_line(tmp_path):
    result = generation_options(
        handle("ace_music"),
        "audio",
        prompt="indie pop",
        seed=2**40 + 7,
        lyrics="[verse]\nA small test song",
        duration_seconds=95,
        profile="low-vram",
    )
    assert (result["duration_seconds"], result["profile"], result["steps"]) == (95, "low-vram", 15)
    args = worker.ace_music_arguments(tmp_path, tmp_path / "base", result, tmp_path / "out")
    assert args[0] == str(tmp_path / "run_ace_oq.py")
    assert args[args.index("--models") + 1] == str(tmp_path / "base")
    assert args[args.index("--lyrics") + 1] == "[verse]\nA small test song"
    assert args[args.index("--seed") + 1] == "7"
    assert args[args.index("--duration") + 1] == "95"
    assert "--duration" not in worker.ace_music_arguments(
        tmp_path, tmp_path, options("ace_music"), tmp_path
    )
    with pytest.raises(ValueError, match="600 seconds"):
        options("ace_music", duration_seconds=601)
    with pytest.raises(ValueError, match="ACE Music only"):
        options("yue2", duration_seconds=60)
    assert "duration_seconds" in media_nodes._inputs("audio")["optional"]


def test_upscale_options_check_scale_creativity_and_profile():
    image = handle("kandinsky_image_sr")
    video = handle("kandinsky6_vsr")
    assert upscale_options(image, "image_upscale", scale=1)["profile"] == "default"
    assert upscale_options(image, "image_upscale", scale=2, profile="bf16-vae")["scale"] == 2.0
    with pytest.raises(ValueError, match="scales: 1, 2, 4"):
        upscale_options(image, "image_upscale", scale=2.25)
    with pytest.raises(ValueError, match="Creativity"):
        upscale_options(image, "image_upscale", scale=4, creativity=9)
    assert upscale_options(video, "video_upscale", scale=2.25)["profile"] == "fast"
    assert upscale_options(video, "video_upscale", scale=4, profile="16gb")["profile"] == "16gb"
    with pytest.raises(ValueError, match="profiles"):
        upscale_options(video, "video_upscale", scale=2, profile="bf16-vae")
    with pytest.raises(ValueError, match="use OrbitQuant Upscale Video"):
        upscale_options(video, "image_upscale", scale=2)


@pytest.mark.parametrize(
    "adapter, manifest, files",
    [
        (adapter, {key: value}, required)
        for adapter, (_, key, value, required) in model.RELEASE_LAYOUTS.items()
    ],
)
def test_release_layouts_check_the_manifest_and_runtime_files(tmp_path, adapter, manifest, files):
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "other"}))
    with pytest.raises(ValueError, match="requires"):
        model.validate_layout(tmp_path, adapter)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=f"missing {files[0]}"):
        model.validate_layout(tmp_path, adapter)
    for name in files:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    model.validate_layout(tmp_path, adapter)


def test_ace_music_layout_requires_the_runner_and_the_artifact(tmp_path):
    with pytest.raises(ValueError, match="missing run_ace_oq.py"):
        model.validate_layout(tmp_path, "ace_music")
    for name in (
        "run_ace_oq.py",
        "ace_oq.py",
        "ace_oq_worker.py",
        "dit-orbitquant/model.safetensors",
        "dit-orbitquant/orbitquant_manifest.json",
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    model.validate_layout(tmp_path, "ace_music")


def test_image_upscale_returns_one_comfy_batch(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    image = pytest.importorskip("PIL.Image")
    calls = {}

    def fake_upscale(model_handle, media_type, write_inputs, keep_loaded=False, **settings):
        calls["inputs"] = write_inputs(tmp_path)
        calls["settings"] = settings
        outputs = []
        for index in range(len(calls["inputs"])):
            path = tmp_path / f"image-{index}.png"
            image.new("RGB", (8, 4), (255, 0, 0)).save(path)
            outputs.append(str(path))
        return {"images": outputs}, tmp_path

    monkeypatch.setattr(media_nodes, "_upscale", fake_upscale)
    batch = torch.zeros(2, 2, 4, 3)
    result, report = media_nodes.OrbitQuantUpscaleImage().upscale(
        handle("kandinsky_image_sr"), batch, "4", 3
    )
    assert result.shape == (2, 4, 8, 3) and result.dtype == torch.float32
    assert len(calls["inputs"]) == 2
    assert calls["settings"] == {"scale": 4.0, "creativity": 3, "profile": "default"}
    assert json.loads(report)["images"][0].endswith("image-0.png")


def test_video_upscale_starts_cuda_with_expandable_segments(monkeypatch, tmp_path):
    submitted = {}
    monkeypatch.setattr(media_nodes, "_new_destination", lambda m: tmp_path)
    monkeypatch.setattr(
        media_nodes,
        "_submit",
        lambda m, o, d, total, keep, environment=None: submitted.update(
            options=o, environment=environment
        )
        or {},
    )
    media_nodes._upscale(
        handle("kandinsky6_vsr"),
        "video_upscale",
        lambda destination: [str(destination / "input.mp4")],
        scale=2.25,
        profile="16gb",
        seed=5,
    )
    assert submitted["environment"] == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    assert submitted["options"]["inputs"] == [str(tmp_path / "input.mp4")]
    assert submitted["options"]["seed"] == 5


@pytest.mark.parametrize(
    ("comfy_setting", "worker_setting"),
    [
        ("backend:cudaMallocAsync", None),
        ("max_split_size_mb:512,backend:cudaMallocAsync", "max_split_size_mb:512"),
        ("max_split_size_mb:512", "max_split_size_mb:512"),
        (None, None),
    ],
)
def test_workers_drop_comfyui_async_allocator(monkeypatch, comfy_setting, worker_setting):
    if comfy_setting is None:
        monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    else:
        monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", comfy_setting)
    assert media_nodes._worker_environment().get("PYTORCH_CUDA_ALLOC_CONF") == worker_setting
    vsr = media_nodes._worker_environment(media_nodes.VSR_ENVIRONMENT)
    assert vsr["PYTORCH_CUDA_ALLOC_CONF"] == (worker_setting or "expandable_segments:True")
