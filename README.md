# ComfyUI-OrbitQuant

Generate images, video with audio, and music, and upscale images and video, with WaveCut's OrbitQuant models.
The model loader downloads an immutable Hugging Face revision and selects the matching runtime.
Outputs connect to ComfyUI's standard `SaveImage`, `SaveVideo`, and `SaveAudio` nodes.

## Quick start

1. Install this repository in `ComfyUI/custom_nodes` and install `requirements.txt` with ComfyUI's Python.
2. Prepare the model environment below. Restart ComfyUI.
3. Open **Templates → ComfyUI-OrbitQuant** and select an image, video, or music workflow.
4. Choose a model in **OrbitQuant Model Loader**. Empty `model_path` and `repo_id` use the selected public release.
5. Connect the loader to the matching generator and run the workflow.

The [example workflows](example_workflows) include Kandinsky at 320p and 480p, FLUX.2 klein, FLUX.3 klein, MOSS-Image, Fibo 2.0 Dev and Edit Turbo, MiniMax-H3-Image, Ideogram 4.6 Dev, MiniMax H3, pi-H3, Vimoo 1.0 and 1.0 Lite, YuE2, ACE Music v1 Flash, Drama 3, Kandinsky ImageSR 2.0 and Kandinsky 6.0 VSR 2.0.
Zero dimensions, frames, or steps use that model's release defaults.

## Models

| Family | Published quantizations | Output | Reference images |
| --- | --- | --- | --- |
| Kandinsky 6 Lite distilled 5s | W4A4 transformer + W4A6 text encoder | Video + audio | — |
| FLUX.2 klein 4B | W4A4, W3A3, W2A4, W2A3 | Image | Yes |
| FLUX.2 klein 9B | W4A4 | Image | Yes |
| FLUX.1 schnell | W4A4, W3A3, W2A4, W2A3 | Image | — |
| Z-Image Turbo | W4A4, W3A3, W2A4, W2A3 | Image | — |
| Wan 2.1 T2V 1.3B | W4A6, W4A4 | Video | — |
| Ideogram v4 Instant | W4A4, W3A3, W2A4, W2A3, W4A6 | Image | — |
| MiniMax H3 | W4A4 | Video + audio | One |
| Krea 2 Turbo | W4A4 | Image | — |
| Turbo Image 2.1 | W4A4 | Image | Yes |
| Boogu Image 0.1 Turbo | W4A8 | Image | Yes |
| FLUX.3 Image Klein | W4A8 | Image | Yes, up to 10 |
| MOSS-Image SFT | W4A8 | Image | — |
| Fibo 2.0 Dev | W4A8 | Image | Yes, up to 4 |
| Fibo 2.0 Edit Turbo | W4A8 | Image | Yes, up to 4 |
| MiniMax-H3-Image | W4A8 | Image | Yes, up to 16 |
| Vimoo 1.0 | W4A8 | Video | One (first frame) |
| Vimoo 1.0 Lite | W4A8 | Video | One (first frame) |
| YuE2 3B | W4A4 | 48 kHz stereo audio | — |
| Drama 3 | W4A4, W2A2 | Speech audio | Voice references |
| Ideogram 4.6 Dev | W4A8 | Image | Yes |
| pi-H3 (MiniMax-H3, 2 or 4 steps) | W4A8 | Video + audio | First and last frame, or up to 9 subjects |
| ACE Music v1 Flash | W4A8 DiT | Stereo song audio | — |
| Kandinsky ImageSR 2.0 | W4A8 | Image upscale ×1, ×2, ×4 | Input image |
| Kandinsky 6.0 VSR 2.0 distilled 2 steps | W4A8 | Video upscale ×2, ×2.25, ×4 | Input video |

The catalog contains 40 public repositories. For a compatible private variant, select its base recipe and set `repo_id`.
Use `hf auth login` in the worker environment for private or gated repositories.
Alternatively, set `model_path` to a complete local release. The loader validates its layout before generation.

## Model environments

The new generators run in a separate process. `python_executable` selects an existing Python environment.
An empty value uses ComfyUI's Python. The nodes never install or upgrade packages during generation.
An isolated environment avoids changing dependencies used by other custom nodes.

The common CUDA environment covers the image models, Kandinsky, and Wan. MiniMax H3 and YuE2 use the separate environments described below.

Use Python 3.12 and the following packages for the common environment:

```bash
python3.12 -m venv /path/to/orbitquant-env
source /path/to/orbitquant-env/bin/activate
python -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install "orbitquant[hf]==0.19.1" \
  "diffusers @ git+https://github.com/huggingface/diffusers.git@d961a388fd02e4db38d17350c8dd9b8abe642e05" \
  "transformers>=5.17,<6" accelerate av imageio-ffmpeg pillow librosa soundfile einops kernels bitsandbytes
python -m orbitquant.cli.main kernels-install
```

Set `python_executable=/path/to/orbitquant-env/bin/python` in the loader.
The published media recipes require NVIDIA CUDA. This release does not claim CPU, MPS, AMD, or Intel generation support.
GPU and host RAM requirements depend on the model. An 8 GB Kandinsky profile does not imply that every model fits 8 GB.

YuE2 uses its bundled OrbitQuant and native kernels in a separate Python 3.12 / Torch 2.10.0 CUDA 12.8 environment.
Follow the [YuE2 setup](https://huggingface.co/WaveCut/YuE2-3B-OrbitQuant-W4A4#run), then select that environment's Python.
Its published kernels support SM89 and SM120.

MiniMax H3 requires Diffusers revision `abc5e9bf71fd38f53cd471bc3acaa84bc5ecbfdc`.
Use the same Torch and OrbitQuant versions in a separate environment, with that Diffusers revision instead of the common revision.
The model loader's `python_executable` selects it. Newer Diffusers releases removed APIs used by the published MiniMax runner.

FLUX.3 Klein runs on Black Forest Labs' native `flux3` package. Add the pinned revision to the common environment
without its dependencies; the release brings its own runtime files:

```bash
python -m pip install --no-deps \
  "flux3 @ git+https://github.com/black-forest-labs/flux-3-image-klein.git@bfc8889a4497f846416f253a3972a1941ac698b9"
```

The node sends the prompt to FLUX.3 Klein as typed. The model is trained on the captions of Black Forest Labs'
[prompt upsampler](https://huggingface.co/black-forest-labs/flux-3-image-klein-pup), so write such a caption or make one
with `python -m flux3.pup` as the [model card](https://huggingface.co/WaveCut/FLUX-3-Image-Klein-OrbitQuant-W4A8) describes.

Drama 3 uses the runtime that its release installs into a separate Python 3.12 / Torch 2.8.0 CUDA 12.8 environment.
Download the release, run its `install_runtime.py` as the [Drama 3 model card](https://huggingface.co/WaveCut/Drama-3-OrbitQuant-W4A4) describes,
then select that environment's Python in the loader:

```bash
hf download WaveCut/Drama-3-OrbitQuant-W4A4 --local-dir /models/Drama-3-OrbitQuant-W4A4
python /models/Drama-3-OrbitQuant-W4A4/install_runtime.py --venv /models/drama3-env
```

Fibo 2.0 needs a Diffusers revision that contains `BriaFibo2Pipeline`; Diffusers 0.41.0 does not. Use a separate
environment with the same Torch, `orbitquant[hf]==0.18.0`, `transformers==5.20.1` and this revision:

```bash
python -m pip install \
  "diffusers @ git+https://github.com/huggingface/diffusers.git@48cdbaef5ee3d718aaee392b44f2099ae511c4a5"
```

Vimoo 1.0 and 1.0 Lite run on the Vimoo-AI Diffusers fork. Use a separate environment with the same Torch and
`orbitquant[hf]==0.18.0`:

```bash
python -m pip install "orbitquant[hf]==0.18.0" "transformers==5.22.2" accelerate sentencepiece protobuf imageio imageio-ffmpeg \
  "diffusers @ git+https://github.com/Vimoo-AI/diffusers@6d0bfa301cd3ff919e5a261582704c1ae74696b0"
```

MiniMax-H3-Image runs on the Diffusers commit that merged MiniMax-H3-Image. Use a separate environment with the same
Torch and `orbitquant[hf]==0.18.0`:

```bash
python -m pip install "orbitquant[hf]==0.18.0" "transformers==5.22.2" accelerate \
  "diffusers @ git+https://github.com/huggingface/diffusers@875373ac7f5856071e345a3e394c74efccc6b9e6"
```

The release card pins this commit. No Diffusers release on PyPI includes MiniMax-H3-Image yet (the latest is 0.42.1);
the pin moves to the first release that does.

Kandinsky ImageSR 2.0 and Kandinsky 6.0 VSR 2.0 share one environment with Diffusers 0.43.0 and KandinskyLab's
`kandinsky-image-sr` wheel:

```bash
python -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install "orbitquant[hf]==0.19.1" "diffusers==0.43.0" "transformers>=5.20,<6" accelerate av pillow \
  "kandinsky-image-sr @ https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF/resolve/fd69872c1725fb570b66cdcfbfb4c767c9a4be92/python/kandinsky_image_sr-1.1.1-py3-none-any.whl"
```

pi-H3 runs on LakonLab's MiniMax-H3 pipeline and streams its weights with `offload-extra`. Follow the
[pi-H3 setup](https://huggingface.co/WaveCut/pi-H3-OrbitQuant-W4A8#usage) in a separate environment and add
`imageio` and `lpips`, which LakonLab imports at module level (`python -m pip install imageio lpips`). The worker
downloads the tokenizer, processor and audio VAE of MiniMax-H3 at the revision the release manifest names.

Ideogram 4.6 Dev uses Ideogram's `ideogram4` package. Accept the repository terms on Hugging Face, then install the
release requirements in a separate environment:

```bash
python -m pip install torch==2.15.0 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu132
python -m pip install accelerate -r requirements.txt   # requirements.txt of WaveCut/Ideogram-4.6-dev-OrbitQuant-W4A8
```

The release CLI screens the prompt, each reference image and the output with Hive moderation, and the worker does
the same. Set `HIVE_TEXT_MODERATION_KEY` and `HIVE_VISUAL_MODERATION_KEY` in the environment that starts ComfyUI;
without them the worker refuses the request before loading the model.

ACE Music v1 Flash runs the release's code: its language model on vLLM and its DiT and audio decoder on PyTorch.
Install the code at the commit the [model card](https://huggingface.co/WaveCut/ACE-Music-V1-Flash-OrbitQuant-W4A8#use-it)
names, then OrbitQuant, and select `.venv/bin/python` of that checkout:

```bash
git clone https://github.com/ACE-Music/ACE-Music-V1-Flash && cd ACE-Music-V1-Flash
git checkout 54cc0996633b726a1d01c7cec9e05816ef9b758e
uv sync --extra pytorch --extra vllm --extra encoder-quant
uv pip install orbitquant==0.19.1
```

The worker downloads `config.json`, `dit/`, `decoder/` and `lm-int4/` of `ACE-Music/ACE-Music-V1-Flash` at the
revision the quantized release was built from.

For Boogu, add the pinned official package to the common environment:

```bash
python -m pip install --no-deps \
  "boogu-image @ git+https://github.com/boogu-project/Boogu-Image.git@25f8f888298224a94e5ec2abafb98abea9031a0d"
```

The explicit dependency installation above supplies this adapter's runtime. The upstream package's optional optimization paths are outside this recipe.

## Generation controls

- **Kandinsky:** `fast`, `low-memory`, and `exact` use the released OrbitQuant runtime profiles. The distilled recipe uses 10 steps and 121 frames. Dimensions must be multiples of 16. The 320p template uses 576 × 320. `allocator_cap_gib` limits the PyTorch allocator, which excludes CUDA runtime allocations.
- **Turbo Image:** 4–8 steps select the corresponding distilled sigma schedule. The pipeline uses FP16 as specified by its release.
- **Ideogram:** enter plain text or a JSON caption with `high_level_description`. The adapter applies the published compatibility patch inside the worker process. It moves the text encoder to CUDA explicitly because this pipeline bypasses the normal offload hook.
- **Krea:** the adapter uses `no_grad` so its text cache can track tensor versions.
- **MiniMax H3:** use `balanced`, `speed`, or `minimum_vram`. Connect one reference image for Ref2VA. Without a reference, the node selects T2VA.
- **YuE2:** enter style in `prompt` and song text in `lyrics`. Profiles are `exact`, `fast`, `lowmem`, and `turbo`.
- **FLUX.3 Klein:** write a full scene caption. Short prompts give generic images. The default 16 steps match the distilled model, which uses no guidance. Zero dimensions give 1024 × 1024, or the size of the first reference image when references are connected. Connect up to 10 reference images. The `profile` input `model-offload` keeps the transformer, the text encoder and the autoencoder in host memory and moves each to the GPU for its own stage. `int8-attention` uses INT8 Q·K attention: it is faster and changes the image slightly. The release runs 8-bit transformer activations over 4-bit weights and needs `orbitquant` 0.13 or later in the model environment.
- **MOSS-Image:** write a detailed prompt; text in quotes is rendered on the image. Zero dimensions give 1024 × 1024 and zero steps give 50 steps with guidance 3, as in the original pipeline. The `profile` input `model-offload` keeps the transformer, the text encoder and the autoencoder in host memory and moves each to the GPU for its own stage. `int8-attention` uses INT8 Q·K attention: it is faster and changes the image slightly. The release runs 8-bit activations over 4-bit weights in the transformer and the text encoder and needs `orbitquant` 0.14 or later, Transformers 5.20 and Diffusers 0.41 in the model environment.
- **Fibo 2.0:** enter a structured VGL JSON caption. [`bria-vgl`](https://github.com/Bria-AI/vgl) writes one from plain language; the [caption guide](https://huggingface.co/briaai/Fibo-2.0-dev/blob/main/vgl/README.md) describes the fields. Dev uses 50 steps with guidance 5 and the release's negative caption; Edit Turbo uses 4 steps without guidance. Zero dimensions give 1024 × 1024, or the aspect ratio of the first reference image at about one megapixel when references are connected. Connect up to 4 reference images and put the change into the caption's `edit_instruction`. The node has no mask input; the release's `run_fibo2.py --mask` covers masked edits. Profiles are the same as for MOSS-Image. Both models are licensed under CC BY-NC 4.0.
- **Vimoo 1.0 and 1.0 Lite:** zero dimensions, frames and steps give the original defaults: 1280 × 720, 121 frames at 24 fps, 50 steps. Frame counts must be 4n + 1. Connect one reference image for image to video: it becomes the first frame; without one the node runs text to video. Vimoo 1.0 loads its separate image-to-video transformer for that task. Guidance, flow shift and the negative prompt follow the official examples. The `profile` input `model-offload` keeps the transformer, the text encoder, the autoencoder and the image encoder in host memory and moves each to the GPU for its own stage; `int8-attention` uses INT8 Q·K attention: it is faster and changes the video slightly. Both releases run 8-bit activations over 4-bit weights in the transformer and the Qwen2.5-VL text encoder.
- **MiniMax-H3-Image:** write a detailed English description of the whole image, as the [model card](https://huggingface.co/WaveCut/MiniMax-H3-Image-OrbitQuant-W4A8) describes; short prompts give plain images. Zero dimensions give 2048 × 2048; both sides must be multiples of 32, and the model is trained for 4 to 20 megapixels (16 MP gives the most detail). Zero steps give the model's six steps; the release supports only that schedule. Connect up to 16 reference images and refer to them in the prompt as `<Picture 1>`, `<Picture 2>` and so on. The `profile` input `model-offload` keeps the transformer, the text encoder and the autoencoder in host memory and moves each to the GPU for its own stage; `int8-attention` uses INT8 Q·K attention: it is faster at 16 MP and changes the image slightly. The release runs 8-bit activations over 4-bit weights in the transformer and the MiniMax-H3 text encoder. The MiniMax-H3-Image Community License excludes use in the European Union, the United Kingdom, the Republic of Korea and the United States.
- **Ideogram 4.6 Dev:** write a natural-language or structured JSON caption. Zero dimensions give 1024 × 1024, or the size of the first reference image when references are connected; sides must be multiples of 16. Zero steps give the release's 12 steps, one transformer pass per step without guidance. Connect IMAGE references to edit them. `model-offload` keeps the transformer, the language model and the autoencoder in host memory and moves each to the GPU for its own stage. Every request needs the Hive keys described above. The model is licensed under the Ideogram Non-Commercial Model Agreement.
- **pi-H3:** use MiniMax-H3's prompt format: `integrated_multimodal_description`, `overall_soundscape` and `non_diegetic_music`, with spoken words inside `<d>[Language] ...</d>`. Steps are 2 (default) or 4. Zero dimensions give 832 × 480, or the first frame's aspect at that pixel count; explicit sizes are 832 × 480 or 1024 × 576 in either orientation. Frames are 17n + 5, from 124 (the default, 5.2 s at 24 fps) to 243. The `keyframes` profile uses one connected image as the first frame and a second as the last frame; `subjects` puts up to 9 images of people, animals, objects or places into a new scene. `allocator_cap_gib` is the device-memory budget for streamed weights and activations; zero uses the release's 9 GiB.
- **ACE Music v1 Flash:** describe genre, instruments, vocals, mood and BPM in `prompt` and put the song text in `lyrics`, with section tags such as `[Verse 1]` and optional arrangement notes after a dash (`[Chorus - Full Band, Stacked Harmonies]`). Empty lyrics give an instrumental. `duration_seconds` sets the length up to 600 s; zero lets the model choose. `low-vram` uses the release's low-VRAM mode. Seeds are reduced to 32 bits, as the release draws them. A product or service that uses the model and is available to others must show "ACE Music" linked to [acemusic.ai](https://acemusic.ai), as the [model card](https://huggingface.co/WaveCut/ACE-Music-V1-Flash-OrbitQuant-W4A8#license-and-attribution) describes; individual audio files need no link.
- **Drama 3:** enter the text to speak in `prompt`. Connect voice references to `speaker_audio_1` to `speaker_audio_4` and type the words spoken in each reference in the matching `speaker_text_N`. Reference N speaks for `<|speaker:N-1|>`. `frames` limits the generated audio frames; zero uses 500. The `default` profile switches to `eager` for text with speaker tags. `cpu-offload` stores the backbone in host RAM.

**OrbitQuant Upscale Image** runs Kandinsky ImageSR 2.0 over every image of the batch: `scale` 4 or 2 upscales, 1 restores the image at its own size, `creativity` 0–8 sets the calibrated denoising strength (4 is the release default). The `bf16-vae` profile keeps the VAE in BF16 instead of its INT8 kernels. The first call of a new tile layout autotunes kernels; the Triton cache keeps the result for later processes.

**OrbitQuant Upscale Video** runs Kandinsky 6.0 VSR 2.0 at `scale` 2.25 (480p to 1080p), 2 or 4. The model takes 4n + 1 frames, so frames after the last such count are dropped; the report lists `frames_dropped`. The output keeps the frame rate and has no audio track. Profiles `fast` and `tiles` need about 30 and 26 GiB of device memory for 121 frames at 854 × 480 → 1920 × 1088; `24gb` and `16gb` keep the encoder and the latent upscaler in host memory and decode in smaller parts. Each run starts a new worker with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` unless the variable is already set.

**OrbitQuant Generate Image** sends the prompt as typed. The frontend's `{a|b}` dynamic-prompt pass removes every brace and `//` comment, so it is off for this node and JSON captions (Fibo 2.0, Ideogram) arrive intact. The video and audio generators keep it.

ComfyUI unloads its managed models before a worker starts.
**OrbitQuant Generate Image** has `keep_loaded`, on by default; **OrbitQuant Generate Model Video** has it too, off by default. Its worker stays alive and keeps the last model loaded, so the next request with the same model and profile skips process startup and loading. A request with another model or profile replaces the kept model in the same worker. Another Python environment, an audio run, a run with `keep_loaded` off, an interrupt or the ComfyUI exit stops the worker and frees its GPU memory.
With `keep_loaded` off, and for audio, each request starts a new worker, loads the model, and releases its CUDA allocations when it finishes.
Workers use PyTorch's default CUDA allocator: the node removes the `backend:cudaMallocAsync` entry that ComfyUI adds to `PYTORCH_CUDA_ALLOC_CONF` for its own process and keeps any other entries. vLLM (ACE Music) crashes while it captures CUDA graphs under that allocator, and the release memory profiles were measured without it.
The first request can include downloads and kernel compilation. Published warm pipeline timings exclude those costs.

Cancellation stops the worker process tree. Failed runs report the generation log path.
Logs, request metadata, and intermediate outputs remain in `ComfyUI/output/orbitquant` for diagnosis.
Use the standard save nodes to retain workflow metadata in the final media.

## ComfyUI integration

The current interface uses V3 `ComfyExtension`, typed schemas, asynchronous execution, and native media outputs.
On older ComfyUI versions, the package exposes the legacy mappings. Existing node identifiers remain unchanged.
The model handle contains only metadata, so ComfyUI does not cache CUDA tensors from an external process.

The new nodes are **OrbitQuant Model Loader**, **OrbitQuant Generate Image**, **OrbitQuant Generate Model Video**, **OrbitQuant Generate Audio**, **OrbitQuant Upscale Image**, and **OrbitQuant Upscale Video**.
The earlier **OrbitQuant Generate Video** node remains available for existing MiniMax workflows.

This integration follows the current [V3 node API](https://docs.comfy.org/custom-nodes/v3_migration),
[native data types](https://docs.comfy.org/custom-nodes/backend/datatypes), and
[workflow template format](https://docs.comfy.org/custom-nodes/workflow_templates).

## Verified environment

All 26 public catalog entries completed generation through ComfyUI's queue and standard save nodes on Linux with an RTX 4090.
The tested host used ComfyUI 0.39.0, frontend 1.55.14, Python 3.12.3, and Torch 2.12.1 CUDA 13.0.
YuE2 used its separate Torch 2.10.0 CUDA 12.8 worker. MiniMax used the pinned Diffusers environment above.

Image checks used 512 × 512 outputs. Kandinsky produced 576 × 320 video with 121 frames and stereo audio.
MiniMax produced 608 × 480 video with 124 frames and stereo audio. YuE2 produced 48 kHz stereo audio.
Wan completed 832 × 480 video with 81 frames and 50 steps. Reference-image generation passed for both FLUX.2 klein sizes, MiniMax, Turbo Image, and Boogu.
A compatible private variant passed through `repo_id`. Cancellation terminated the worker and restored the host GPU allocation to its idle level.
These are integration checks, not a new model-quality benchmark. Windows and physical 8 GB GPUs were not tested for this node release.

### FLUX.3 Klein and Drama 3

Both families ran through ComfyUI's queue with the standard save nodes on one RTX 5090 (Torch 2.12.1, CUDA 13.0, `orbitquant` 0.13.0).
Device memory is the total from NVML at 0.2 s intervals and includes the 1.0 GiB that the idle ComfyUI server holds. Worker RAM is the peak resident set of the generation process. Times are per request and include loading when the request starts a worker or changes the kept model.

| Request | Profile, worker | Device memory peak | Worker RAM peak | Time |
| --- | --- | ---: | ---: | ---: |
| FLUX.3 Klein, text to image, first request | default, kept | 12.6 GiB | 5.6 GiB | 26.3 s |
| FLUX.3 Klein, text to image, next request | default, kept | 12.6 GiB | 5.6 GiB | 3.0 s |
| FLUX.3 Klein, edit with one reference | default, kept | 12.7 GiB | 5.6 GiB | 6.0 s |
| FLUX.3 Klein, text to image, profile change | int8-attention, kept | 12.7 GiB | 6.8 GiB | 7.4 s |
| FLUX.3 Klein, text to image | int8-attention, kept | 12.6 GiB | 6.8 GiB | 3.0 s |
| FLUX.3 Klein, text to image | default, new worker | 12.6 GiB | 6.8 GiB | 21.6 s |
| FLUX.3 Klein, text to image | model-offload, new worker | 6.2 GiB | 9.6 GiB | 27.2 s |
| FLUX.3 Klein, edit with one reference | model-offload, new worker | 6.5 GiB | 9.9 GiB | 30.5 s |
| Drama 3 W4A4, one sentence | default, new worker | 28.5 GiB | 7.9 GiB | 31.2 s |

These are single requests on one GPU model. A GPU with less memory than the table was not tested.

### MOSS-Image

The MOSS-Image W4A8 release ran through ComfyUI v0.41.2's queue with the standard save node on one RTX 5090 (Torch 2.12.1, CUDA 13.0, `orbitquant` 0.14.0), 1024 × 1024, 50 steps, guidance 3.
Device memory is the NVML total at 0.2 s intervals and includes the 1.0 GiB that the idle ComfyUI server holds. Times are per request and include loading when the request starts a worker or changes the kept model.

| Request | Profile, worker | Device memory peak | Time |
| --- | --- | ---: | ---: |
| Text to image, first request | default, kept | 12.8 GiB | 32.4 s |
| Text to image, next request | default, kept | 11.8 GiB | 15.1 s |
| Text to image, profile change | int8-attention, kept | 12.8 GiB | 18.3 s |
| Text to image, next request | int8-attention, kept | 11.6 GiB | 13.2 s |
| Text to image | default, new worker | 12.8 GiB | 29.3 s |
| Text to image | model-offload, new worker | 9.9 GiB | 38.4 s |

The worker holds 6.4 GiB of host memory with the default profile and 10.8 GiB with `model-offload`.

### Fibo 2.0

The Fibo 2.0 Dev and Edit Turbo W4A8 releases ran through ComfyUI v0.42.1's queue with the standard save node on one RTX 5090 (Torch 2.12.1, CUDA 13.0, `orbitquant` 0.16.1). Text to image was 1024 × 1024 with 50 steps and guidance 5; the edits changed one 1216 × 830 photo (1264 × 864 output) with 50 steps and guidance 5 (Dev) or 4 steps without guidance (Edit Turbo).
Device memory is the NVML total at 0.2 s intervals and includes the 1.0 GiB that the idle ComfyUI server holds. Times are per request and include loading when the request starts a worker or changes the kept model.

| Request | Profile, worker | Device memory peak | Worker RAM peak | Time |
| --- | --- | ---: | ---: | ---: |
| Dev, text to image, first request | default, kept | 12.3 GiB | 5.0 GiB | 29.2 s |
| Dev, text to image, next request | default, kept | 12.4 GiB | 5.0 GiB | 20.2 s |
| Dev, edit with one reference | default, kept | 12.7 GiB | 5.0 GiB | 51.4 s |
| Dev, text to image, profile change | int8-attention, kept | 13.0 GiB | 6.6 GiB | 21.3 s |
| Dev, text to image | model-offload, new worker | not separated | 10.0 GiB | 38.3 s |
| Edit Turbo, edit, model change | default, kept | 12.8 GiB | 5.0 GiB | 11.2 s |
| Edit Turbo, edit, next request | default, kept | 12.8 GiB | 5.0 GiB | 3.0 s |
| Edit Turbo, edit | model-offload, new worker | not separated | 9.9 GiB | 20.1 s |

The `model-offload` requests started while the previous worker still held its memory, so the NVML total does not separate their peak. The release cards measure `--offload` alone at 5.9 GiB (Dev) and 6.3 GiB (Edit Turbo).
The first Dev image, the Dev edit, the first Edit Turbo edit and both `model-offload` images were pixel-identical to the output of the release's `run_fibo2.py` for the same caption, image and seed.

### Vimoo 1.0 and 1.0 Lite

The Vimoo-1.0-Lite and Vimoo-1.0 W4A8 releases ran through ComfyUI v0.44.0's queue with the standard save node on one RTX 5090 (Torch 2.12.1, CUDA 13.0, `orbitquant` 0.17.1). Lite made the default 1280 × 720 video with 121 frames and 50 steps. Vimoo-1.0 made 848 × 480 videos with 49 frames and 50 steps: at the default size it takes about 50 minutes per video on this GPU.
Device memory is the NVML total at 0.2 s intervals and includes the 1.0 GiB that the idle ComfyUI server holds. Times are per request and include loading when the request starts a worker or changes the kept model.

| Request | Profile, worker | Device memory peak | Time |
| --- | --- | ---: | ---: |
| Lite, text to video, first request | default, kept | 20.4 GiB | 285 s |
| Lite, text to video, next request | default, kept | 20.4 GiB | 278 s |
| Lite, image to video | default, kept | 24.5 GiB | 417 s |
| Lite, text to video, profile change | int8-attention, kept | not separated | 207 s |
| Lite, text to video | model-offload, new worker | not separated | 301 s |
| Vimoo-1.0, text to video, 848 × 480 × 49, first request | default, kept | 20.3 GiB | 150 s |
| Vimoo-1.0, image to video, 848 × 480 × 49, model change | default, kept | 21.0 GiB | 154 s |

The `int8-attention` and `model-offload` requests started while the previous worker still held its memory, so the NVML total does not separate their peak. The release cards measure each profile alone.
For the first Lite and the first Vimoo-1.0 request the worker's MP4 was byte-identical to the output of the release's `run_vimoo.py` for the same prompt and seed, and the frames that Save Video wrote were pixel-identical.

### MiniMax-H3-Image

The MiniMax-H3-Image W4A8 release ran through ComfyUI v0.44.0's queue with the standard save node on one RTX PRO 6000 Blackwell (96 GB; Torch 2.12.1, CUDA 13.0, `orbitquant` 0.18.0), with the frog prompt of the model card and 6 steps.
Device memory is the NVML total at 0.2 s intervals and includes the 1.2 GiB that the idle ComfyUI server holds. Times are per request and include loading when the request starts a worker or changes the kept model.

| Request | Profile, worker | Device memory peak | Worker RAM peak | Time |
| --- | --- | ---: | ---: | ---: |
| Text to image, 2048 × 2048, first request | default, kept | 29.8 GiB | 15.3 GiB | 16.2 s |
| Text to image, 2048 × 2048, next request | default, kept | 29.8 GiB | 15.3 GiB | 5.1 s |
| Edit with one reference, 2048 × 2048 | default, kept | 34.6 GiB | 15.3 GiB | 9.1 s |
| Text to image, 4096 × 4096 | default, kept | not separated | 15.3 GiB | 24.2 s |
| Text to image, 2048 × 2048, profile change | int8-attention, kept | not separated | 16.4 GiB | 11.1 s |
| Text to image, 2048 × 2048 | model-offload, new worker | not separated | 27.1 GiB | 35.6 s |

The kept worker does not return cached device memory between requests, and the `model-offload` request started while the previous worker still held its memory, so the NVML total does not separate those peaks. The [release card](https://huggingface.co/WaveCut/MiniMax-H3-Image-OrbitQuant-W4A8) measures each profile alone.
The first text-to-image image, the edit and the `model-offload` image were pixel-identical to the output of the release's `run_minimax_h3_image.py` for the same prompt, image and seed.

### Ideogram 4.6 Dev, Kandinsky ImageSR 2.0, Kandinsky 6.0 VSR 2.0, pi-H3 and ACE Music v1 Flash

These releases ran through ComfyUI v0.48.0's queue (frontend 1.61.17) with the standard save nodes on one RTX 5090 (32 GB, driver 595.112.07), with `orbitquant` 0.19.1 in every environment: Torch 2.12.1 CUDA 13.0 for ComfyUI, Kandinsky and pi-H3, Torch 2.15.0 CUDA 13.2 for Ideogram, and the ACE checkout's Torch 2.14.0 CUDA 13.0 with vLLM 0.34.0.
Device memory is the NVML total at 0.5 s intervals and includes the 0.5 GiB that the idle ComfyUI server holds. Times are per request and include loading when the request starts a worker or changes the kept model.

| Request | Profile, worker | Device memory peak | Time |
| --- | --- | ---: | ---: |
| Ideogram, text to image, 1024 × 1024, first request | default, kept | 14.8 GiB | 16.0 s |
| Ideogram, text to image, next request | default, kept | 14.8 GiB | 3.0 s |
| Ideogram, edit with one reference | default, kept | 14.8 GiB | 5.0 s |
| Ideogram, text to image | model-offload, new worker | not separated | 16.0 s |
| ImageSR ×2, 1024 → 2048, first request | default, kept | 6.0 GiB | 29.1 s |
| ImageSR ×4, 1024 → 4096 | default, kept | 6.0 GiB | 14.0 s |
| ImageSR ×1, restore at 1024 | bf16-vae, kept | 6.9 GiB | 21.1 s |
| pi-H3, text to video with sound, 832 × 480, 124 frames, 2 steps | default, new worker | 10.1 GiB | 29.1 s |
| pi-H3, text to video with sound, 4 steps | default, new worker | 9.9 GiB | 35.1 s |
| pi-H3, first frame from one image (640 × 640) | default, new worker | 9.9 GiB | 30.1 s |
| pi-H3, subject from one image | subjects, new worker | 9.3 GiB | 30.1 s |
| VSR ×2.25, 121 frames, 832 × 480 → 1856 × 1088 | fast, new worker | 28.0 GiB | 60.2 s |
| VSR ×2.25, same clip | 24gb, new worker | 19.7 GiB | 63.1 s |
| VSR ×2.25, same clip | 16gb, new worker | 14.5 GiB | 66.1 s |
| ACE Music, 60 s song with lyrics | default, new worker | 11.0 GiB | 78.1 s |
| ACE Music, length chosen by the model (62.8 s) | default, new worker | 11.0 GiB | 78.1 s |

The `model-offload` request stopped the kept worker first, so the NVML total does not separate its peak.
The Ideogram text-to-image image and the edit were pixel-identical to the output of the release's `run_ideogram46.py` for the same caption, image and seed, and the `model-offload` image was identical to the default one.
On the test host no Hive keys were available, so Ideogram's moderation calls were replaced by a stub that passes every check; with keys the worker calls Hive as the release CLI does.
pi-H3 wrote 24 fps video with 32 kHz stereo sound; ACE Music wrote 48 kHz stereo audio. With an empty Triton cache the first ImageSR request took 105 s and the first VSR videos about 155 s while their kernels tuned; the table shows runs with the cache of those earlier processes.
FLUX.2 klein 4B (in-process loader) also completed in the same session.

## Nodes

| Node | Purpose |
| --- | --- |
| `OrbitQuant Inspect Artifact` | Validate an OrbitQuant artifact directory and return a text summary plus structured metadata. |
| `OrbitQuant Pipeline Component Loader` | Attach any compatible `universal` or model-specific OrbitQuant component artifact to a pipeline attribute such as `transformer`. |
| `OrbitQuant FLUX Loader` | Attach a FLUX or FLUX.2 transformer artifact and reject non-FLUX policies. |
| `OrbitQuant Z-Image Loader` | Attach a Z-Image transformer artifact and reject other target policies. |
| `OrbitQuant Wan Loader` | Attach a Wan transformer artifact and reject other target policies. |
| `OrbitQuant Release Loader` | Validate any supported multicomponent release and select its allowlisted adapter from `comfyui_orbitquant.json`. |
| `OrbitQuant Generate Video` | Run a supported video release with durable intermediate artifacts and a standard ComfyUI video preview. |

Current ComfyUI uses the V3 entrypoint. Legacy mappings remain available when V3 is absent.

## Install

Install through ComfyUI-Manager, or clone this repository into ComfyUI's
custom node directory:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/iamwavecut/ComfyUI-OrbitQuant.git
```

ComfyUI-Manager installs `requirements.txt` (the `orbitquant` package) and then
runs `install.py`, which provisions the optimized native kernel package for
the current runtime by downloading the matching prebuilt variant wheel from
the OrbitQuant GitHub release. Provisioning is best effort: when no variant
matches the runtime, packed runtime modes fall back to OrbitQuant's Triton or
dequantized paths and the node pack keeps working.

For a manual clone, install the `orbitquant` package into the Python
environment used by ComfyUI and provision the native kernels explicitly:

```bash
python -m pip install "orbitquant>=0.19.1,<1"
python -m orbitquant.cli.main kernels-install
```

For the default optimized `runtime_mode="auto_fused"` path on CUDA, install
OrbitQuant with its kernel runtime extra. This provides the Triton fallback
used when no native variant matches:

```bash
python -m pip install "orbitquant[hf,kernels]>=0.19.1,<1"
```

If you install this node pack from PyPI, the same kernel runtime dependencies
are available through the node pack extra:

```bash
python -m pip install "comfyui-orbitquant[kernels]"
```

For a source checkout, install the package from the local OrbitQuant repository:

```bash
python -m pip install -e /path/to/OrbitQuant
```

For a source checkout with the kernel runtime dependencies:

```bash
python -m pip install -e "/path/to/OrbitQuant[kernels]"
```

Restart ComfyUI after installation.

## Usage

Use an OrbitQuant artifact directory produced by the OrbitQuant package or
downloaded from Hugging Face.

1. Load or create the source Diffusers pipeline in your workflow.
2. Add the matching OrbitQuant loader node.
3. Set `artifact_path` to the local artifact directory.
4. Connect the pipeline object into the loader node.
5. Keep `runtime_mode` at `auto_fused` for optimized packed-weight inference.
6. Use the returned pipeline object for the downstream generation nodes.

For model-specific loaders, the artifact `target_policy` is checked before the
component is attached:

| Loader | Accepted `target_policy` |
| --- | --- |
| `OrbitQuant FLUX Loader` | `flux`, `flux2` |
| `OrbitQuant Z-Image Loader` | `z_image` |
| `OrbitQuant Wan Loader` | `wan` |

Use `OrbitQuant Pipeline Component Loader` for artifacts with
`target_policy="universal"` or for future transformer components that do not
have a specialized node. This loader validates the artifact schema without
restricting the source architecture name.

### Runtime Modes

`runtime_mode` defaults to `auto_fused`. On supported devices, OrbitQuant will
use packed low-bit matmul kernels instead of materializing a full BF16/FP16
weight matrix. `activation_kernel_backend` defaults to `auto`; the
`triton_rocm` and `triton_xpu` backends are experimental in OrbitQuant.

Use `runtime_mode="dequant_bf16"` only as an explicit compatibility or debug
path when packed kernels are not installed in the ComfyUI Python environment.

## MiniMax H3 W4A4 video

The generic release nodes consume the Diffusers-native multicomponent release
instead of the older single-component artifact layout described below. Download
the public model into a local directory using the same environment as ComfyUI:

```bash
hf download WaveCut/MiniMax-H3-OrbitQuant-W4A4 \
  --local-dir /models/MiniMax-H3-OrbitQuant-W4A4
python -m pip install "orbitquant[hf,kernels]>=0.19.1,<1"
python -m pip install \
  "diffusers @ git+https://github.com/huggingface/diffusers.git@abc5e9bf71fd38f53cd471bc3acaa84bc5ecbfdc" \
  "transformers>=5.13,<6" accelerate av soundfile
```

On the RunPod ComfyUI image, start ComfyUI with its global allocator and offload
layers disabled. The OrbitQuant generator subprocess then owns the bounded
memory policy instead of competing with ComfyUI's DynamicVRAM and async-offload
hooks:

```bash
python main.py --listen 0.0.0.0 --port 8188 \
  --disable-cuda-malloc \
  --disable-dynamic-vram \
  --disable-async-offload
```

Load the [public workflow](evidence/minimax-h3/workflows/minimax-h3-t2va-ui.json)
or build the same graph with `OrbitQuant Release Loader` and `OrbitQuant
Generate Video`. The public node types are model-agnostic; H3-specific component
and execution rules live in the release config and an internal allowlisted
adapter, so another model family does not require another pair of nodes.

1. Set `OrbitQuant Release Loader.model_path` to the downloaded
   directory.
2. Connect its `release` output to `OrbitQuant Generate Video`.
3. For T2VA keep `task=t2va`. For Ref2VA choose `ref2va` and set
   `reference_path` to a local image.
4. Use `width=608`, `height=480`, and `steps=24` for the verified 480p recipe.
5. Start with `inference_profile=balanced`; choose another profile only for its
   documented memory/latency tradeoff.

The release schedule uses 24 sigma points and 23 denoiser forwards. MiniMax H3
requires 5–15 seconds at 24 FPS; `num_frames=124` is the shortest verified VAE
packing sequence and is therefore the default smoke. The text encoder enters
GPU memory layer-by-layer for conditioning and is then moved back to RAM before
the selected transformer runs.

### Inference profiles

All measurements below use W4A4 native packed kernels, no exact INT8 weight
cache, 608×480, 124 frames, 24 sigma points, and source FP32 VAEs. Process peaks
include CUDA allocations outside PyTorch's own accounting.

| Profile | Placement | Hardware | Task | Process peak | Denoise / generation |
| --- | --- | --- | --- | ---: | ---: |
| `balanced` (default) | streamed leaf offload, 12 GiB allocator cap | RTX PRO 6000 | T2VA | 6.36 GiB child; 6.90 GiB with idle ComfyUI | 46.68 s denoise |
| `speed` | resident transformer | RTX PRO 6000 | T2VA | 21.14 GiB | 46.84 s denoise; 51.10 s generation |
| `minimum_vram` | low-CPU-memory streamed leaf offload, 8 GiB cap | RTX 4090 | T2VA | 4.07 GiB | 154.25 s denoise; 188.70 s generation |
| `speed` | resident `transformer_ref` | RTX PRO 6000 | Ref2VA | 24.06 GiB | 118.48 s denoise; 155.42 s generation |

`balanced` is the Pareto default on the tested PRO 6000: streamed transfers
overlap compute closely enough to match resident denoising while cutting the
child's physical peak by about 70%. `minimum_vram` is the verified absolute
minimum endpoint. `speed` removes transformer transfers when VRAM is available.
Native-auto Torch Flash SDPA was the fastest supported attention path on the
tested CUDA 13 / SM120 stack; SageAttention2's available binary did not contain
SM120 code, and cuDNN was slower. These unsupported branches are not part of the
public recipe.

T2VA and Ref2VA both use sequential CUDA text conditioning. Ref2VA also encodes
the reference through the untouched source FP32 visual VAE before loading the
quantized `transformer_ref`; with a release runner from OrbitQuant 0.11 the
runner keeps the VAEs on the GPU for that encode when the device and the
profile's memory cap leave room, and streams them tiled otherwise. Visual decode
uses tiled source FP32 VAE offload; the source FP32 audio VAE enters GPU only for
its audio stage. Neither VAE is quantized.

The node saves generation logs, per-step checkpoints, and the latent bundle as
soon as each exists. Only after denoising succeeds does it decode with the
untouched source FP32 VAEs. The output is a standard ComfyUI `VIDEO`, so the
core preview and downstream video nodes work without VideoHelperSuite. Decode
also retains a high-quality CRF 1 yuv444p master next to the preview; the
published HEVC example is derived from that master at CRF 10.

The [proof bundle](evidence/minimax-h3/README.md) includes the official ComfyUI
workflow-image export with embedded JSON, live `/prompt` results, CRF 1 and HEVC
media, frame timelines, audio spectrum, exact revisions, and machine-readable
measurements.

## Artifact Requirements

The loader expects the standard OrbitQuant component artifact layout:

```text
artifact/
  README.md
  SHA256SUMS
  model_index.json
  model.safetensors
  quantization_config.json
  orbitquant_manifest.json
  orbitquant_codebooks.safetensors
  orbitquant_rotations.safetensors
  prompts.json
  benchmark/summary.json
```

`OrbitQuant Inspect Artifact` validates required files, checksums, tensor
shapes, source model metadata, bit settings, runtime mode, target policy, and
module counts.

## Python API

The node classes can also be called directly from Python when building a custom
ComfyUI workflow wrapper.

Inspect an artifact:

```python
from comfyui_orbitquant.nodes import OrbitQuantArtifactInspector

summary, info = OrbitQuantArtifactInspector().inspect(
    "/models/orbitquant/flux1-schnell-w4a4"
)
print(summary)
print(info["target_policy"])
```

Attach a FLUX-family transformer artifact to an existing pipeline object:

```python
from comfyui_orbitquant.nodes import OrbitQuantFluxLoader

pipeline, info = OrbitQuantFluxLoader().load(
    pipeline,
    "/models/orbitquant/flux1-schnell-w4a4",
    strict=True,
    runtime_mode="auto_fused",
    activation_kernel_backend="auto",
)
```

The nodes delegate artifact parsing and component loading to OrbitQuant:

```python
from orbitquant.artifacts import OrbitQuantManifest, validate_orbitquant_artifact
from orbitquant.pipeline import load_quantized_pipeline_component
```

Quantization math and weight loading remain in OrbitQuant.
