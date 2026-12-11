from __future__ import annotations

from typing import Any, Callable, Iterable, TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

from .base import MmprojModel, ModelBase, gguf
from .llama import LlamaModel
from .qwen import Qwen3_5TextModel

# Registered under both the class name and model_type. config.json may carry either.
_ARCH_NAMES = (
    "StreamVADMistralQwen35ForConditionalGeneration",
    "stream_vad_25hz_mistral_125hz_qwen35",
)


@ModelBase.register(*_ARCH_NAMES)
class StreamVADQwen35TextModel(Qwen3_5TextModel):
    """Qwen3.5 backbone of the stream-VAD checkpoint. The audio tower is a separate mmproj."""

    model_arch = gguf.MODEL_ARCH.QWEN35
    no_mtp = True

    def __init__(self, dir_model, *args, **kwargs):
        hparams = kwargs.pop("hparams", None)
        if hparams is None:
            hparams = ModelBase.load_hparams(dir_model, self.is_mistral_format)
        text = hparams.get("text_config") or {}
        merged = {**hparams, **text}
        if "architectures" in hparams:
            merged["architectures"] = hparams["architectures"]
        super().__init__(dir_model, *args, hparams=merged, **kwargs)

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, _gen = item
        if name.startswith(("audio_tower.", "audio_adapter.")):
            return None
        return super().filter_tensors(item)


@ModelBase.register(*_ARCH_NAMES)
class StreamVADQwen35AudioModel(MmprojModel):
    """Voxtral Realtime encoder plus the 2-frame GELU adapter that feeds Qwen3.5."""

    has_vision_encoder = False
    has_audio_encoder = True

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        assert self.hparams_audio is not None
        rope = self.hparams_audio.get("rope_parameters") or {}
        theta = rope.get("rope_theta", 1_000_000)
        if theta != 1_000_000:
            raise ValueError(f"audio rope_theta must be 1000000, got {theta}")
        downsample = self.global_config.get("audio_adapter_downsample_factor", 2)
        if downsample != 2:
            raise ValueError(f"audio_adapter_downsample_factor must be 2, got {downsample}")
        chunk = self.global_config.get("audio_tokens_per_chunk")
        if not isinstance(chunk, int) or isinstance(chunk, bool) or chunk <= 0:
            raise ValueError(f"audio_tokens_per_chunk must be a positive int, got {chunk!r}")

        self.gguf_writer.add_clip_projector_type(gguf.VisionProjectorType.STREAM_VAD_QWEN35)
        self.gguf_writer.add_audio_num_mel_bins(self.hparams_audio["num_mel_bins"])
        self.gguf_writer.add_audio_head_dim(self.hparams_audio["head_dim"])
        self.gguf_writer.add_audio_attention_layernorm_eps(self.hparams_audio.get("rms_norm_eps", 1e-5))
        self.gguf_writer.add_audio_window_size(self.hparams_audio["sliding_window"])
        self.gguf_writer.add_audio_stack_factor(downsample)
        self.gguf_writer.add_audio_chunk_size(chunk)

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        if ".conv" in name and ".weight" in name:
            return gguf.GGMLQuantizationType.F16
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        if not name.startswith(("audio_tower.", "audio_adapter.")):
            return None
        if name.startswith("audio_adapter.linear_1"):
            name = "audio.multi_modal_projector.linear_1" + name[len("audio_adapter.linear_1"):]
        elif name.startswith("audio_adapter.linear_2"):
            name = "audio.multi_modal_projector.linear_2" + name[len("audio_adapter.linear_2"):]
        return super().filter_tensors((name, gen))

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if "conv1.bias" in name or "conv2.bias" in name:
            data_torch = data_torch.unsqueeze(-1)

        # HF q/k are rotate-half. The encoder graph applies interleaved RoPE.
        if ".self_attn.q_proj." in name or ".self_attn.k_proj." in name:
            assert self.hparams_audio is not None
            n_head = self.hparams_audio["num_attention_heads"]
            data_torch = LlamaModel.permute(data_torch, n_head, n_head)

        yield from super().modify_tensors(data_torch, name, bid)
