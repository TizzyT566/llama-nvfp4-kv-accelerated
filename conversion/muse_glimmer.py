from __future__ import annotations

import json
from typing import Any, Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import LazyTorchTensor, MmprojModel, ModelBase, TextModel, gguf


def _unpermute_for_rope(tensor: "Tensor", n_heads: int) -> "Tensor":
    """Invert transformers' `_permute_for_rope`: HF stores Q/K in rotate_half layout,
    llama.cpp consumes the interleaved (NORM) layout."""
    if tensor.ndim == 2:
        dim1, dim2 = tensor.shape
        return tensor.view(n_heads, 2, dim1 // n_heads // 2, dim2).transpose(1, 2).reshape(dim1, dim2)
    if tensor.ndim == 1:
        (dim1,) = tensor.shape
        return tensor.view(n_heads, 2, dim1 // n_heads // 2).transpose(1, 2).reshape(dim1)
    raise ValueError(f"_unpermute_for_rope: unexpected shape {tuple(tensor.shape)}")


@ModelBase.register("MuseGlimmerForConditionalGeneration")
@ModelBase.example("meta-models/Muse-Glimmer-30B")
class MuseGlimmerModel(TextModel):
    model_arch = gguf.MODEL_ARCH.MUSE_GLIMMER

    def norm_shift(self, name: str) -> float:
        # All four layer norms use 1, the final norm uses 0.
        return 1.0 if name.endswith("layernorm.weight") else 0.0

    def set_vocab(self):
        self._set_vocab_gpt2()

        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(self.dir_model / "tokenizer.json"))
        eot_id = tok.token_to_id("<|eot|>")
        if isinstance(eot_id, int) and eot_id >= 0:
            self.gguf_writer.add_eot_token_id(eot_id)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hparams = self.hparams

        self.gguf_writer.add_final_logit_softcapping(hparams["final_logit_softcapping"])
        self.gguf_writer.add_logit_scale(hparams["output_multiplier"])
        self.gguf_writer.add_sliding_window(hparams["sliding_window"])
        self.gguf_writer.add_sliding_window_pattern([t == "sliding_attention" for t in hparams["layer_types"]])

    def _repack_nvfp4(self, name: str, weight: Tensor, scale: Tensor, scale2: Tensor, input_scale: Tensor):
        # The packed path bypasses modify_tensors. Move each Q/K row with its block scales.
        if name.endswith((".self_attn.q_proj.weight", ".self_attn.k_proj.weight")):
            is_q = name.endswith(".q_proj.weight")
            heads = int(self.hparams["num_attention_heads" if is_q else "num_key_value_heads"])
            weight = _unpermute_for_rope(weight, heads)
            scale = _unpermute_for_rope(scale.view(torch.uint8), heads).view(scale.dtype)
            if is_q:
                for norm_name, norm in self._qk_norms(int(name.split(".layers.")[1].split(".")[0])):
                    self.gguf_writer.add_tensor(norm_name, norm.numpy())
        super()._repack_nvfp4(name, weight, scale, scale2, input_scale)

    def _qk_norms(self, bid: int) -> Iterable[tuple[str, Tensor]]:
        for kind, factor in (("q", float(self.hparams["qk_scale_factor"])), ("k", 1.0)):
            norm_name = self.map_tensor_name(f"model.layers.{bid}.self_attn.{kind}_norm.weight")
            yield norm_name, torch.full((self.hparams["head_dim"],), factor, dtype=torch.float32)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        shift = self.norm_shift(name)
        if shift != 0.0:
            data_torch = data_torch + shift

        # Invert transformers' `_permute_for_rope` on Q/K, we keep ggml's NORM (interleaved) rope
        if ".self_attn.q_proj." in name:
            data_torch = _unpermute_for_rope(data_torch, int(self.hparams["num_attention_heads"]))
        elif ".self_attn.k_proj." in name:
            data_torch = _unpermute_for_rope(data_torch, int(self.hparams["num_key_value_heads"]))

        # Synthesize QK-norm weights to absorb qk_scale_factor.
        # MuseGlimmer implementation: scaleless RMSNorm followed by qk_scale_factor..
        if bid is not None and name.endswith(f"model.layers.{bid}.self_attn.q_proj.weight"):
            yield from self._qk_norms(bid)

        yield from super().modify_tensors(data_torch, name, bid)


@ModelBase.register("MuseGlimmerForConditionalGeneration")
@ModelBase.example("meta-models/Muse-Glimmer-30B")
class MuseGlimmerVisionModel(MmprojModel):
    def _generate_nvfp4_tensors(self):
        # ModelOpt mixes NVFP4 fc1 with E4M3 weights and one raw E8M0 byte per 32 values.
        super()._generate_nvfp4_tensors()
        assert self.hparams_vision is not None
        for key in list(self.model_tensors):
            if not key.endswith(".weight_scale_inv"):
                continue
            name = key.removesuffix("_scale_inv")
            weight = LazyTorchTensor.to_eager(self.model_tensors[name]())
            scale = LazyTorchTensor.to_eager(self.model_tensors[key]())
            if weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.uint8 or scale.ndim != 2 or weight.shape != (scale.shape[0], 32 * scale.shape[1]):
                raise ValueError(f"Expected MXFP8 1x32 blocks for {name}")
            weight = weight.view(torch.uint8)
            if name.endswith((".attn.q_proj.weight", ".attn.k_proj.weight")):
                heads = int(self.hparams_vision["num_attention_heads"])
                weight = _unpermute_for_rope(weight, heads)
                scale = _unpermute_for_rope(scale, heads)
            mapped = self.map_tensor_name(name)
            self.gguf_writer.add_tensor(mapped, weight.numpy(), raw_dtype=gguf.GGMLQuantizationType.F8_E4M3)
            self.gguf_writer.add_tensor(mapped.removesuffix(".weight") + ".scale", scale.view(torch.int8).numpy())
            del self.model_tensors[name], self.model_tensors[key]

    def get_vision_config(self) -> dict[str, Any] | None:
        c = self.global_config.get("vision_config")
        if not c:
            return None
        # MuseGlimmer actually uses dynamic size, initialize with nominal size
        image_size = c["pos_emb_height"] * c["patch_size"] * c["merge_size"]
        return {**c, "image_size": image_size}

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        assert self.hparams_vision is not None
        c = self.hparams_vision  # enriched vision_config from get_vision_config()

        is_1_5 = c.get("use_ij_pos_encoding", False)
        ratio = 4 if is_1_5 else 1
        if int(c.get("video_compression_ratio", ratio)) != ratio:
            raise ValueError(f"Expected video_compression_ratio={ratio}, got {c['video_compression_ratio']}")
        proj = gguf.VisionProjectorType.MUSE_GLIMMER_1_5 if is_1_5 else gguf.VisionProjectorType.MUSE_GLIMMER
        self.gguf_writer.add_clip_vision_projector_type(proj)
        self.gguf_writer.add_vision_attention_layernorm_eps(float(c["layer_norm_eps"]))
        self.gguf_writer.add_vision_spatial_merge_size(int(c["merge_size"]))

    @classmethod
    def filter_tensors(cls, item):
        name, gen = item
        keep = ("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")
        if not any(name.startswith(k) for k in keep):
            return None
        return super().filter_tensors((name, gen))

    # 3-layer projector MLP
    _MM_MLP_MAP = {
        "model.vision_adapter.fc1": (gguf.MODEL_TENSOR.V_MMPROJ, 0),
        "model.vision_adapter.fc2": (gguf.MODEL_TENSOR.V_MMPROJ, 1),
        "model.vision_projection":  (gguf.MODEL_TENSOR.V_MMPROJ, 2),
    }

    def modify_tensors(self, data_torch, name, bid):
        assert self.hparams_vision is not None
        if ".attn.q_proj." in name or ".attn.k_proj." in name:
            n_heads = int(self.hparams_vision["num_attention_heads"])
            data_torch = _unpermute_for_rope(data_torch, n_heads)
        # Split the pt=2 temporal slabs of the patch embedding into v.patch_embd.weight (.0) and
        # v.patch_embd.weight.1 for exact Conv3d(kt=2) temporal merging on video frame pairs
        # (for still images, build_inp_temporal_merge() sums both conv2d slices identically).
        if name.endswith("patch_embedder.patch_embedding.weight"):
            n_embd = data_torch.shape[0]
            pt = int(self.hparams_vision["patch_temporal"])
            ps = int(self.hparams_vision["patch_size"])
            slabs = data_torch.view(n_embd, pt, 3, ps, ps)
            base_name = self.map_tensor_name(name)
            if pt == 2:
                yield (base_name, slabs[:, 0].contiguous())
                yield (base_name + ".1", slabs[:, 1].contiguous())
                return
            data_torch = slabs.sum(dim=1)  # fallback for pt != 2
        stem, _, suffix = name.rpartition(".")
        if stem in self._MM_MLP_MAP:
            tensor_key, idx = self._MM_MLP_MAP[stem]
            yield (self.format_tensor_name(tensor_key, bid=idx, suffix="." + suffix), data_torch)
            return
        yield (self.map_tensor_name(name), data_torch)


@ModelBase.register("MuseGlimmerAssistantModel")
@ModelBase.example("meta-models/Muse-Glimmer-30B-assistant")
class MuseGlimmerAssistantModel(TextModel):
    model_arch = gguf.MODEL_ARCH.DFLASH

    def set_vocab(self):
        if self.target_model_dir is None:
            raise ValueError(
                "MuseGlimmerAssistant (DFlash drafter) requires --target-model-dir pointing to the "
                "target MuseGlimmer HF directory"
            )

        original_dir = self.dir_model
        self.dir_model = self.target_model_dir

        from . import get_model_class
        with open(self.target_model_dir / "config.json", "r", encoding="utf-8") as f:
            target_arch = json.load(f)["architectures"][0]
        target_cls = get_model_class(target_arch)
        if target_cls is not type(self):
            target_cls.set_vocab(self)  # ty: ignore[missing-attribute]
        else:
            super().set_vocab()

        self.dir_model = original_dir

        mask_token_id = self.hparams.get("mask_token_id")
        if mask_token_id is not None:
            self.gguf_writer.add_mask_token_id(int(mask_token_id))

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        h = self.hparams

        self.gguf_writer.add_block_size(int(h["block_size"]))

        # dflash.target_layers[k] refers to the inputs going into the ith layer, which come from the (i-1)th layer's output.
        # The transformers configuration refers to the outputs being recorded.
        self.gguf_writer.add_target_layers([int(x) + 1 for x in h["target_layer_ids"]])

        if h.get("sliding_window") and h.get("layer_types"):
            self.gguf_writer.add_sliding_window(int(h["sliding_window"]))
            self.gguf_writer.add_sliding_window_pattern([t == "sliding_attention" for t in h["layer_types"]])

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # DFlash defaults to NEOX (rotate_half) rope, matching transformers HF layout for Q/K, QK-norms
        # no permutation needed.
        yield (self.map_tensor_name(name), data_torch)
