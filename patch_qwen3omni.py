#!/usr/bin/env python3
"""
Patch vLLM in-place to fix Qwen3-Omni (Qwen3OmniMoeForConditionalGeneration)
compatibility.

Fix 1 – registry.py
    Register Qwen3OmniMoeForConditionalGeneration in vLLM's architecture map.

Fix 2 – transformers.py (runtime, injected before logger = init_logger)
    Inject fallback ProcessorMixin._get_num_multimodal_tokens.

Fix 3 – transformers.py (runtime, same injection block)
    Register with AutoModel + patch get/set_input_embeddings.

Fix 4 – transformers.py (source text edit of hf_to_vllm_mapper)
    Prepend thinker.lm_head→lm_head (specific) then thinker/talker/code2wav→model.*
    prefix rules so AutoWeightsLoader resolves Qwen3-Omni checkpoint keys.

Fix 5 – default_loader.py (source text edit)
    Before the "weights not initialized" check, tie vLLM's top-level
    lm_head.weight to model.thinker.model.embed_tokens.weight.
    Qwen3-Omni uses weight tying so lm_head is not a standalone checkpoint key.

All patches are idempotent (sentinel comments prevent double-application).
"""
import pathlib
import re

VLLM_SITE = "/usr/local/lib/python3.12/dist-packages/vllm"

# ── Fix 1: registry.py ───────────────────────────────────────────────────────
REGISTRY_TARGET = pathlib.Path(
    f"{VLLM_SITE}/model_executor/models/registry.py"
)
REGISTRY_SENTINEL = "# __PATCH_QWEN3OMNI_REGISTRY__"
REGISTRY_OLD = (
    '    "Emu3ForConditionalGeneration": ("transformers", "TransformersForMultimodalLM"),  # noqa: E501\n'
    "}"
)
REGISTRY_NEW = (
    '    "Emu3ForConditionalGeneration": ("transformers", "TransformersForMultimodalLM"),  # noqa: E501\n'
    '    # __PATCH_QWEN3OMNI_REGISTRY__ Qwen3-Omni compatibility\n'
    '    "Qwen3OmniMoeForConditionalGeneration": ("transformers", "TransformersForMultimodalLM"),  # noqa: E501\n'
    "}"
)

# ── Fix 2 + Fix 3: transformers.py (injected before logger line) ─────────────
TRANSFORMERS_TARGET = pathlib.Path(
    f"{VLLM_SITE}/model_executor/models/transformers.py"
)
TRANSFORMERS_SENTINEL = "# __PATCH_QWEN3OMNI_TRANSFORMERS__"
TRANSFORMERS_PATCH = '''
# __PATCH_QWEN3OMNI_TRANSFORMERS__
# ── Injected at container start-up for Qwen3-Omni / Qwen3OmniMoeProcessor ──

def _qwen3omni_compat_patch() -> None:
    # Fix 2: ProcessorMixin._get_num_multimodal_tokens
    try:
        from transformers import ProcessorMixin as _PM
    except ImportError:
        _PM = None
    if _PM is not None and not hasattr(_PM, "_get_num_multimodal_tokens"):
        def _get_num_multimodal_tokens(
            self, images=None, image_sizes=None,
            videos=None, audios=None, **kwargs,
        ):
            result = {}
            cnt = len(images) if images is not None else (
                  len(image_sizes) if image_sizes is not None else None)
            if cnt is not None:
                # Calculate real patch count using Qwen3-Omni / Qwen2VL smart_resize logic.
                # patch_size=16, merge_size=2, factor=32, min_pixels=3136, max_pixels=12845056
                import math
                _PATCH = 16
                _FACTOR = 32   # patch_size * merge_size
                _MERGE = 2     # spatial_merge_size
                _MIN_PIX = 3136
                _MAX_PIX = 12845056
                num_tokens_list = []
                num_patches_list = []
                for size in (image_sizes if image_sizes is not None else [(224, 224)] * cnt):
                    h, w = size
                    # smart_resize: round to nearest factor, then clamp to min/max pixels
                    h_bar = round(h / _FACTOR) * _FACTOR
                    w_bar = round(w / _FACTOR) * _FACTOR
                    h_bar = max(h_bar, _FACTOR)
                    w_bar = max(w_bar, _FACTOR)
                    if h_bar * w_bar > _MAX_PIX:
                        beta = math.sqrt((h * w) / _MAX_PIX)
                        h_bar = max(_FACTOR, math.floor(h / beta / _FACTOR) * _FACTOR)
                        w_bar = max(_FACTOR, math.floor(w / beta / _FACTOR) * _FACTOR)
                    elif h_bar * w_bar < _MIN_PIX:
                        beta = math.sqrt(_MIN_PIX / (h * w))
                        h_bar = math.ceil(h * beta / _FACTOR) * _FACTOR
                        w_bar = math.ceil(w * beta / _FACTOR) * _FACTOR
                    # Number of raw patch tokens = (h_bar // patch_size) * (w_bar // patch_size)
                    n_raw_patches = (h_bar // _PATCH) * (w_bar // _PATCH)
                    # After spatial merger (merge_size=2), tokens = n_raw_patches / merge_size^2
                    n_tokens = n_raw_patches // (_MERGE * _MERGE)
                    num_tokens_list.append(n_tokens)
                    num_patches_list.append(n_raw_patches)
                result["num_image_tokens"] = num_tokens_list
                result["num_image_patches"] = num_patches_list
            if videos is not None:
                result["num_video_tokens"] = [1280] * max(len(videos), 1)
            if audios is not None:
                result["num_audio_tokens"] = [128] * max(len(audios), 1)
            return result
        _PM._get_num_multimodal_tokens = _get_num_multimodal_tokens
        print("[patch_qwen3omni] Fix2: Injected ProcessorMixin._get_num_multimodal_tokens.", flush=True)

    # Fix 3a: Register Qwen3OmniMoe with AutoModel
    try:
        from transformers import AutoModel, Qwen3OmniMoeConfig, Qwen3OmniMoeForConditionalGeneration
        AutoModel.register(Qwen3OmniMoeConfig, Qwen3OmniMoeForConditionalGeneration, exist_ok=True)
        print("[patch_qwen3omni] Fix3a: Registered Qwen3OmniMoeForConditionalGeneration with AutoModel.", flush=True)
    except Exception as _e:
        print(f"[patch_qwen3omni] Fix3a warning: {_e}", flush=True)

    # Fix 3b: get/set_input_embeddings → thinker.model.embed_tokens
    try:
        from transformers import Qwen3OmniMoeForConditionalGeneration as _Q3
        if not hasattr(_Q3, "_qwen3omni_embed_patched"):
            _Q3.get_input_embeddings = lambda self: self.thinker.model.embed_tokens
            _Q3.set_input_embeddings = lambda self, v: setattr(self.thinker.model, "embed_tokens", v)
            _Q3._qwen3omni_embed_patched = True
            print("[patch_qwen3omni] Fix3b: Patched get/set_input_embeddings → thinker.model.embed_tokens.", flush=True)
    except Exception as _e:
        print(f"[patch_qwen3omni] Fix3b warning: {_e}", flush=True)

    # Fix 8: MultiModalFieldConfig.flat_from_sizes — handle None size_per_item gracefully.
    # Qwen3-Omni processor doesn't return num_image_patches, so sizes tensor is None.
    try:
        from vllm.multimodal.inputs import MultiModalFieldConfig as _MMFC
        if not getattr(_MMFC, "_qwen3omni_flat_patched", False):
            _old_flat = _MMFC.__dict__["flat_from_sizes"].__func__ if isinstance(
                _MMFC.__dict__.get("flat_from_sizes"), staticmethod) else _MMFC.flat_from_sizes
            def _new_flat(modality, sizes):
                if sizes is None:
                    from vllm.multimodal.inputs import MultiModalFieldConfig as _mf
                    return _mf.batched(modality)
                return _old_flat(modality, sizes)
            _MMFC.flat_from_sizes = staticmethod(_new_flat)
            _MMFC._qwen3omni_flat_patched = True
            print("[patch_qwen3omni] Fix8: Patched MultiModalFieldConfig.flat_from_sizes for None sizes.", flush=True)
    except Exception as _e:
        print(f"[patch_qwen3omni] Fix8 warning: {_e}", flush=True)

    # Fix 9: Qwen3OmniMoeForConditionalGeneration.get_image_features
    # vLLM calls model.get_image_features(**mm_kwargs) during profiling.
    # Qwen3-Omni encodes images via thinker.visual (Qwen2VisionTransformerPretrainedModel).
    try:
        from transformers import Qwen3OmniMoeForConditionalGeneration as _Q3M
        if not hasattr(_Q3M, "get_image_features"):
            def _get_image_features(self, pixel_values=None, image_grid_thw=None, **kwargs):
                if pixel_values is None:
                    return None
                result = self.thinker.visual(pixel_values, grid_thw=image_grid_thw)
                # visual() returns (hidden_states, deepstack_feature_lists)
                # hidden_states is shape (total_merged_tokens, hidden_dim) after merger
                if isinstance(result, tuple):
                    hidden_states = result[0]
                else:
                    hidden_states = result
                # Split into per-image tensors based on grid_thw (T, H, W) in raw patches.
                # After merger (merge_size=2^2=4), each image has T*H*W/4 merged tokens.
                if image_grid_thw is not None and len(image_grid_thw) > 1:
                    # Multiple images: split by merged token count per image
                    _MERGE_SQ = 4  # merge_size^2 = 2*2
                    tokens_per_image = [
                        int(t * h * w // _MERGE_SQ)
                        for t, h, w in image_grid_thw.tolist()
                    ]
                    return list(hidden_states.split(tokens_per_image, dim=0))
                # Single image: return as a single-element list to avoid split issues
                return [hidden_states]
            _Q3M.get_image_features = _get_image_features
            print("[patch_qwen3omni] Fix9: Added Qwen3OmniMoeForConditionalGeneration.get_image_features.", flush=True)
    except Exception as _e:
        print(f"[patch_qwen3omni] Fix9 warning: {_e}", flush=True)

    # Fix 10: get_max_image_size — Qwen3-Omni uses 28px patches; 10000x10000
    # dummy images cause cuDNN to fail with conv3d "unable to find engine".
    # Cap to a safe profiling size (1008px = 36 patches × 28px each side).
    # (NOTE: can't import MultiModalProcessingInfo at top-of-file time due to
    #  circular import; this fix is a source-text edit instead, applied later.)
    pass  # see IMGSIZE_SENTINEL block below

    # Fix 11: Qwen3OmniMoeVisionPatchEmbed.forward — GB10/Blackwell cuDNN does NOT support
    # conv3d with float16/bfloat16; only float32 works. Cast inputs/weights to float32 for
    # the conv3d call, then cast the result back to the original dtype.
    try:
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            Qwen3OmniMoeVisionPatchEmbed as _QPE,
        )
        if not getattr(_QPE, "_qwen3omni_patchembed_fp32_patched", False):
            import torch as _torch
            def _patchembed_forward(self, hidden_states: _torch.Tensor) -> _torch.Tensor:
                orig_dtype = hidden_states.dtype
                # Always run conv3d in float32 (GB10 doesn't support fp16/bf16 conv3d)
                hidden_states = hidden_states.view(
                    -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
                )
                proj_weight_f32 = self.proj.weight.float()
                proj_bias_f32 = self.proj.bias.float() if self.proj.bias is not None else None
                out = _torch.nn.functional.conv3d(
                    hidden_states.float(),
                    proj_weight_f32,
                    proj_bias_f32,
                    stride=(self.temporal_patch_size, self.patch_size, self.patch_size),
                ).to(orig_dtype)
                return out.view(-1, self.embed_dim)
            _QPE.forward = _patchembed_forward
            _QPE._qwen3omni_patchembed_fp32_patched = True
            print("[patch_qwen3omni] Fix11: Patched Qwen3OmniMoeVisionPatchEmbed.forward for float32 conv3d (GB10 compat).", flush=True)
    except Exception as _e:
        print(f"[patch_qwen3omni] Fix11 warning: {_e}", flush=True)

    # Fix 12: Qwen3OmniMoeForConditionalGeneration.forward
    # vLLM's TransformersBase.forward calls:
    #   self.model(...)[0][0, ...]
    # expecting [0] to be last_hidden_state (the base model output), not loss.
    # Qwen3OmniMoeForConditionalGeneration has no forward method, so we add one
    # that calls self.thinker.model (the backbone) directly and returns its output.
    # attention_instances is a vLLM-specific kwarg passed via **kwargs to attention layers.
    try:
        from transformers import Qwen3OmniMoeForConditionalGeneration as _Q3FCG
        if not getattr(_Q3FCG, "_qwen3omni_forward_patched", False):
            import torch as _dbg_t
            _dbg_call_count = [0]
            def _forward(self, input_ids=None, attention_mask=None, position_ids=None,
                         inputs_embeds=None, use_cache=None, return_dict=None,
                         output_attentions=None, output_hidden_states=None,
                         output_router_logits=None, cache_position=None,
                         **kwargs):
                _dbg_call_count[0] += 1
                _dbg_n = _dbg_call_count[0]
                _dbg = _dbg_n <= 4  # print for first 4 calls
                if _dbg:
                    print(f"[D12] call #{_dbg_n} input_ids={input_ids.shape if input_ids is not None else None} inputs_embeds={inputs_embeds.shape if inputs_embeds is not None else None} pos_ids={position_ids.shape if position_ids is not None else None}", flush=True)
                    if inputs_embeds is not None:
                        _ie = inputs_embeds
                        print(f"[D12] inputs_embeds dtype={_ie.dtype} norm={float(_ie.float().norm()):.4f} hasNaN={bool(_ie.isnan().any())} hasInf={bool(_ie.isinf().any())} min={float(_ie.float().min()):.4f} max={float(_ie.float().max()):.4f}", flush=True)
                    if position_ids is not None:
                        print(f"[D12] position_ids[:,:3]={position_ids.reshape(position_ids.shape[0],-1)[:,:3].tolist() if position_ids.ndim >= 2 else position_ids[:3].tolist()}", flush=True)
                    # Check embed_tokens weight
                    _emb_w = self.thinker.model.embed_tokens.weight
                    print(f"[D12] embed_tokens.weight shape={_emb_w.shape} norm={float(_emb_w.float().norm()):.4f} hasNaN={bool(_emb_w.isnan().any())}", flush=True)
                # If inputs_embeds not provided but input_ids is, look up embeddings
                if inputs_embeds is None and input_ids is not None:
                    inputs_embeds = self.thinker.get_input_embeddings()(input_ids)
                    input_ids = None
                # Call the backbone (Qwen3OmniMoeThinkerModel) directly, passing all kwargs
                # including vLLM's attention_instances through to attention layers
                result = self.thinker.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache if use_cache is not None else False,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states,
                    output_router_logits=output_router_logits,
                    cache_position=cache_position,
                    **kwargs,
                )
                if _dbg:
                    _hs = result[0] if isinstance(result, (list, tuple)) else result.last_hidden_state
                    print(f"[D12] output hidden_states shape={_hs.shape} dtype={_hs.dtype} norm={float(_hs.float().norm()):.4f} hasNaN={bool(_hs.isnan().any())} hasInf={bool(_hs.isinf().any())} min={float(_hs.float().min()):.4f} max={float(_hs.float().max()):.4f}", flush=True)
                    # Check lm_head weight is same as embed_tokens weight
                    try:
                        _lm_w = self.thinker.lm_head.weight
                        _is_same = _lm_w.data_ptr() == _emb_w.data_ptr()
                        print(f"[D12] thinker.lm_head.weight norm={float(_lm_w.float().norm()):.4f} is_same_as_embed={_is_same}", flush=True)
                    except Exception as _ex:
                        print(f"[D12] thinker.lm_head check: {_ex}", flush=True)
                    # Also double-check top-level vLLM lm_head won't be called here, but check anyway
                return result
            _Q3FCG.forward = _forward
            _Q3FCG._qwen3omni_forward_patched = True
            print("[patch_qwen3omni] Fix12: Added Qwen3OmniMoeForConditionalGeneration.forward → thinker.model.", flush=True)
    except Exception as _e:
        print(f"[patch_qwen3omni] Fix12 warning: {_e}", flush=True)

    # Fix 13: Qwen3OmniMoeThinkerTextSparseMoeBlock.forward — disable torch.compile.
    # The original uses nonzero()/torch.where() with data-dependent sizes that are
    # fundamentally incompatible with torch.dynamo tracing. Mark the entire MoE block
    # as non-compileable so torch.dynamo falls back to eager for these layers.
    try:
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            Qwen3OmniMoeThinkerTextSparseMoeBlock as _SparseMoe,
        )
        import torch as _t
        import torch._dynamo as _dynamo
        if not getattr(_SparseMoe, "_qwen3omni_moe_patched", False):
            _orig_moe_forward = _SparseMoe.forward
            # Wrap with dynamo.disable so torch.compile falls back to eager for this layer
            @_dynamo.disable(recursive=False)
            def _moe_forward_disabled(self, hidden_states):
                return _orig_moe_forward(self, hidden_states)
            _SparseMoe.forward = _moe_forward_disabled
            _SparseMoe._qwen3omni_moe_patched = True
            print("[patch_qwen3omni] Fix13: Disabled torch.compile on Qwen3OmniMoeThinkerTextSparseMoeBlock.forward (eager fallback).", flush=True)
    except Exception as _e:
        print(f"[patch_qwen3omni] Fix13 warning: {_e}", flush=True)

    # Fix 14: Qwen3OmniMoeThinkerConfig attribute aliases.
    # vLLM's mrope.py accesses thinker_config.audio_token_index, image_token_index,
    # video_token_index — but the correct attributes are audio_token_id, image_token_id,
    # video_token_id. Add property aliases to avoid AttributeError.
    try:
        from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
            Qwen3OmniMoeThinkerConfig as _ThinkerCfg,
        )
        if not getattr(_ThinkerCfg, "_qwen3omni_alias_patched", False):
            # Add aliases as properties pointing to the correct attribute names
            _ThinkerCfg.audio_token_index = property(lambda self: self.audio_token_id)
            _ThinkerCfg.image_token_index = property(lambda self: self.image_token_id)
            _ThinkerCfg.video_token_index = property(lambda self: self.video_token_id)
            _ThinkerCfg._qwen3omni_alias_patched = True
            print("[patch_qwen3omni] Fix14: Added audio/image/video_token_index aliases to Qwen3OmniMoeThinkerConfig.", flush=True)
    except Exception as _e:
        print(f"[patch_qwen3omni] Fix14 warning: {_e}", flush=True)

    # Fix 6: Qwen3OmniMoeProcessor.__call__ — handle return_mm_token_type_ids.    # vLLM passes return_mm_token_type_ids=True expecting an mm_token_type_ids tensor back.
    # Qwen3OmniMoeProcessor ignores this flag and blindly forwards it to the tokenizer
    # → TypeError. We intercept __call__, strip the flag, run normally, then compute
    # and inject mm_token_type_ids from the resulting input_ids.
    try:
        from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import (
            Qwen3OmniMoeProcessor as _QOMNI,
        )
        if not hasattr(_QOMNI, "_qwen3omni_call_patched"):
            import torch as _torch
            _orig_call = _QOMNI.__call__
            def _patched_call(self, *args, **kwargs):
                _return_mm = kwargs.pop("return_mm_token_type_ids", False)
                result = _orig_call(self, *args, **kwargs)
                if _return_mm and "mm_token_type_ids" not in result:
                    # Compute mm_token_type_ids: 1 where input is a multimodal placeholder
                    ids = result.get("input_ids", None)
                    if ids is not None:
                        mm_tok_ids = set()
                        # Try image_token / audio_token string attrs → convert to IDs
                        tok = self.tokenizer
                        for attr in ("image_token", "audio_token", "video_token"):
                            tok_str = getattr(self, attr, None)
                            if tok_str:
                                tid = tok.convert_tokens_to_ids(tok_str)
                                unk = getattr(tok, "unk_token_id", None)
                                if tid != unk and tid is not None:
                                    mm_tok_ids.add(int(tid))
                        if isinstance(ids, _torch.Tensor):
                            mask = _torch.zeros_like(ids, dtype=_torch.long)
                            for tid in mm_tok_ids:
                                mask = mask | (ids == tid).long()
                        else:
                            import numpy as _np
                            _ids = _np.array(ids)
                            mask = _np.zeros_like(_ids, dtype=_np.int64)
                            for tid in mm_tok_ids:
                                mask |= (_ids == tid).astype(_np.int64)
                            mask = _torch.tensor(mask, dtype=_torch.long)
                        result["mm_token_type_ids"] = mask
                return result
            _QOMNI.__call__ = _patched_call
            _QOMNI._qwen3omni_call_patched = True
            # Also add image_token_id property (vLLM calls hf_processor.image_token_id)
            if not hasattr(_QOMNI, "image_token_id"):
                @property
                def _image_token_id_prop(self):
                    return self.tokenizer.convert_tokens_to_ids(self.image_token)
                _QOMNI.image_token_id = _image_token_id_prop
            print("[patch_qwen3omni] Fix6: Patched Qwen3OmniMoeProcessor.__call__ to compute mm_token_type_ids.", flush=True)
    except Exception as _e:
        print(f"[patch_qwen3omni] Fix6 warning: {_e}", flush=True)

    # Fix 18: Extend TransformersForMultimodalLM to support audio/video for Qwen3-Omni.
    # The generic TransformersForMultimodalLM only supports "image" modality.
    # Qwen3-Omni also has audio (input_features/feature_attention_mask) and video.
    # We patch 5 methods:
    #   (a) Qwen3OmniMoeProcessor.__call__ — adapt audio/video kwarg aliases by signature
    #   (b) MultiModalProcessingInfo.get_supported_mm_limits — add audio/video
    #   (c) MultiModalProcessingInfo.get_mm_max_tokens_per_item — add audio/video
    #   (d) MultiModalDummyInputsBuilder.get_dummy_text / get_dummy_mm_data — add audio
    #   (e) MultiModalProcessor._get_mm_fields_config — map audio/video fields correctly
    #   (f) TransformersModel.get_input_embeddings — handle audio/video tokens
    try:
        # (a) Adapt audios/audio and videos/video kwargs to match processor signature
        from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import (
            Qwen3OmniMoeProcessor as _QOMNI18,
        )
        if not hasattr(_QOMNI18, "_qwen3omni_fix18a_patched"):
            _orig18_call = _QOMNI18.__call__
            def _fix18a_call(self, *args, **kwargs):
                # vLLM provides audios/videos. HF qwen3-omni expects audio/videos.
                # Keep videos untouched; normalize only incompatible aliases.
                if "audios" in kwargs and "audio" not in kwargs:
                    kwargs["audio"] = kwargs.pop("audios")
                if "video" in kwargs and "videos" not in kwargs:
                    kwargs["videos"] = kwargs.pop("video")
                return _orig18_call(self, *args, **kwargs)
            _QOMNI18.__call__ = _fix18a_call
            _QOMNI18._qwen3omni_fix18a_patched = True
            print("[patch_qwen3omni] Fix18a: Patched Qwen3OmniMoeProcessor to accept audios/videos kwargs.", flush=True)
    except Exception as _e:
        print(f"[patch_qwen3omni] Fix18a warning: {_e}", flush=True)

    try:
        # (b)/(c) Extend MultiModalProcessingInfo with audio/video limits and token counts
        from vllm.model_executor.models.transformers import MultiModalProcessingInfo as _MMPI
        if not getattr(_MMPI, "_qwen3omni_fix18b_patched", False):
            _orig_get_limits = _MMPI.get_supported_mm_limits
            def _new_get_limits(self):
                result = {"image": None}
                # If this is Qwen3-Omni, also add audio and video
                try:
                    cfg = self.get_hf_config()
                    if "Qwen3OmniMoe" in type(cfg).__name__:
                        result["audio"] = None
                        result["video"] = None
                except Exception:
                    pass
                return result
            _MMPI.get_supported_mm_limits = _new_get_limits

            _orig_get_max_tokens = _MMPI.get_mm_max_tokens_per_item
            def _new_get_max_tokens(self, seq_len, mm_counts):
                result = {"image": self.get_max_image_tokens()}
                try:
                    cfg = self.get_hf_config()
                    if "Qwen3OmniMoe" in type(cfg).__name__:
                        # Qwen3-Omni audio encoder: 80 mel → 128 frames (~38 tokens per sec at 16kHz)
                        # For 30s max audio, use 1500 frames as max
                        result["audio"] = 1500
                        result["video"] = 1280   # same as image fallback
                except Exception:
                    pass
                return result
            _MMPI.get_mm_max_tokens_per_item = _new_get_max_tokens
            _MMPI._qwen3omni_fix18b_patched = True
            print("[patch_qwen3omni] Fix18b: Extended MultiModalProcessingInfo with audio/video support.", flush=True)
    except Exception as _e:
        print(f"[patch_qwen3omni] Fix18b warning: {_e}", flush=True)

    try:
        # (d) Extend MultiModalDummyInputsBuilder to include audio dummy data
        from vllm.model_executor.models.transformers import (
            MultiModalDummyInputsBuilder as _MMDIB,
        )
        if not getattr(_MMDIB, "_qwen3omni_fix18d_patched", False):
            _orig_dummy_text = _MMDIB.get_dummy_text
            def _new_dummy_text(self, mm_counts):
                text = _orig_dummy_text(self, mm_counts)
                num_audios = mm_counts.get("audio", 0)
                if num_audios:
                    try:
                        proc = self.info.get_hf_processor()
                        audio_tok = getattr(proc, "audio_token", "<|audio_pad|>")
                        text = audio_tok * num_audios + text
                    except Exception:
                        pass
                return text
            _MMDIB.get_dummy_text = _new_dummy_text

            _orig_dummy_data = _MMDIB.get_dummy_mm_data
            import numpy as _np_fix18
            def _new_dummy_data(self, seq_len, mm_counts):
                result = _orig_dummy_data(self, seq_len, mm_counts)
                num_audios = mm_counts.get("audio", 0)
                if num_audios:
                    # Create 3 seconds of silent audio at 16kHz
                    result["audio"] = [
                        _np_fix18.zeros(3 * 16000, dtype=_np_fix18.float32)
                        for _ in range(num_audios)
                    ]
                return result
            _MMDIB.get_dummy_mm_data = _new_dummy_data
            _MMDIB._qwen3omni_fix18d_patched = True
            print("[patch_qwen3omni] Fix18d: Extended MultiModalDummyInputsBuilder with audio dummy data.", flush=True)
    except Exception as _e:
        print(f"[patch_qwen3omni] Fix18d warning: {_e}", flush=True)

    try:
        # (e) Fix _get_mm_fields_config to map audio fields to "audio" modality
        from vllm.model_executor.models.transformers import MultiModalProcessor as _MMP
        import torch as _t18
        from vllm.multimodal.inputs import MultiModalFieldConfig as _MMFC18
        if not getattr(_MMP, "_qwen3omni_fix18e_patched", False):
            _orig_fields_cfg = _MMP._get_mm_fields_config
            def _new_fields_cfg(self, hf_inputs, hf_processor_mm_kwargs, num_image_patches=None):
                # Pop audio-specific fields before passing to base method
                input_features = hf_inputs.pop("input_features", None)
                feat_attn_mask = hf_inputs.pop("feature_attention_mask", None)
                hf_inputs.pop("attention_mask", None)

                # Build base mm_fields from remaining hf_inputs (image fields)
                if num_image_patches is not None:
                    mm_fields = {
                        key: _MMFC18.flat_from_sizes("image", num_image_patches)
                        for key in hf_inputs
                    }
                    mm_fields["image_embeds"] = _MMFC18.flat_from_sizes("image", num_image_patches)
                    mm_fields["num_image_patches"] = _MMFC18.batched("image")
                else:
                    mm_fields = {}

                # Add audio-specific fields
                if input_features is not None:
                    hf_inputs["input_features"] = input_features
                    # Each audio is a (128, T) mel spec tensor — batch by audio
                    mm_fields["input_features"] = _MMFC18.batched("audio")
                if feat_attn_mask is not None:
                    hf_inputs["feature_attention_mask"] = feat_attn_mask
                    mm_fields["feature_attention_mask"] = _MMFC18.batched("audio")
                    # Fix18-P11: Compute audio_feature_lengths for mrope position calc
                    _afl = feat_attn_mask.sum(-1)  # shape: (N_audio,)
                    hf_inputs["audio_feature_lengths"] = _afl
                    mm_fields["audio_feature_lengths"] = _MMFC18.batched("audio")

                return mm_fields
            _MMP._get_mm_fields_config = _new_fields_cfg
            _MMP._qwen3omni_fix18e_patched = True
            print("[patch_qwen3omni] Fix18e: Patched MultiModalProcessor._get_mm_fields_config for audio (with audio_feature_lengths).", flush=True)
    except Exception as _e:
        print(f"[patch_qwen3omni] Fix18e warning: {_e}", flush=True)

    try:
        # (f) Extend get_input_embeddings to handle audio/video tokens in addition to image
        from vllm.model_executor.models.transformers import TransformersModel as _TM
        import torch as _t18f
        if not getattr(_TM, "_qwen3omni_fix18f_patched", False):
            _orig_get_embeds = _TM.get_input_embeddings
            def _new_get_input_embeddings(self, input_ids, multimodal_embeddings=None):
                inputs_embeds = self.model.get_input_embeddings()(input_ids)
                if multimodal_embeddings is not None and len(multimodal_embeddings) != 0:
                    # Use image_token_id if available, else fall back to looking at mm placeholders
                    try:
                        img_id = self.config.image_token_id     # 151655
                        aud_id = getattr(self.config, "audio_token_id", 151675)
                        vid_id = getattr(self.config, "video_token_id", 151656)
                        # Build combined mask for all multimodal token positions
                        mask = (
                            (input_ids == img_id) |
                            (input_ids == aud_id) |
                            (input_ids == vid_id)
                        )
                    except AttributeError:
                        mask = _t18f.zeros_like(input_ids, dtype=_t18f.bool)
                    mask = mask.unsqueeze(-1).expand_as(inputs_embeds)
                    mm_flat = _t18f.cat(list(multimodal_embeddings))
                    inputs_embeds = inputs_embeds.masked_scatter(mask, mm_flat)
                return inputs_embeds
            _TM.get_input_embeddings = _new_get_input_embeddings
            _TM._qwen3omni_fix18f_patched = True
            print("[patch_qwen3omni] Fix18f: Patched TransformersModel.get_input_embeddings for audio/video tokens.", flush=True)
    except Exception as _e:
        print(f"[patch_qwen3omni] Fix18f warning: {_e}", flush=True)


_qwen3omni_compat_patch()
del _qwen3omni_compat_patch
# ─────────────────────────────────────────────────────────────────────────────
'''

# ── Fix 4: hf_to_vllm_mapper source-text edit ────────────────────────────────
# thinker.lm_head MUST come before the general thinker→model.thinker rule
# (WeightsMapper uses first-match, not longest-prefix).
# thinker.lm_head.weight is NOT in the checkpoint (weight-tied to embed_tokens).
# Mapping it to top-level lm_head ensures vLLM's ParallelLMHead gets the weight.
MAPPER_SENTINEL = "# __PATCH_QWEN3OMNI_MAPPER__"
MAPPER_ANCHOR   = '        "language_model.model": "model.language_model",'
MAPPER_INSERT   = (
    '        # __PATCH_QWEN3OMNI_MAPPER__ Qwen3-Omni checkpoint prefixes\n'
    '        "thinker.lm_head": "lm_head",\n'  # Fix15: specific before generic; loads ckpt lm_head → vLLM ParallelLMHead
    '        "thinker": "model.thinker",\n'
    '        "talker": "model.talker",\n'
    '        "code2wav": "model.code2wav",\n'
)

# ── Fix 10: transformers.py – cap get_max_image_size for Qwen3-Omni ───────────
# The hardcoded 10000x10000 profiling dummy image causes cuDNN conv3d to fail.
# Qwen3-Omni uses 28px patches → 1008px (36 patches) is a safe profiling cap.
IMGSIZE_SENTINEL = "# __PATCH_QWEN3OMNI_IMGSIZE__"
IMGSIZE_ANCHOR   = (
    "    def get_max_image_size(self):\n"
    "        return 10_000, 10_000  # hardcode for arbitrary very large size"
)
IMGSIZE_REPLACE  = (
    "    def get_max_image_size(self):\n"
    "        # __PATCH_QWEN3OMNI_IMGSIZE__ cap for Qwen3-Omni 28px-patch visual encoder\n"
    "        return 1008, 1008"
)

# ── Fix 5: default_loader.py – tie lm_head before the "not initialized" check ─
LOADER_TARGET   = pathlib.Path(
    f"{VLLM_SITE}/model_executor/model_loader/default_loader.py"
)
LOADER_SENTINEL = "# __PATCH_QWEN3OMNI_LOADER__"
LOADER_ANCHOR   = "            weights_not_loaded = weights_to_load - loaded_weights\n            if weights_not_loaded:"
LOADER_INSERT   = (
    "            weights_not_loaded = weights_to_load - loaded_weights\n"
    "            # __PATCH_QWEN3OMNI_LOADER__: Fix5/Fix15 – lm_head handling for Qwen3-Omni\n"
    "            # Fix15: thinker.lm_head.weight is mapped via MAPPER_INSERT to outer lm_head.weight\n"
    "            # so vLLM's ParallelLMHead gets the real checkpoint lm_head weights automatically.\n"
    "            # Fix5 now only ties the HF inner thinker.lm_head (for weights_not_loaded check).\n"
    "            try:\n"
    "                _emb = model.model.thinker.model.embed_tokens.weight\n"
    "                # Tie thinker's own HF lm_head to embed_tokens (satisfies weights_not_loaded check)\n"
    "                # NOTE: This does NOT affect vLLM's outer lm_head, which has real weights from ckpt.\n"
    "                try:\n"
    "                    model.model.thinker.lm_head.weight = _emb\n"
    "                    loaded_weights.add(\"model.thinker.lm_head.weight\")\n"
    "                except AttributeError:\n"
    "                    pass\n"
    "                # Print diagnostic norms\n"
    "                try:\n"
    "                    _lm_norm = float(model.lm_head.weight.float().norm())\n"
    "                    _emb_norm = float(_emb.float().norm())\n"
    "                    print(f\"[patch_qwen3omni] Fix5/Fix15: emb_norm={_emb_norm:.4f} lm_head_norm={_lm_norm:.4f}\", flush=True)\n"
    "                except Exception:\n"
    "                    pass\n"
    "            except AttributeError:\n"
    "                pass\n"
    "            weights_not_loaded = weights_to_load - loaded_weights\n"
    "            if weights_not_loaded:"
)

# ── Fix 7: transformers.py – reconcile split_sizes with actual mm_positions count ─
# vLLM's _get_num_multimodal_tokens returns a hint (e.g. 1280), but the actual
# number of multimodal tokens produced by the processor may differ (e.g. 12321 for
# a 10000×10000 profiling dummy image). Reconcile before torch.split() to avoid:
#   RuntimeError: split_with_sizes expects split_sizes to sum to N but got [1280]
SPLIT_SENTINEL = "# __PATCH_QWEN3OMNI_SPLIT__"
SPLIT_ANCHOR = (
    '        split_sizes = mm_tokens_per_modality["num_image_tokens"]\n'
    '        if split_sizes:\n'
    '            chunked_mm_positions = torch.split(mm_positions, split_sizes)'
)
SPLIT_REPLACEMENT = (
    '        split_sizes_hint = mm_tokens_per_modality.get("num_image_tokens", [])\n'
    '        if split_sizes_hint:\n'
    '            # __PATCH_QWEN3OMNI_SPLIT__: reconcile hint vs actual mm_positions count\n'
    '            _actual_n = mm_positions.numel()\n'
    '            _hint_sum = sum(split_sizes_hint)\n'
    '            if _hint_sum == _actual_n or _actual_n == 0:\n'
    '                split_sizes = split_sizes_hint\n'
    '            else:\n'
    '                _n = len(split_sizes_hint)\n'
    '                _base, _rem = divmod(_actual_n, _n)\n'
    '                split_sizes = [_base + (1 if i < _rem else 0) for i in range(_n)]\n'
    '            chunked_mm_positions = torch.split(mm_positions, split_sizes)'
)


# ── Fix 16: mrope.py – image_grid_thw shape fix ──────────────────────────────
# When processor returns image_grid_thw of shape (1,3) per image, the list-build
# in _init_mrope_positions appends t.tolist()=[[T,H,W]], making the full list
# [[[T,H,W]]]. torch.tensor([[[T,H,W]]]) → shape (1,1,3).
# Then image_grid_thw[:,1] fails: "index 1 OOB for dim 1 with size 1".
# Fix: reshape to (-1,3) after tensor conversion in _omni_get_input_positions_tensor.
MROPE_TARGET    = pathlib.Path(
    f"{VLLM_SITE}/model_executor/layers/rotary_embedding/mrope.py"
)
MROPE_SENTINEL  = "# __PATCH_QWEN3OMNI_MROPE__"
MROPE_ANCHOR    = (
    "        if isinstance(image_grid_thw, list):\n"
    "            image_grid_thw = torch.tensor(image_grid_thw)\n"
    "        if isinstance(video_grid_thw, list):\n"
    "            video_grid_thw = torch.tensor(video_grid_thw)\n"
)
MROPE_INSERT    = (
    "        if isinstance(image_grid_thw, list):\n"
    "            image_grid_thw = torch.tensor(image_grid_thw)\n"
    "        if isinstance(video_grid_thw, list):\n"
    "            video_grid_thw = torch.tensor(video_grid_thw)\n"
    "        # __PATCH_QWEN3OMNI_MROPE__ Fix16: normalise to (N,3) if processor returned nested\n"
    "        if image_grid_thw.ndim > 2:\n"
    "            image_grid_thw = image_grid_thw.reshape(-1, 3)\n"
    "        if image_grid_thw.ndim == 1 and image_grid_thw.numel() == 3:\n"
    "            image_grid_thw = image_grid_thw.unsqueeze(0)\n"
    "        if video_grid_thw.ndim > 2:\n"
    "            video_grid_thw = video_grid_thw.reshape(-1, 3)\n"
    "        if video_grid_thw.ndim == 1 and video_grid_thw.numel() == 3:\n"
    "            video_grid_thw = video_grid_thw.unsqueeze(0)\n"
)


# ── Fix 17: transformers.py – add image/audio/video_token_id to Qwen3OmniMoeConfig ──
# vLLM's TransformersModel.get_input_embeddings() does:
#   mask = (input_ids == self.config.image_token_id)
# but Qwen3OmniMoeConfig has no image_token_id attribute (config.json omits it).
# The special token IDs come from the tokenizer vocabulary:
#   <|image_pad|> = 151655,  <|audio_pad|> = 151675,  <|video_pad|> = 151656
FIX17_SENTINEL = "# __PATCH_QWEN3OMNI_FIX17__"
FIX17_ANCHOR   = (
    '            print("[patch_qwen3omni] Fix14: Added audio/image/video_token_index'
    ' aliases to Qwen3OmniMoeThinkerConfig.", flush=True)\n'
    '    except Exception as _e:\n'
    '        print(f"[patch_qwen3omni] Fix14 warning: {_e}", flush=True)\n'
)
FIX17_INSERT   = (
    '            print("[patch_qwen3omni] Fix14: Added audio/image/video_token_index'
    ' aliases to Qwen3OmniMoeThinkerConfig.", flush=True)\n'
    '    except Exception as _e:\n'
    '        print(f"[patch_qwen3omni] Fix14 warning: {_e}", flush=True)\n'
    '\n'
    '    # __PATCH_QWEN3OMNI_FIX17__ Fix 17: Add image/audio/video_token_id to Qwen3OmniMoeConfig.\n'
    '    # vLLM TransformersModel.get_input_embeddings() accesses self.config.image_token_id\n'
    '    # but Qwen3OmniMoeConfig does not define it.  Hard-code the known token IDs.\n'
    '    #   <|image_pad|>=151655  <|audio_pad|>=151675  <|video_pad|>=151656\n'
    '    try:\n'
    '        from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (\n'
    '            Qwen3OmniMoeConfig as _OmniCfg,\n'
    '        )\n'
    '        if not getattr(_OmniCfg, "_qwen3omni_fix17_patched", False):\n'
    '            if not isinstance(getattr(_OmniCfg, "image_token_id", None), int):\n'
    '                _OmniCfg.image_token_id = 151655  # <|image_pad|>\n'
    '            if not isinstance(getattr(_OmniCfg, "audio_token_id", None), int):\n'
    '                _OmniCfg.audio_token_id = 151675  # <|audio_pad|>\n'
    '            if not isinstance(getattr(_OmniCfg, "video_token_id", None), int):\n'
    '                _OmniCfg.video_token_id = 151656  # <|video_pad|>\n'
    '            _OmniCfg._qwen3omni_fix17_patched = True\n'
    '            print("[patch_qwen3omni] Fix17: Added image/audio/video_token_id to Qwen3OmniMoeConfig.", flush=True)\n'
    '    except Exception as _e:\n'
    '        print(f"[patch_qwen3omni] Fix17 warning: {_e}", flush=True)\n'
)


def _patch_file(target, sentinel, description, apply_fn):
    if not target.exists():
        print(f"[patch_qwen3omni] WARNING: {target} not found — skipping.", flush=True)
        return
    content = target.read_text(encoding="utf-8")
    new_content = apply_fn(content)
    if new_content is None:
        print(f"[patch_qwen3omni] {description}: already up-to-date — skipping.", flush=True)
        return
    target.write_text(new_content, encoding="utf-8")
    print(f"[patch_qwen3omni] {description}: patched {target}.", flush=True)


def apply_registry_patch(content):
    if REGISTRY_SENTINEL in content:
        return None
    old = "".join(REGISTRY_OLD)
    if old not in content:
        return None
    return content.replace(old, "".join(REGISTRY_NEW), 1)


def apply_transformers_patch(content):
    if TRANSFORMERS_SENTINEL in content and "_qwen3omni_flat_patched" in content and "_qwen3omni_patchembed_fp32_patched" in content and "_qwen3omni_forward_patched" in content and "_qwen3omni_moe_patched" in content and "_qwen3omni_alias_patched" in content:
        return None
    if TRANSFORMERS_SENTINEL in content:
        content = re.sub(
            r"\n# __PATCH_QWEN3OMNI_TRANSFORMERS__\n.*?del _qwen3omni_compat_patch\n# \u2500+\n",
            "\n", content, flags=re.DOTALL,
        )
    marker = "logger = init_logger(__name__)"
    if marker not in content:
        return TRANSFORMERS_PATCH + content
    return content.replace(marker, TRANSFORMERS_PATCH + "\n" + marker, 1)


def apply_mapper_patch(content):
    if MAPPER_SENTINEL in content:
        return None
    if MAPPER_ANCHOR not in content:
        print("[patch_qwen3omni] WARNING: mapper anchor not found — Fix4 skipped.", flush=True)
        return None
    return content.replace(MAPPER_ANCHOR, MAPPER_INSERT + MAPPER_ANCHOR, 1)


def apply_imgsize_patch(content):
    if IMGSIZE_SENTINEL in content:
        return None
    if IMGSIZE_ANCHOR not in content:
        print("[patch_qwen3omni] WARNING: imgsize anchor not found — Fix10 skipped.", flush=True)
        return None
    return content.replace(IMGSIZE_ANCHOR, IMGSIZE_REPLACE, 1)


def apply_loader_patch(content):
    if LOADER_SENTINEL in content:
        return None
    if LOADER_ANCHOR not in content:
        print("[patch_qwen3omni] WARNING: loader anchor not found — Fix5 skipped.", flush=True)
        return None
    return content.replace(LOADER_ANCHOR, LOADER_INSERT, 1)


def apply_split_patch(content):
    if SPLIT_SENTINEL in content:
        return None
    if SPLIT_ANCHOR not in content:
        print("[patch_qwen3omni] WARNING: split anchor not found — Fix7 skipped.", flush=True)
        return None
    return content.replace(SPLIT_ANCHOR, SPLIT_REPLACEMENT, 1)


def apply_mrope_patch(content):
    if MROPE_SENTINEL in content:
        return None
    if MROPE_ANCHOR not in content:
        print("[patch_qwen3omni] WARNING: mrope anchor not found — Fix16 skipped.", flush=True)
        return None
    return content.replace(MROPE_ANCHOR, MROPE_INSERT, 1)


def apply_fix17_patch(content):
    if FIX17_SENTINEL in content:
        return None
    if FIX17_ANCHOR not in content:
        print("[patch_qwen3omni] WARNING: Fix17 anchor not found — skipped.", flush=True)
        return None
    return content.replace(FIX17_ANCHOR, FIX17_INSERT, 1)


# ── Fix 18: source-text patches for audio/video multimodal support ────────────
# Fix18-P1: get_supported_mm_limits — add audio/video modalities
FIX18_LIMITS_SENTINEL = "# __PATCH_QWEN3OMNI_MM_LIMITS__"
FIX18_LIMITS_ANCHOR = (
    '    def get_supported_mm_limits(self):\n'
    '        return {"image": None}\n'
)
FIX18_LIMITS_REPLACE = (
    '    def get_supported_mm_limits(self):\n'
    '        # __PATCH_QWEN3OMNI_MM_LIMITS__ Fix18: add audio/video for Qwen3-Omni\n'
    '        try:\n'
    '            cfg = self.get_hf_config()\n'
    '            if "Qwen3OmniMoe" in type(cfg).__name__:\n'
    '                return {"image": None, "audio": None, "video": None}\n'
    '        except Exception:\n'
    '            pass\n'
    '        return {"image": None}\n'
)

# Fix18-P2: get_mm_max_tokens_per_item — add audio/video token counts
FIX18_MAXTOK_SENTINEL = "# __PATCH_QWEN3OMNI_MM_MAXTOK__"
FIX18_MAXTOK_ANCHOR = (
    '    def get_mm_max_tokens_per_item(self, seq_len, mm_counts):\n'
    '        return {"image": self.get_max_image_tokens()}\n'
)
FIX18_MAXTOK_REPLACE = (
    '    def get_mm_max_tokens_per_item(self, seq_len, mm_counts):\n'
    '        # __PATCH_QWEN3OMNI_MM_MAXTOK__ Fix18: audio/video max tokens for Qwen3-Omni\n'
    '        result = {"image": self.get_max_image_tokens()}\n'
    '        try:\n'
    '            cfg = self.get_hf_config()\n'
    '            if "Qwen3OmniMoe" in type(cfg).__name__:\n'
    '                result["audio"] = 1500   # ~30s audio at Whisper frame rate\n'
    '                result["video"] = 1280\n'
    '        except Exception:\n'
    '            pass\n'
    '        return result\n'
)

# Fix18-P3: get_dummy_text — add audio token placeholder
FIX18_DTEXT_SENTINEL = "# __PATCH_QWEN3OMNI_DUMMY_TEXT__"
FIX18_DTEXT_ANCHOR = (
    '    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:\n'
    '        num_images = mm_counts.get("image", 0)\n'
    '\n'
    '        processor = self.info.get_hf_processor()\n'
    '        if "gemma3" in processor.__class__.__name__.lower():\n'
    '            image_token = processor.boi_token\n'
    '        else:\n'
    '            image_token = getattr(processor, "image_token", "")\n'
    '        return image_token * num_images\n'
)
FIX18_DTEXT_REPLACE = (
    '    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:\n'
    '        # __PATCH_QWEN3OMNI_DUMMY_TEXT__ Fix18: add audio dummy token for Qwen3-Omni\n'
    '        num_images = mm_counts.get("image", 0)\n'
    '        num_audios = mm_counts.get("audio", 0)\n'
    '\n'
    '        processor = self.info.get_hf_processor()\n'
    '        if "gemma3" in processor.__class__.__name__.lower():\n'
    '            image_token = processor.boi_token\n'
    '        else:\n'
    '            image_token = getattr(processor, "image_token", "")\n'
    '        audio_token = getattr(processor, "audio_token", "")\n'
    '        return audio_token * num_audios + image_token * num_images\n'
)

# Fix18-P4: get_dummy_mm_data — add silent audio dummy data
FIX18_DDATA_SENTINEL = "# __PATCH_QWEN3OMNI_DUMMY_DATA__"
FIX18_DDATA_ANCHOR = (
    '    def get_dummy_mm_data(\n'
    '        self,\n'
    '        seq_len: int,\n'
    '        mm_counts: Mapping[str, int],\n'
    '    ) -> MultiModalDataDict:\n'
    '        num_images = mm_counts.get("image", 0)\n'
    '\n'
    '        target_width, target_height = self.info.get_max_image_size()\n'
    '\n'
    '        return {\n'
    '            "image":\n'
    '            self._get_dummy_images(width=target_width,\n'
    '                                   height=target_height,\n'
    '                                   num_images=num_images),\n'
    '        }\n'
)
FIX18_DDATA_REPLACE = (
    '    def get_dummy_mm_data(\n'
    '        self,\n'
    '        seq_len: int,\n'
    '        mm_counts: Mapping[str, int],\n'
    '    ) -> MultiModalDataDict:\n'
    '        # __PATCH_QWEN3OMNI_DUMMY_DATA__ Fix18: audio dummy data for Qwen3-Omni warmup\n'
    '        import numpy as _np_dum\n'
    '        num_images = mm_counts.get("image", 0)\n'
    '        num_audios = mm_counts.get("audio", 0)\n'
    '\n'
    '        target_width, target_height = self.info.get_max_image_size()\n'
    '\n'
    '        result: MultiModalDataDict = {}\n'
    '        if num_images:\n'
    '            result["image"] = self._get_dummy_images(\n'
    '                width=target_width, height=target_height, num_images=num_images)\n'
    '        if num_audios:\n'
    '            # 3 seconds of silent audio at 16 kHz for warm-up\n'
    '            result["audio"] = [\n'
    '                _np_dum.zeros(3 * 16000, dtype=_np_dum.float32)\n'
    '                for _ in range(num_audios)\n'
    '            ]\n'
    '        return result\n'
)

# Fix18-P5: _get_mm_fields_config — route audio fields to "audio" modality
FIX18_FIELDS_SENTINEL = "# __PATCH_QWEN3OMNI_MM_FIELDS__"
FIX18_FIELDS_ANCHOR = (
    '        # HF Processors always return a mask but vLLM doesn\'t need it\n'
    '        hf_inputs.pop("attention_mask", None)\n'
    '        mm_fields = {\n'
    '            key: MultiModalFieldConfig.flat_from_sizes("image",\n'
    '                                                       num_image_patches)\n'
    '            for key in hf_inputs\n'
    '        }\n'
    '        mm_fields["image_embeds"] = MultiModalFieldConfig.flat_from_sizes(\n'
    '            "image", num_image_patches)\n'
    '        mm_fields["num_image_patches"] = MultiModalFieldConfig.batched("image")\n'
    '        return mm_fields\n'
)
FIX18_FIELDS_REPLACE = (
    '        # __PATCH_QWEN3OMNI_MM_FIELDS__ Fix18: route audio fields to "audio" modality\n'
    '        hf_inputs.pop("attention_mask", None)\n'
    '        # Extract audio-specific fields to map them separately\n'
    '        input_features = hf_inputs.pop("input_features", None)\n'
    '        feat_attn_mask = hf_inputs.pop("feature_attention_mask", None)\n'
    '        if num_image_patches is not None:\n'
    '            mm_fields = {\n'
    '                key: MultiModalFieldConfig.flat_from_sizes("image",\n'
    '                                                           num_image_patches)\n'
    '                for key in hf_inputs\n'
    '            }\n'
    '            mm_fields["image_embeds"] = MultiModalFieldConfig.flat_from_sizes(\n'
    '                "image", num_image_patches)\n'
    '            mm_fields["num_image_patches"] = MultiModalFieldConfig.batched("image")\n'
    '        else:\n'
    '            mm_fields = {}\n'
    '        # Re-insert audio fields with correct modality tag\n'
    '        if input_features is not None:\n'
    '            hf_inputs["input_features"] = input_features\n'
    '            mm_fields["input_features"] = MultiModalFieldConfig.batched("audio")\n'
    '        if feat_attn_mask is not None:\n'
    '            hf_inputs["feature_attention_mask"] = feat_attn_mask\n'
    '            mm_fields["feature_attention_mask"] = MultiModalFieldConfig.batched("audio")\n'
    '        return mm_fields\n'
)

# Fix18-P6: get_input_embeddings — mask on audio/video tokens too
FIX18_EMBEDS_SENTINEL = "# __PATCH_QWEN3OMNI_GET_EMBEDS__"
FIX18_EMBEDS_ANCHOR = (
    '    def get_input_embeddings(\n'
    '        self,\n'
    '        input_ids: torch.Tensor,\n'
    '        multimodal_embeddings=None,\n'
    '    ) -> torch.Tensor:\n'
    '        inputs_embeds = self.model.get_input_embeddings()(input_ids)\n'
    '        if (multimodal_embeddings is not None\n'
    '                and len(multimodal_embeddings) != 0):\n'
    '            mask = (input_ids == self.config.image_token_id)\n'
    '            mask = mask.unsqueeze(-1).expand_as(inputs_embeds)\n'
    '            multimodal_embeddings = torch.cat(multimodal_embeddings)\n'
    '\n'
    '            inputs_embeds = inputs_embeds.masked_scatter(\n'
    '                mask, multimodal_embeddings)\n'
    '        return inputs_embeds\n'
)
FIX18_EMBEDS_REPLACE = (
    '    def get_input_embeddings(\n'
    '        self,\n'
    '        input_ids: torch.Tensor,\n'
    '        multimodal_embeddings=None,\n'
    '    ) -> torch.Tensor:\n'
    '        # __PATCH_QWEN3OMNI_GET_EMBEDS__ Fix18: mask on image+audio+video tokens\n'
    '        inputs_embeds = self.model.get_input_embeddings()(input_ids)\n'
    '        if (multimodal_embeddings is not None\n'
    '                and len(multimodal_embeddings) != 0):\n'
    '            try:\n'
    '                img_id = self.config.image_token_id          # 151655 <|image_pad|>\n'
    '                aud_id = getattr(self.config, "audio_token_id", 151675)  # <|audio_pad|>\n'
    '                vid_id = getattr(self.config, "video_token_id", 151656)  # <|video_pad|>\n'
    '                mask = (\n'
    '                    (input_ids == img_id) |\n'
    '                    (input_ids == aud_id) |\n'
    '                    (input_ids == vid_id)\n'
    '                )\n'
    '            except AttributeError:\n'
    '                mask = (input_ids == self.config.image_token_id)\n'
    '            mask = mask.unsqueeze(-1).expand_as(inputs_embeds)\n'
    '            multimodal_embeddings = torch.cat(list(multimodal_embeddings))\n'
    '\n'
    '            inputs_embeds = inputs_embeds.masked_scatter(\n'
    '                mask, multimodal_embeddings)\n'
    '        return inputs_embeds\n'
)


def apply_fix18_limits_patch(content):
    if FIX18_LIMITS_SENTINEL in content:
        return None
    if FIX18_LIMITS_ANCHOR not in content:
        print("[patch_qwen3omni] WARNING: Fix18-P1 anchor not found — skipped.", flush=True)
        return None
    return content.replace(FIX18_LIMITS_ANCHOR, FIX18_LIMITS_REPLACE, 1)


def apply_fix18_maxtok_patch(content):
    if FIX18_MAXTOK_SENTINEL in content:
        return None
    if FIX18_MAXTOK_ANCHOR not in content:
        print("[patch_qwen3omni] WARNING: Fix18-P2 anchor not found — skipped.", flush=True)
        return None
    return content.replace(FIX18_MAXTOK_ANCHOR, FIX18_MAXTOK_REPLACE, 1)


def apply_fix18_dtext_patch(content):
    if FIX18_DTEXT_SENTINEL in content:
        return None
    if FIX18_DTEXT_ANCHOR not in content:
        print("[patch_qwen3omni] WARNING: Fix18-P3 anchor not found — skipped.", flush=True)
        return None
    return content.replace(FIX18_DTEXT_ANCHOR, FIX18_DTEXT_REPLACE, 1)


def apply_fix18_ddata_patch(content):
    if FIX18_DDATA_SENTINEL in content:
        return None
    if FIX18_DDATA_ANCHOR not in content:
        print("[patch_qwen3omni] WARNING: Fix18-P4 anchor not found — skipped.", flush=True)
        return None
    return content.replace(FIX18_DDATA_ANCHOR, FIX18_DDATA_REPLACE, 1)


def apply_fix18_fields_patch(content):
    if FIX18_FIELDS_SENTINEL in content:
        return None
    if FIX18_FIELDS_ANCHOR not in content:
        print("[patch_qwen3omni] WARNING: Fix18-P5 anchor not found — skipped.", flush=True)
        return None
    return content.replace(FIX18_FIELDS_ANCHOR, FIX18_FIELDS_REPLACE, 1)


def apply_fix18_embeds_patch(content):
    if FIX18_EMBEDS_SENTINEL in content:
        return None
    if FIX18_EMBEDS_ANCHOR not in content:
        print("[patch_qwen3omni] WARNING: Fix18-P6 anchor not found — skipped.", flush=True)
        return None
    return content.replace(FIX18_EMBEDS_ANCHOR, FIX18_EMBEDS_REPLACE, 1)


# Fix18-P7: apply() — guard get_items("image") when no images in mm_items
FIX18_APPLY_SENTINEL = "# __PATCH_QWEN3OMNI_APPLY_GUARD__"
FIX18_APPLY_ANCHOR = (
    '        mm_positions = torch.where(mm_token_type_ids == 1)[1]\n'
    '        images = mm_items.get_items("image", ImageProcessorItems)\n'
    '        multimodal_config = self.info.ctx.model_config.multimodal_config\n'
    '        mm_processor_kwargs = multimodal_config.mm_processor_kwargs or {}\n'
    '        image_sizes = []\n'
    '        for item_idx in range(len(images)):\n'
    '            image_size = images.get_image_size(item_idx)\n'
    '            image_sizes.append((image_size.height, image_size.width))\n'
)
FIX18_APPLY_REPLACE = (
    '        mm_positions = torch.where(mm_token_type_ids == 1)[1]\n'
    '        # __PATCH_QWEN3OMNI_APPLY_GUARD__ Fix18: guard image lookup for audio-only warmup\n'
    '        image_sizes = []\n'
    '        if "image" in mm_items:\n'
    '            images = mm_items.get_items("image", ImageProcessorItems)\n'
    '            multimodal_config = self.info.ctx.model_config.multimodal_config\n'
    '            mm_processor_kwargs = multimodal_config.mm_processor_kwargs or {}\n'
    '            for item_idx in range(len(images)):\n'
    '                image_size = images.get_image_size(item_idx)\n'
    '                image_sizes.append((image_size.height, image_size.width))\n'
    '        else:\n'
    '            multimodal_config = self.info.ctx.model_config.multimodal_config\n'
    '            mm_processor_kwargs = multimodal_config.mm_processor_kwargs or {}\n'
)


# Fix18-P8: get_multimodal_embeddings — handle audio via input_features
# Fix18-P8v2: squeeze extra batch dim added by MultiModalBatchedField stacking
FIX18_MMEMB_SENTINEL = "# __PATCH_QWEN3OMNI_GET_MM_EMBS_V2__"
FIX18_MMEMB_SENTINEL_OLD = "# __PATCH_QWEN3OMNI_GET_MM_EMBS__"
FIX18_MMEMB_ANCHOR = (
    '    def get_multimodal_embeddings(self, **kwargs):\n'
    '        pixel_values = kwargs.pop("pixel_values", None)\n'
    '        pixel_values = pixel_values if pixel_values is not None else kwargs.pop(\n'
    '            "image_patches", None)\n'
    '        image_embeds = kwargs.pop("image_embeds", None)\n'
    '\n'
    '        if image_embeds is not None:\n'
    '            return image_embeds\n'
    '\n'
    '        if pixel_values is None and image_embeds is None:\n'
    '            return None\n'
)
# Anchor for v1 (already has old sentinel) — allows upgrading from P8v1 to P8v2
# Note: matches the exact code produced by v1 patch (without debug print)
FIX18_MMEMB_ANCHOR_V1 = (
    '    def get_multimodal_embeddings(self, **kwargs):\n'
    '        # __PATCH_QWEN3OMNI_GET_MM_EMBS__ Fix18: handle audio via input_features\n'
    '        pixel_values = kwargs.pop("pixel_values", None)\n'
    '        pixel_values = pixel_values if pixel_values is not None else kwargs.pop(\n'
    '            "image_patches", None)\n'
    '        image_embeds = kwargs.pop("image_embeds", None)\n'
    '        input_features = kwargs.pop("input_features", None)\n'
    '        feat_attn_mask = kwargs.pop("feature_attention_mask", None)\n'
    '\n'
    '        if image_embeds is not None:\n'
    '            return image_embeds\n'
    '\n'
    '        # Audio-only path: input_features present but no image data\n'
    '        if pixel_values is None and image_embeds is None and input_features is not None:\n'
    '            try:\n'
    '                audio_feats = self.model.thinker.get_audio_features(\n'
    '                    input_features, feature_attention_mask=feat_attn_mask)\n'
    '                # Return as list of 2D tensors (one per audio item)\n'
    '                if isinstance(audio_feats, torch.Tensor):\n'
    '                    if audio_feats.ndim == 2:\n'
    '                        return [audio_feats]\n'
    '                    return list(audio_feats)\n'
    '                return audio_feats\n'
    '            except Exception as _ae:\n'
    '                print(f"[patch_qwen3omni] Fix18-P8 audio embed warning: {_ae}", flush=True)\n'
    '                return None\n'
    '\n'
    '        if pixel_values is None and image_embeds is None:\n'
    '            return None\n'
)
FIX18_MMEMB_REPLACE = (
    '    def get_multimodal_embeddings(self, **kwargs):\n'
    '        # __PATCH_QWEN3OMNI_GET_MM_EMBS_V2__ Fix18v2: handle audio; squeeze batched dim\n'
    '        pixel_values = kwargs.pop("pixel_values", None)\n'
    '        pixel_values = pixel_values if pixel_values is not None else kwargs.pop(\n'
    '            "image_patches", None)\n'
    '        image_embeds = kwargs.pop("image_embeds", None)\n'
    '        input_features = kwargs.pop("input_features", None)\n'
    '        feat_attn_mask = kwargs.pop("feature_attention_mask", None)\n'
    '\n'
    '        if image_embeds is not None:\n'
    '            return image_embeds\n'
    '\n'
    '        # Audio-only path: input_features present but no image data\n'
    '        if pixel_values is None and image_embeds is None and input_features is not None:\n'
    '            try:\n'
    '                # MultiModalBatchedField stacks items: (N,1,mel,T) → squeeze to (N,mel,T)\n'
    '                if isinstance(input_features, torch.Tensor) and input_features.dim() == 4:\n'
    '                    input_features = input_features.squeeze(1)\n'
    '                if isinstance(feat_attn_mask, torch.Tensor) and feat_attn_mask.dim() == 3:\n'
    '                    feat_attn_mask = feat_attn_mask.squeeze(1)\n'
    '                audio_feats = self.model.thinker.get_audio_features(\n'
    '                    input_features, feature_attention_mask=feat_attn_mask)\n'
    '                # get_audio_features returns 2D (frames, hidden) for all audios concatenated\n'
    '                if isinstance(audio_feats, torch.Tensor):\n'
    '                    if audio_feats.ndim == 2:\n'
    '                        return [audio_feats]\n'
    '                    return list(audio_feats)\n'
    '                return audio_feats\n'
    '            except Exception as _ae:\n'
    '                import traceback as _tb\n'
    '                print(f"[patch_qwen3omni] Fix18-P8v2 audio embed error: {_ae}", flush=True)\n'
    '                _tb.print_exc()\n'
    '                return None\n'
    '\n'
    '        if pixel_values is None and image_embeds is None:\n'
    '            return None\n'
)


def apply_fix18_mmemb_patch(content):
    if FIX18_MMEMB_SENTINEL in content:
        return None
    # If v1 sentinel present, upgrade from v1 to v2
    if FIX18_MMEMB_SENTINEL_OLD in content:
        if FIX18_MMEMB_ANCHOR_V1 not in content:
            print("[patch_qwen3omni] WARNING: Fix18-P8v1 sentinel found but anchor not found — manual fix needed.", flush=True)
            return None
        return content.replace(FIX18_MMEMB_ANCHOR_V1, FIX18_MMEMB_REPLACE, 1)
    # Fresh patch from original code
    if FIX18_MMEMB_ANCHOR not in content:
        print("[patch_qwen3omni] WARNING: Fix18-P8 anchor not found — skipped.", flush=True)
        return None
    return content.replace(FIX18_MMEMB_ANCHOR, FIX18_MMEMB_REPLACE, 1)


def apply_fix18_apply_patch(content):
    if FIX18_APPLY_SENTINEL in content:
        return None
    if FIX18_APPLY_ANCHOR not in content:
        print("[patch_qwen3omni] WARNING: Fix18-P7 anchor not found — skipped.", flush=True)
        return None
    return content.replace(FIX18_APPLY_ANCHOR, FIX18_APPLY_REPLACE, 1)


# Fix18-P9: _get_data_parser — provide target_sr so audio resampling works
FIX18_DATAPARSER_SENTINEL = "# __PATCH_QWEN3OMNI_DATA_PARSER__"
FIX18_DATAPARSER_ANCHOR = (
    'class MultiModalProcessor(BaseMultiModalProcessor[MultiModalProcessingInfo]):\n'
    '\n'
    '    def _get_prompt_updates(\n'
)
FIX18_DATAPARSER_REPLACE = (
    'class MultiModalProcessor(BaseMultiModalProcessor[MultiModalProcessingInfo]):\n'
    '\n'
    '    def _get_data_parser(self):\n'
    '        # __PATCH_QWEN3OMNI_DATA_PARSER__ Fix18-P9: supply target_sr for audio resampling\n'
    '        from vllm.multimodal.parse import MultiModalDataParser\n'
    '        target_sr = None\n'
    '        try:\n'
    '            proc = self.info.get_hf_processor()\n'
    '            fe = getattr(proc, "feature_extractor", None)\n'
    '            if fe is not None:\n'
    '                target_sr = getattr(fe, "sampling_rate", None)\n'
    '        except Exception:\n'
    '            pass\n'
    '        return MultiModalDataParser(target_sr=target_sr)\n'
    '\n'
    '    def _get_prompt_updates(\n'
)


def apply_fix18_dataparser_patch(content):
    if FIX18_DATAPARSER_SENTINEL in content:
        return None
    if FIX18_DATAPARSER_ANCHOR not in content:
        print("[patch_qwen3omni] WARNING: Fix18-P9 anchor not found — skipped.", flush=True)
        return None
    return content.replace(FIX18_DATAPARSER_ANCHOR, FIX18_DATAPARSER_REPLACE, 1)


# Fix18-P10: get_placeholder_str — return audio/video placeholder for Qwen3-Omni
FIX18_PLACEHOLDER_SENTINEL = "# __PATCH_QWEN3OMNI_PLACEHOLDER_STR__"
FIX18_PLACEHOLDER_ANCHOR = (
    'class TransformersForMultimodalLM(TransformersForCausalLM, SupportsMultiModal):\n'
)
FIX18_PLACEHOLDER_REPLACE = (
    'class TransformersForMultimodalLM(TransformersForCausalLM, SupportsMultiModal):\n'
    '\n'
    '    @classmethod\n'
    '    def get_placeholder_str(cls, modality: str, i: int):\n'
    '        # __PATCH_QWEN3OMNI_PLACEHOLDER_STR__ Fix18-P10: audio/video placeholders\n'
    '        # For Qwen3-Omni the chat template inserts audio tokens already;\n'
    '        # returning None tells vLLM not to inject additional placeholder text.\n'
    '        return None\n'
    '\n'
)


def apply_fix18_placeholder_patch(content):
    if FIX18_PLACEHOLDER_SENTINEL in content:
        return None
    if FIX18_PLACEHOLDER_ANCHOR not in content:
        print("[patch_qwen3omni] WARNING: Fix18-P10 anchor not found — skipped.", flush=True)
        return None
    return content.replace(FIX18_PLACEHOLDER_ANCHOR, FIX18_PLACEHOLDER_REPLACE, 1)


# Fix18-P11: _get_mm_fields_config — add audio_feature_lengths for mrope
# mrope.py:1123 needs audio_seqlens (populated from mm_input["audio_feature_lengths"])
# to compute place_num = (((audio_seqlen-1)//2+1-2)//2+1) per audio item.
# This upgraded version of P5 computes feat_attn_mask.sum(-1) and exposes it.
FIX18_AUDIOFEATS_SENTINEL = "# __PATCH_QWEN3OMNI_AUDIO_FEAT_LEN__"
FIX18_AUDIOFEATS_ANCHOR = (
    '        # Re-insert audio fields with correct modality tag\n'
    '        if input_features is not None:\n'
    '            hf_inputs["input_features"] = input_features\n'
    '            mm_fields["input_features"] = MultiModalFieldConfig.batched("audio")\n'
    '        if feat_attn_mask is not None:\n'
    '            hf_inputs["feature_attention_mask"] = feat_attn_mask\n'
    '            mm_fields["feature_attention_mask"] = MultiModalFieldConfig.batched("audio")\n'
    '        return mm_fields\n'
)
FIX18_AUDIOFEATS_REPLACE = (
    '        # __PATCH_QWEN3OMNI_AUDIO_FEAT_LEN__ Fix18-P11: add audio_feature_lengths for mrope\n'
    '        # Re-insert audio fields with correct modality tag\n'
    '        if input_features is not None:\n'
    '            hf_inputs["input_features"] = input_features\n'
    '            mm_fields["input_features"] = MultiModalFieldConfig.batched("audio")\n'
    '        if feat_attn_mask is not None:\n'
    '            hf_inputs["feature_attention_mask"] = feat_attn_mask\n'
    '            mm_fields["feature_attention_mask"] = MultiModalFieldConfig.batched("audio")\n'
    '            # Compute audio_feature_lengths for mrope position calculation\n'
    '            import torch as _torch_afl\n'
    '            _afl = feat_attn_mask.sum(-1)  # shape: (N_audio,)\n'
    '            hf_inputs["audio_feature_lengths"] = _afl\n'
    '            mm_fields["audio_feature_lengths"] = MultiModalFieldConfig.batched("audio")\n'
    '        return mm_fields\n'
)


def apply_fix18_audiofeats_patch(content):
    if FIX18_AUDIOFEATS_SENTINEL in content:
        return None
    if FIX18_AUDIOFEATS_ANCHOR not in content:
        print("[patch_qwen3omni] WARNING: Fix18-P11 anchor not found — skipped.", flush=True)
        return None
    return content.replace(FIX18_AUDIOFEATS_ANCHOR, FIX18_AUDIOFEATS_REPLACE, 1)


# Fix18-P12: apply() — build audio mm_placeholders so mm_features is populated in EngineCore
# Root cause: mm_placeholders only built for images; audio-only → mm_features=[] →
#   audio_feature_lengths=[] in _init_mrope_positions → IndexError at mrope.py:1123.
# Fix: after image placeholder block, scan prompt_ids for audio_token_id positions and
#   group contiguous runs into PlaceholderRange entries under mm_placeholders["audio"].
FIX18_AUDIOPH_SENTINEL = "# __PATCH_QWEN3OMNI_AUDIO_PLACEHOLDERS__"
FIX18_AUDIOPH_ANCHOR = (
    '            mm_placeholders = {"image": ranges}\n'
    '\n'
    '        num_image_patches = torch.tensor(\n'
)
FIX18_AUDIOPH_REPLACE = (
    '            mm_placeholders = {"image": ranges}\n'
    '\n'
    '        # Fix18-P12x: rebuild image placeholders from image_token only\n'
    '        # The original ranges are derived from all mm tokens and may include non-image spans.\n'
    '        _image_tok_p12x = None\n'
    '        try:\n'
    '            _image_tok_p12x = self.info.ctx.model_config.hf_config.thinker_config.image_token_index\n'
    '        except Exception:\n'
    '            pass\n'
    '        if _image_tok_p12x is None:\n'
    '            _image_tok_p12x = getattr(hf_processor, \'image_token_id\', None)\n'
    '        if _image_tok_p12x is not None and len(prompt_ids) > 0:\n'
    '            _prompt_t12x = torch.tensor(prompt_ids)\n'
    '            _image_pos12x = torch.where(_prompt_t12x == _image_tok_p12x)[0]\n'
    '            if len(_image_pos12x) > 0:\n'
    '                _iruns12x, _irs12x, _iprev12x = [], _image_pos12x[0].item(), _image_pos12x[0].item()\n'
    '                for _ip12x in _image_pos12x[1:].tolist():\n'
    '                    if _ip12x != _iprev12x + 1:\n'
    '                        _iruns12x.append((_irs12x, _iprev12x - _irs12x + 1))\n'
    '                        _irs12x = _ip12x\n'
    '                    _iprev12x = _ip12x\n'
    '                _iruns12x.append((_irs12x, _iprev12x - _irs12x + 1))\n'
    '                mm_placeholders["image"] = [\n'
    '                    PlaceholderRange(offset=_off, length=_len,\n'
    '                                     is_embed=torch.ones(_len, dtype=torch.bool))\n'
    '                    for _off, _len in _iruns12x\n'
    '                ]\n'
    '            else:\n'
    '                mm_placeholders.pop("image", None)\n'
    '\n'
    '        # __PATCH_QWEN3OMNI_AUDIO_PLACEHOLDERS__ Fix18-P12: build audio placeholders for mm_features\n'
    '        # Without this, audio-only requests have empty mm_features → audio_feature_lengths=[] → mrope IndexError\n'
    '        _audio_tok_p12 = None\n'
    '        try:\n'
    '            _audio_tok_p12 = self.info.ctx.model_config.hf_config.thinker_config.audio_token_index\n'
    '        except Exception:\n'
    '            pass\n'
    '        if _audio_tok_p12 is None:\n'
    '            _audio_tok_p12 = getattr(hf_processor, \'audio_token_id\', None)\n'
    '        if _audio_tok_p12 is not None and len(prompt_ids) > 0:\n'
    '            _prompt_t12 = torch.tensor(prompt_ids)\n'
    '            _audio_pos12 = torch.where(_prompt_t12 == _audio_tok_p12)[0]\n'
    '            if len(_audio_pos12) > 0:\n'
    '                # Group consecutive positions → one contiguous run = one audio item\n'
    '                _runs12, _rs12, _prev12 = [], _audio_pos12[0].item(), _audio_pos12[0].item()\n'
    '                for _p12 in _audio_pos12[1:].tolist():\n'
    '                    if _p12 != _prev12 + 1:\n'
    '                        _runs12.append((_rs12, _prev12 - _rs12 + 1))\n'
    '                        _rs12 = _p12\n'
    '                    _prev12 = _p12\n'
    '                _runs12.append((_rs12, _prev12 - _rs12 + 1))\n'
    '                mm_placeholders["audio"] = [\n'
    '                    PlaceholderRange(offset=_off, length=_len,\n'
    '                                     is_embed=torch.ones(_len, dtype=torch.bool))\n'
    '                    for _off, _len in _runs12\n'
    '                ]\n'
    '\n'
    '        # Fix18-P13: build video placeholders for mm_features\n'
    '        # Without this, video-only requests can have empty mm_features → mrope video_grid_thw IndexError\n'
    '        _video_tok_p13 = None\n'
    '        try:\n'
    '            _video_tok_p13 = self.info.ctx.model_config.hf_config.thinker_config.video_token_index\n'
    '        except Exception:\n'
    '            pass\n'
    '        if _video_tok_p13 is None:\n'
    '            _video_tok_p13 = getattr(hf_processor, \'video_token_id\', None)\n'
    '        if _video_tok_p13 is not None and len(prompt_ids) > 0:\n'
    '            _prompt_t13 = torch.tensor(prompt_ids)\n'
    '            _video_pos13 = torch.where(_prompt_t13 == _video_tok_p13)[0]\n'
    '            if len(_video_pos13) > 0:\n'
    '                _vruns13, _vrs13, _vprev13 = [], _video_pos13[0].item(), _video_pos13[0].item()\n'
    '                for _vp13 in _video_pos13[1:].tolist():\n'
    '                    if _vp13 != _vprev13 + 1:\n'
    '                        _vruns13.append((_vrs13, _vprev13 - _vrs13 + 1))\n'
    '                        _vrs13 = _vp13\n'
    '                    _vprev13 = _vp13\n'
    '                _vruns13.append((_vrs13, _vprev13 - _vrs13 + 1))\n'
    '                mm_placeholders["video"] = [\n'
    '                    PlaceholderRange(offset=_off, length=_len,\n'
    '                                     is_embed=torch.ones(_len, dtype=torch.bool))\n'
    '                    for _off, _len in _vruns13\n'
    '                ]\n'
    '\n'
    '        num_image_patches = torch.tensor(\n'
)


def apply_fix18_audioph_patch(content):
    if FIX18_AUDIOPH_SENTINEL in content:
        return None
    if FIX18_AUDIOPH_ANCHOR not in content:
        print("[patch_qwen3omni] WARNING: Fix18-P12 anchor not found — skipped.", flush=True)
        return None
    return content.replace(FIX18_AUDIOPH_ANCHOR, FIX18_AUDIOPH_REPLACE, 1)


def main():
    _patch_file(REGISTRY_TARGET,     REGISTRY_SENTINEL,
                "registry.py (arch mapping)",            apply_registry_patch)
    _patch_file(TRANSFORMERS_TARGET, TRANSFORMERS_SENTINEL,
                "transformers.py (runtime patches)",     apply_transformers_patch)
    _patch_file(TRANSFORMERS_TARGET, MAPPER_SENTINEL,
                "transformers.py (hf_to_vllm_mapper)",  apply_mapper_patch)
    _patch_file(TRANSFORMERS_TARGET, SPLIT_SENTINEL,
                "transformers.py (split_sizes reconcile)", apply_split_patch)
    _patch_file(TRANSFORMERS_TARGET, IMGSIZE_SENTINEL,
                "transformers.py (get_max_image_size)", apply_imgsize_patch)
    _patch_file(LOADER_TARGET,       LOADER_SENTINEL,
                "default_loader.py (lm_head tie)",      apply_loader_patch)
    _patch_file(MROPE_TARGET,        MROPE_SENTINEL,
                "mrope.py (image_grid_thw shape Fix16)", apply_mrope_patch)
    _patch_file(TRANSFORMERS_TARGET, FIX17_SENTINEL,
                "transformers.py (image/audio/video_token_id Fix17)", apply_fix17_patch)
    _patch_file(TRANSFORMERS_TARGET, FIX18_LIMITS_SENTINEL,
                "transformers.py (Fix18-P1 get_supported_mm_limits)", apply_fix18_limits_patch)
    _patch_file(TRANSFORMERS_TARGET, FIX18_MAXTOK_SENTINEL,
                "transformers.py (Fix18-P2 get_mm_max_tokens_per_item)", apply_fix18_maxtok_patch)
    _patch_file(TRANSFORMERS_TARGET, FIX18_DTEXT_SENTINEL,
                "transformers.py (Fix18-P3 get_dummy_text)", apply_fix18_dtext_patch)
    _patch_file(TRANSFORMERS_TARGET, FIX18_DDATA_SENTINEL,
                "transformers.py (Fix18-P4 get_dummy_mm_data)", apply_fix18_ddata_patch)
    _patch_file(TRANSFORMERS_TARGET, FIX18_FIELDS_SENTINEL,
                "transformers.py (Fix18-P5 _get_mm_fields_config)", apply_fix18_fields_patch)
    _patch_file(TRANSFORMERS_TARGET, FIX18_EMBEDS_SENTINEL,
                "transformers.py (Fix18-P6 get_input_embeddings)", apply_fix18_embeds_patch)
    _patch_file(TRANSFORMERS_TARGET, FIX18_APPLY_SENTINEL,
                "transformers.py (Fix18-P7 apply image guard)", apply_fix18_apply_patch)
    _patch_file(TRANSFORMERS_TARGET, FIX18_MMEMB_SENTINEL,
                "transformers.py (Fix18-P8v2 get_multimodal_embeddings audio squeeze)", apply_fix18_mmemb_patch)
    _patch_file(TRANSFORMERS_TARGET, FIX18_DATAPARSER_SENTINEL,
                "transformers.py (Fix18-P9 _get_data_parser target_sr)", apply_fix18_dataparser_patch)
    _patch_file(TRANSFORMERS_TARGET, FIX18_PLACEHOLDER_SENTINEL,
                "transformers.py (Fix18-P10 get_placeholder_str)", apply_fix18_placeholder_patch)
    _patch_file(TRANSFORMERS_TARGET, FIX18_AUDIOFEATS_SENTINEL,
                "transformers.py (Fix18-P11 audio_feature_lengths for mrope)", apply_fix18_audiofeats_patch)
    _patch_file(TRANSFORMERS_TARGET, FIX18_AUDIOPH_SENTINEL,
                "transformers.py (Fix18-P12 audio mm_placeholders for mm_features)", apply_fix18_audioph_patch)


if __name__ == "__main__":
    main()
