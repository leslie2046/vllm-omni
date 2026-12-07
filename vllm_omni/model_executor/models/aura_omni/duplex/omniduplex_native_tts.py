# Experimental OmniDuplex native incremental TTS bridge, pinned to ec4b3cb.
from __future__ import annotations

import re
import os
from vllm.logger import init_logger
from vllm_omni.engine.messages import TextInputUpdate
from vllm_omni.engine.duplex.sentence_tts import SentenceTtsOutput
from vllm_omni.model_executor.models.aura_omni.duplex.sentence_tts import stage1_tts_text
from vllm_omni.model_executor.models.qwen3_tts.streaming_tokenizer import Qwen3TTSStreamingTokenizerSpec
from vllm_omni.model_executor.stage_input_processors.aura_omni import (
    _load_qwen3_tts_prompt_len_tools, _speech_text, _first_value,
)

logger = init_logger(__name__)

FIRST_SENTENCE = re.compile(r"[。！？；!?;\n]|\.(?=\s|$)")
_spec_cache = {}

def safe_prefix(raw):
    """Only commit spoken prose before markup, never partial tool/control tags."""
    raw = raw.lstrip()
    if not raw.startswith("<|respond|>"):
        return ""
    body = raw[len("<|respond|>"):].lstrip()
    # All subsequent markup is a hard boundary, including an incomplete tag.
    return body.split("<", 1)[0].rstrip()

def stream_spec(info):
    tools = _load_qwen3_tts_prompt_len_tools(info)
    if tools is None:
        raise RuntimeError("Qwen3-TTS tokenizer unavailable")
    tokenizer = tools[0]
    key = id(tokenizer)
    if key not in _spec_cache:
        _spec_cache[key] = Qwen3TTSStreamingTokenizerSpec(tokenizer.backend_tokenizer)
    return _spec_cache[key]

async def route_native_tts(orch, stage_id, replica_id, output, state):
    """Return True to suppress legacy forwarding, False to use normal AURA."""
    if os.environ.get("AURA_NATIVE_TTS", "0") != "1" or not state.session_owned:
        return False
    stages = getattr(orch.plugin, "stages", None)
    if stages is None or stage_id != getattr(stages, "aura", -1):
        return False
    if type(orch.plugin).__name__ != "AuraDuplexPlugin":
        return False
    talker = stage_id + 1
    if talker != stages.talker or talker >= state.final_stage_id:
        return False
    if orch._stage_receives_async_chunks(talker):
        return False
    info = state.prompt.get("additional_information") if isinstance(state.prompt, dict) else None
    if not isinstance(info, dict) or _first_value(info.get("tts_task_type"), "Base") != "CustomVoice":
        return False
    # Text-only sessions and non-AURA-v2 control streams retain upstream behavior.
    if not _first_value(info.get("aura_two_token"), False):
        return False
    b = state.streaming.bridge_states.setdefault("omniduplex_native_tts", {})
    if b.get("fallback"):
        return False
    finished = bool(getattr(output, "finished", False))
    if b.get("closed"):
        return True
    raw = stage1_tts_text(orch, output, cache=b, aura_stage_id=stage_id)
    text = safe_prefix(raw)
    # Do not commit a malformed or unclosed control prefix, or an incomplete
    # sentence before starting. Once started, append stable tokenizer output.
    if not b.get("started"):
        if finished or not text:
            return False if finished else True
        if len(text) < 8 or not (FIRST_SENTENCE.search(text) or len(text) >= 80):
            return True
        try:
            spec = stream_spec(info)
            encoder = spec.create_stream()
            encoded = encoder.feed("<|im_start|>assistant\n" + text, final=False)
            ids = encoded[len(spec.header_ids):]
            if not ids:
                return True
            if encoded[:len(spec.header_ids)] != spec.header_ids:
                raise ValueError("Unexpected Qwen3-TTS stream header")
        except Exception:
            logger.exception("AURA_NATIVE_TTS tokenizer initialization failed; using full reply")
            b["fallback"] = True
            return False
        # Reuse the normal bridge for speaker, instruct and exact prompt sizing.
        # is_final_update=True here means non-resumable engine admission, NOT
        # end-of-text. The native input_stream.final field owns text completion.
        keys = ("omniduplex_native_initial", "aura_tts_partial", "aura_tts_close_only")
        missing = object()
        old = {k: info.get(k, missing) for k in keys}
        info["omniduplex_native_initial"] = {
            "token_ids": ids, "precomputed": encoded + spec.footer_ids,
        }
        info["aura_tts_partial"] = True
        info["aura_tts_close_only"] = False
        try:
            await orch._forward_to_next_stage(
                state.request_id, stage_id, SentenceTtsOutput(state.request_id, text), state,
                src_replica_id=replica_id, is_streaming_session=True, is_final_update=True,
            )
        finally:
            for k, v in old.items():
                if v is missing:
                    info.pop(k, None)
                else:
                    info[k] = v
        if orch.request_states.get(state.request_id) is not state:
            return True
        if not orch._next_stage_already_submitted(stage_id, state):
            raise RuntimeError("Native TTS initial submission did not bind Talker")
        b.update(started=True, encoder=encoder, seen=text)
        logger.info("AURA_NATIVE_TTS start req=%s chars=%d tokens=%d thinker_finished=false",
                    state.request_id, len(text), len(ids))
        return True

    if finished:
        # Preserve upstream speech filtering on completion. The prefix already
        # spoken is immutable; fail rather than repeat or speak tool markup.
        final_text = _speech_text(raw)
        if final_text.startswith(b["seen"]) and "<" not in final_text:
            text = final_text
    if not text.startswith(b["seen"]):
        if not finished:
            return True
        # A tokenizer/text rewrite cannot retract speech. Close safely.
        logger.warning("AURA_NATIVE_TTS final prefix changed req=%s", state.request_id)
        text = b["seen"]
    delta = text[len(b["seen"]):]
    if delta or finished:
        ids = b["encoder"].feed(delta, final=finished)
        if ids or finished:
            await orch.stage_pools[talker].append_text(
                TextInputUpdate(request_id=state.request_id, token_ids=ids, final=finished)
            )
            logger.info("AURA_NATIVE_TTS append req=%s chars=%d tokens=%d final=%s",
                        state.request_id, len(delta), len(ids), finished)
        b["seen"] = text
    if finished:
        b["closed"] = True
    return True
