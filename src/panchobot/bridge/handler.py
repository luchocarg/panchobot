"""Procesador de webhooks de Evolution API v2 y entrega de outbox proactiva."""

from __future__ import annotations

import logging
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

from panchobot.agent.engine import PanchobotAgent
from panchobot.agent.models import AnnouncementRequest
from panchobot.bridge.aliases import JidAliasMapper
from panchobot.bridge.evolution import EvolutionClient
from panchobot.commands.access import AccessController, ChatType
from panchobot.commands.router import CommandRouter, parse_command
from panchobot.config import Settings
from panchobot.tools.events import EventReminderStore
from panchobot.tools.media import TempMediaStore

MEDIA_COMMANDS = {"sticker", "transcribir"}
logger = logging.getLogger(__name__)


def _extract_message_text(msg_obj: dict[str, Any]) -> str:
    if not isinstance(msg_obj, dict):
        return ""
    if msg_obj.get("conversation"):
        return str(msg_obj["conversation"])
    ext = msg_obj.get("extendedTextMessage")
    if isinstance(ext, dict) and ext.get("text"):
        return str(ext["text"])
    for key in ("imageMessage", "videoMessage", "documentMessage"):
        sub = msg_obj.get(key)
        if isinstance(sub, dict) and sub.get("caption"):
            return str(sub["caption"])
    return ""


def _extract_context_info(
    msg_obj: dict[str, Any],
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    for key in ("extendedTextMessage", "imageMessage", "videoMessage", "audioMessage"):
        sub = msg_obj.get(key)
        if isinstance(sub, dict) and isinstance(sub.get("contextInfo"), dict):
            return sub["contextInfo"]
    if isinstance(msg_obj.get("contextInfo"), dict):
        return msg_obj["contextInfo"]
    if isinstance(data, dict) and isinstance(data.get("contextInfo"), dict):
        return data["contextInfo"]
    return {}


def _detect_media_target(
    data: dict[str, Any],
    msg_obj: dict[str, Any],
) -> tuple[dict[str, Any] | None, str, str]:
    """Devuelve (payload_para_descarga, filename, mimetype) de media adjunta o citada."""
    for key, default_name, default_mime in (
        ("imageMessage", "upload.jpg", "image/jpeg"),
        ("videoMessage", "upload.mp4", "video/mp4"),
        ("audioMessage", "nota.ogg", "audio/ogg"),
    ):
        sub = msg_obj.get(key)
        if isinstance(sub, dict):
            mime = str(sub.get("mimetype") or default_mime).split(";")[0].strip()
            return data, default_name, mime

    ctx = _extract_context_info(msg_obj, data)
    quoted = ctx.get("quotedMessage")
    if isinstance(quoted, dict):
        for key, default_name, default_mime in (
            ("imageMessage", "quoted.jpg", "image/jpeg"),
            ("videoMessage", "quoted.mp4", "video/mp4"),
            ("audioMessage", "quoted.ogg", "audio/ogg"),
        ):
            sub = quoted.get(key)
            if isinstance(sub, dict):
                mime = str(sub.get("mimetype") or default_mime).split(";")[0].strip()
                quoted_wrapper = {
                    "key": {
                        "remoteJid": data.get("key", {}).get("remoteJid", ""),
                        "id": ctx.get("stanzaId", ""),
                        "participant": ctx.get("participant", ""),
                    },
                    "message": quoted,
                }
                return quoted_wrapper, default_name, mime

    return None, "", ""


class EvolutionWebhookHandler:
    """Orquesta webhooks entrantes de Evolution API y envíos salientes proactivos."""

    def __init__(
        self,
        *,
        settings: Settings,
        agent: PanchobotAgent,
        access: AccessController,
        router: CommandRouter,
        events: EventReminderStore,
        media_store: TempMediaStore,
        evolution: EvolutionClient,
        alias_mapper: JidAliasMapper,
    ) -> None:
        self.settings = settings
        self.agent = agent
        self.access = access
        self.router = router
        self.events = events
        self.media_store = media_store
        self.evolution = evolution
        self.alias_mapper = alias_mapper
        self._seen_ids: OrderedDict[str, None] = OrderedDict()
        self._seen_lock = threading.Lock()
        self._max_seen_ids = 1000
        self._bot_sent_ids: OrderedDict[str, None] = OrderedDict()
        self._max_bot_sent_ids = 2000

    def _record_bot_sent_id(self, api_response: Any) -> None:
        """Guarda el message_id del bot para detectar citas incluso con @lid."""
        if not isinstance(api_response, dict):
            return
        key = api_response.get("key")
        if not isinstance(key, dict):
            return
        sent_id = str(key.get("id") or "").strip()
        if not sent_id:
            return
        with self._seen_lock:
            self._bot_sent_ids[sent_id] = None
            while len(self._bot_sent_ids) > self._max_bot_sent_ids:
                self._bot_sent_ids.popitem(last=False)

    def _is_bot_sent_id(self, stanza_id: str) -> bool:
        clean = stanza_id.strip()
        if not clean:
            return False
        with self._seen_lock:
            return clean in self._bot_sent_ids

    def _bot_identifiers(self, webhook_sender: str) -> tuple[set[str], set[str]]:
        raw_jids: list[str] = []
        if self.settings.bot_jid.strip():
            raw_jids.extend(
                j.strip().lower() for j in self.settings.bot_jid.split(",") if j.strip()
            )
        if webhook_sender.strip():
            raw_jids.append(webhook_sender.strip().lower())
        jids = set(raw_jids)
        nums = {j.split("@")[0].split(":")[0] for j in jids if j.split("@")[0].split(":")[0]}
        return jids, nums

    def _mark_and_check_duplicate(self, msg_id: str) -> bool:
        """Devuelve True si el message_id ya fue procesado (evita respuestas duplicadas)."""
        clean_id = msg_id.strip()
        if not clean_id:
            return False
        with self._seen_lock:
            if clean_id in self._seen_ids:
                return True
            self._seen_ids[clean_id] = None
            while len(self._seen_ids) > self._max_seen_ids:
                self._seen_ids.popitem(last=False)
            return False

    def _is_group_whitelisted(self, group_jid: str) -> bool:
        allowed = {
            j.strip().lower()
            for j in (self.settings.admin_group_id, self.settings.general_group_id)
            if j.strip()
        }
        if not allowed:
            return True
        return group_jid.strip().lower() in allowed

    def _detect_mentioned(
        self,
        data: dict[str, Any],
        text: str,
        msg_obj: dict[str, Any],
        webhook_sender: str,
    ) -> bool:
        bot_jids, bot_nums = self._bot_identifiers(webhook_sender)
        ctx = _extract_context_info(msg_obj, data)

        # 1. Mención explícita @bot en WhatsApp
        mentioned = [str(j).lower() for j in (ctx.get("mentionedJid") or [])]
        if any(m in bot_jids or any(num in m for num in bot_nums) for m in mentioned):
            return True

        # 2. Respuesta (quote) directa a un mensaje enviado por el bot (funciona incluso con @lid)
        stanza_id = str(ctx.get("stanzaId") or "").strip()
        if self._is_bot_sent_id(stanza_id):
            return True

        quoted_participant = str(ctx.get("participant") or "").lower()
        if quoted_participant and (
            quoted_participant in bot_jids or any(num in quoted_participant for num in bot_nums)
        ):
            return True

        # 3. Llamado por nombre o apodos configurados (TARGET_PERSON_NAME + BOT_TRIGGER_NAMES)
        for trigger in self.settings.all_bot_trigger_names:
            if re.search(rf"\b{re.escape(trigger)}\b", text, re.IGNORECASE):
                return True
        return False

    def _format_message_with_quote(
        self,
        *,
        data: dict[str, Any],
        msg_obj: dict[str, Any],
        clean_text: str,
        webhook_sender: str,
    ) -> str:
        """Antepone el texto del mensaje citado (anonimizado) si hay reply."""
        ctx = _extract_context_info(msg_obj, data)
        quoted = ctx.get("quotedMessage")
        if not isinstance(quoted, dict):
            return clean_text

        quoted_raw = _extract_message_text(quoted).strip()
        if not quoted_raw:
            return clean_text
        quoted_clean = self.alias_mapper.sanitize_incoming_text(quoted_raw)
        if len(quoted_clean) > 240:
            quoted_clean = quoted_clean[:237].rstrip() + "..."

        stanza_id = str(ctx.get("stanzaId") or "").strip()
        quoted_participant = str(ctx.get("participant") or "").strip()
        bot_jids, bot_nums = self._bot_identifiers(webhook_sender)
        qp_lower = quoted_participant.lower()
        is_bot_quote = self._is_bot_sent_id(stanza_id) or (
            bool(qp_lower)
            and (qp_lower in bot_jids or any(num in qp_lower for num in bot_nums))
        )
        if is_bot_quote:
            quoted_author = self.settings.target_person_name
        elif quoted_participant:
            quoted_author = self.alias_mapper.get_alias(quoted_participant)
        else:
            quoted_author = "Alguien"

        return f'[Respondiendo a {quoted_author}: "{quoted_clean}"]\n{clean_text}'

    def handle_webhook(self, payload: dict[str, Any]) -> dict[str, object]:
        """Procesa un evento webhook de Evolution API v2 sin exponer PII a LLMs."""
        event = str(payload.get("event") or "").strip().lower().replace("_", ".")

        if event == "group.participants.update":
            return self._handle_group_participants_update(payload)

        if event == "messages.upsert":
            return self._handle_messages_upsert(payload)

        return {"status": "ignored", "reason": f"event_{event or 'unknown'}"}

    def _handle_group_participants_update(self, payload: dict[str, Any]) -> dict[str, object]:
        data = payload.get("data") or {}
        group_jid = str(data.get("id") or data.get("groupJid") or "").strip()
        if not self.settings.admin_group_id:
            return {"status": "ignored", "reason": "admin_group_not_configured"}
        if group_jid.lower() != self.settings.admin_group_id.strip().lower():
            return {"status": "ignored", "reason": "not_admin_group"}
        if not self.evolution.is_configured:
            return {"status": "ignored", "reason": "evolution_not_configured"}

        members = self.evolution.fetch_group_participants(group_jid)
        synced, total = self.access.sync_admin_members(members)
        return {"status": "synced", "synced_count": synced, "total_admins": total}

    def _handle_messages_upsert(self, payload: dict[str, Any]) -> dict[str, object]:
        data = payload.get("data") or {}
        key = data.get("key") or {}
        remote_jid = str(key.get("remoteJid") or "").strip()
        from_me = bool(key.get("fromMe", False))
        msg_id = str(key.get("id") or "").strip()

        if from_me or not remote_jid or remote_jid == "status@broadcast":
            return {"status": "ignored", "reason": "self_or_status"}

        if self._mark_and_check_duplicate(msg_id):
            return {"status": "ignored", "reason": "duplicate_message_id"}

        is_group = remote_jid.endswith("@g.us")
        if is_group and not self._is_group_whitelisted(remote_jid):
            return {"status": "ignored", "reason": "group_not_whitelisted"}

        sender_jid = str(key.get("participant") or remote_jid).strip()
        msg_obj = data.get("message") or {}
        raw_text = _extract_message_text(msg_obj).strip()
        if not raw_text:
            return {"status": "ignored", "reason": "empty_text"}

        declared_type: ChatType = "general_group" if is_group else "private"
        chat_type = self.access.resolve_chat_type(remote_jid, declared_type)
        sender_alias = self.alias_mapper.get_alias(sender_jid)
        clean_text = self.alias_mapper.sanitize_incoming_text(raw_text)

        # Descargar media solo si el comando requiere archivo (!sticker / !transcribir)
        media_bytes: bytes | None = None
        media_filename = ""
        media_mime = ""
        parsed_cmd = parse_command(clean_text)
        if parsed_cmd is not None and parsed_cmd[0] in MEDIA_COMMANDS:
            media_target, media_filename, media_mime = _detect_media_target(data, msg_obj)
            if media_target is not None and self.evolution.is_configured:
                try:
                    media_bytes, downloaded_mime = self.evolution.download_media_base64(
                        media_target
                    )
                    if downloaded_mime:
                        media_mime = downloaded_mime
                except Exception:
                    media_bytes = None

        # 1. Comandos explícitos (!...) -> 0 tokens en routing y permisos
        cmd_res = self.router.dispatch(
            chat_id=remote_jid,
            chat_type=chat_type,
            sender_alias=sender_alias,
            sender_jid=sender_jid,
            message=clean_text,
            media_bytes=media_bytes,
            media_filename=media_filename,
            media_content_type=media_mime,
        )
        if cmd_res.handled:
            if not cmd_res.should_reply:
                return {"status": "ignored", "reason": cmd_res.reason}
            self._deliver_response(
                remote_jid=remote_jid,
                quoted_key=key,
                text=cmd_res.text,
                sticker_id=cmd_res.sticker_id,
                media_url=cmd_res.media_url,
                media_type=cmd_res.media_type,
            )
            # Si el comando encoló algo en outbox (ej. !anunciar), entregarlo de inmediato
            if cmd_res.enqueued_outbox_id is not None:
                self.deliver_pending_outbox()
            return {"status": "replied", "mode": "command", "reason": cmd_res.reason}

        # 2. Conversación natural
        webhook_sender = str(payload.get("sender") or "")
        message_for_memory = self._format_message_with_quote(
            data=data,
            msg_obj=msg_obj,
            clean_text=clean_text,
            webhook_sender=webhook_sender,
        )
        is_mentioned = (
            True
            if chat_type == "private"
            else self._detect_mentioned(data, raw_text, msg_obj, webhook_sender)
        )
        decision = self.access.check_chat_reply_allowed(
            chat_id=remote_jid,
            chat_type=chat_type,
            sender_jid=sender_jid,
            sender_alias=sender_alias,
            is_mentioned=is_mentioned,
        )
        if not decision.allowed:
            # Escucha pasiva de grupos (0 tokens): guarda contexto para futuras menciones y !resumen
            if is_group:
                self.agent.memory.add_message(
                    chat_id=remote_jid,
                    sender_alias=sender_alias,
                    text=message_for_memory,
                    is_bot=False,
                )
            if decision.notify_phrase_category is not None:
                ann = self.agent.announce(
                    AnnouncementRequest(
                        chat_id=remote_jid,
                        kind="tool_result",
                        phrase_category=decision.notify_phrase_category,
                    )
                )
                self._deliver_response(remote_jid=remote_jid, quoted_key=key, text=ann.text)
                return {"status": "replied", "mode": "pool", "reason": decision.reason}
            return {
                "status": "ignored",
                "reason": decision.reason,
                "saved_passive": is_group,
            }

        if self.evolution.is_configured:
            self.evolution.send_presence(remote_jid, presence="composing", delay_ms=1200)

        try:
            turn = self.agent.reply(
                chat_id=remote_jid,
                sender_alias=sender_alias,
                message=message_for_memory,
                is_group=is_group,
            )
        except Exception as exc:
            # Limpiar indicador "escribiendo..." y loguear causa sin PII
            if self.evolution.is_configured:
                self.evolution.send_presence(remote_jid, presence="paused", delay_ms=0)
            logger.warning(
                "Error LLM procesando mensaje (%s, %s): %s: %s",
                chat_type,
                sender_alias,
                type(exc).__name__,
                exc,
            )
            # Devolver 200 controlado para que Evolution API no reintente el webhook en bucle
            return {"status": "error", "reason": f"llm_error: {type(exc).__name__}"}

        if not (turn.response.text or "").strip() and not turn.response.sticker_id:
            if self.evolution.is_configured:
                self.evolution.send_presence(remote_jid, presence="paused", delay_ms=0)
            logger.warning(
                "Respuesta vacía del modelo %s (%s, %s); limpiando presencia.",
                turn.used_model,
                chat_type,
                sender_alias,
            )
            return {"status": "ignored", "reason": "empty_llm_response"}

        self._deliver_response(
            remote_jid=remote_jid,
            quoted_key=key,
            text=turn.response.text,
            sticker_id=turn.response.sticker_id,
        )
        return {
            "status": "replied",
            "mode": "chat",
            "reason": "ok",
            "model": turn.used_model,
        }

    def _deliver_response(
        self,
        *,
        remote_jid: str,
        quoted_key: dict[str, Any] | None = None,
        text: str | None = None,
        sticker_id: str | None = None,
        media_url: str | None = None,
        media_type: str | None = None,
    ) -> None:
        if not self.evolution.is_configured:
            return

        if text:
            sent = self.evolution.send_text(remote_jid, text, quoted_key=quoted_key)
            self._record_bot_sent_id(sent)

        if sticker_id:
            _, stk_path_str = self.agent._validate_sticker_id(sticker_id)
            if stk_path_str and Path(stk_path_str).exists():
                sent = self.evolution.send_sticker_bytes(
                    remote_jid, Path(stk_path_str).read_bytes()
                )
                self._record_bot_sent_id(sent)

        if media_url and media_url.startswith("/v1/media/"):
            media_id = media_url.rsplit("/", 1)[-1]
            item = self.media_store.get(media_id)
            if item is not None:
                raw = item.path.read_bytes()
                if media_type == "image/webp":
                    sent = self.evolution.send_sticker_bytes(remote_jid, raw)
                    self._record_bot_sent_id(sent)
                elif media_type == "audio/mpeg":
                    sent = self.evolution.send_audio_bytes(remote_jid, raw)
                    self._record_bot_sent_id(sent)
                self.media_store.delete(media_id)

    def deliver_pending_outbox(self) -> int:
        """Envía todos los avisos proactivos pendientes (eventos/recordatorios/anuncios)."""
        if not self.evolution.is_configured:
            return 0
        delivered = 0
        for msg in self.events.list_pending_outbox(limit=50):
            try:
                self._deliver_response(
                    remote_jid=msg.target_chat_id,
                    text=msg.text,
                    sticker_id=msg.sticker_id,
                )
                self.events.ack_outbox(msg.outbox_id)
                delivered += 1
            except Exception:
                continue
        return delivered
