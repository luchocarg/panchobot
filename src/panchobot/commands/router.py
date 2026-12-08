"""Router determinista de comandos explícitos (!...) con RBAC de 3 contextos y 0-token routing."""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from panchobot.agent.engine import PanchobotAgent
from panchobot.agent.models import AnnouncementRequest
from panchobot.commands.access import AccessController, ChatType
from panchobot.config import Settings
from panchobot.tools.ai_tools import summarize_chat_in_persona, transcribe_audio_bytes
from panchobot.tools.events import EventReminderStore, OutboxMessage, parse_schedule_expression
from panchobot.tools.group_utils import format_countdown, pick_random_option
from panchobot.tools.media import (
    MediaToolError,
    TempMediaStore,
    create_sticker_from_upload,
    download_audio_from_url,
)

# Comandos permitidos a no-admins en Grupo General (costo 0 o deterministas con cooldown)
PUBLIC_COMMANDS = {
    "sticker",
    "musica",
    "música",
    "sorteo",
    "elegir",
    "eventos",
    "falta",
    "ayuda",
    "help",
}

# Comandos exclusivos de administradores
ADMIN_COMMANDS = {
    "evento",
    "recordar",
    "resumen",
    "transcribir",
    "anunciar",
    "silenciar",
    "activar",
    "stats",
}

ALL_COMMANDS = PUBLIC_COMMANDS | ADMIN_COMMANDS
GROUP_FLAG_RE = re.compile(r"(?:^|\s)--grupo\s+general\b", re.IGNORECASE)


@dataclass(frozen=True)
class CommandResult:
    """Resultado estandarizado de ejecutar un comando explícito !..."""

    handled: bool
    should_reply: bool = True
    reason: str = "ok"
    text: str | None = None
    sticker_id: str | None = None
    media_url: str | None = None
    media_type: str | None = None
    is_admin: bool = False
    enqueued_outbox_id: int | None = None


def parse_command(message: str) -> tuple[str, str] | None:
    """Si el mensaje empieza con '!comando', devuelve (comando_normalizado, argumentos)."""
    stripped = message.strip()
    if not stripped.startswith("!") or len(stripped) < 2:
        return None
    parts = stripped[1:].split(None, 1)
    if not parts:
        return None
    cmd = parts[0].strip().lower()
    args = parts[1].strip() if len(parts) > 1 else ""
    return cmd, args


class CommandRouter:
    """Ejecuta comandos explícitos (!...) aplicando permisos y devolviendo voz en personaje."""

    def __init__(
        self,
        *,
        settings: Settings,
        agent: PanchobotAgent,
        access: AccessController,
        events: EventReminderStore,
        media_store: TempMediaStore,
        audio_downloader: Callable[
            [str, int], tuple[bytes, str, float | None]
        ] = download_audio_from_url,
        audio_transcriber: Callable[..., str] = transcribe_audio_bytes,
        rng: random.Random | None = None,
    ) -> None:
        self.settings = settings
        self.agent = agent
        self.access = access
        self.events = events
        self.media_store = media_store
        self._download_audio = audio_downloader
        self._transcribe_audio = audio_transcriber
        self._rng = rng or random.Random()

    def _pool_phrase(
        self,
        chat_id: str,
        category: str,
        payload: dict[str, object] | None = None,
    ) -> str:
        ann = self.agent.announce(
            AnnouncementRequest(
                chat_id=chat_id,
                kind="tool_result",
                phrase_category=category,  # type: ignore[arg-type]
                payload=payload or {},
            )
        )
        return ann.text or ""

    def _resolve_target_group(self, chat_id: str, raw_args: str) -> tuple[str, str]:
        """Detecta '--grupo general' para programar eventos/recordatorios desde el Grupo Admin."""
        if GROUP_FLAG_RE.search(raw_args):
            cleaned = GROUP_FLAG_RE.sub("", raw_args).strip()
            target = self.settings.general_group_id.strip() or chat_id
            return target, cleaned
        return chat_id, raw_args

    def dispatch(
        self,
        *,
        chat_id: str,
        chat_type: ChatType,
        sender_alias: str,
        sender_jid: str = "",
        explicit_is_admin: bool = False,
        message: str,
        media_bytes: bytes | None = None,
        media_filename: str = "",
        media_content_type: str = "",
        now: datetime | None = None,
    ) -> CommandResult:
        """Evalúa si el mensaje es un !comando, verifica RBAC y lo ejecuta."""
        parsed = parse_command(message)
        if parsed is None:
            return CommandResult(handled=False)

        cmd, args = parsed
        if cmd not in ALL_COMMANDS:
            return CommandResult(handled=False)

        resolved_type = self.access.resolve_chat_type(chat_id, chat_type)
        is_admin = (
            resolved_type == "admin_group"
            or self.access.is_admin(sender_jid=sender_jid, explicit_is_admin=explicit_is_admin)
        )

        # 1. Chat privado: SOLO admins (no-admins ignorados -> 0 tokens)
        if resolved_type == "private" and not is_admin:
            return CommandResult(
                handled=True,
                should_reply=False,
                reason="private_non_admin_ignored",
                is_admin=False,
            )

        # 2. Grupo general silenciado: bloquea a no-admins (0 tokens)
        if resolved_type == "general_group" and self.access.is_general_silenced() and not is_admin:
            return CommandResult(
                handled=True,
                should_reply=False,
                reason="general_silenced",
                is_admin=False,
            )

        # 3. Comando exclusivo de admins invocado por no-admin -> frase 0-token de rechazo
        if cmd in ADMIN_COMMANDS and not is_admin:
            return CommandResult(
                handled=True,
                should_reply=True,
                reason="permission_denied",
                text=self._pool_phrase(chat_id, "permission_denied"),
                is_admin=False,
            )

        # 4. Cooldown para no-admins en Grupo General (salvo !ayuda)
        if resolved_type == "general_group" and not is_admin and cmd not in {"ayuda", "help"}:
            rate_key = sender_jid.strip().lower() or sender_alias.strip().lower() or "anon"
            if not self.access.check_cooldown(f"cmd:{chat_id}", rate_key):
                return CommandResult(
                    handled=True,
                    should_reply=True,
                    reason="cooldown",
                    text=self._pool_phrase(chat_id, "cooldown_active"),
                    is_admin=False,
                )

        ref_now = now or datetime.now(UTC)

        # === DESPACHO POR COMANDO ===
        if cmd in {"ayuda", "help"}:
            return self._cmd_help(is_admin)
        if cmd == "sticker":
            return self._cmd_sticker(
                chat_id, media_bytes, media_filename, media_content_type, is_admin
            )
        if cmd in {"musica", "música"}:
            return self._cmd_musica(chat_id, args, is_admin)
        if cmd in {"sorteo", "elegir"}:
            return self._cmd_pick(chat_id, args, is_admin)
        if cmd in {"eventos", "falta"}:
            return self._cmd_list_events(chat_id, ref_now, is_admin)
        if cmd in {"evento", "recordar"}:
            kind = "event" if cmd == "evento" else "reminder"
            return self._cmd_schedule(chat_id, sender_jid, kind, args, ref_now, is_admin)
        if cmd == "transcribir":
            return self._cmd_transcribe(
                chat_id, media_bytes, media_filename, media_content_type, is_admin
            )
        if cmd == "resumen":
            return self._cmd_resumen(chat_id, args, is_admin)
        if cmd == "anunciar":
            return self._cmd_anunciar(chat_id, args, is_admin)
        if cmd == "silenciar":
            return self._cmd_silence(chat_id, True, is_admin)
        if cmd == "activar":
            return self._cmd_silence(chat_id, False, is_admin)
        if cmd == "stats":
            return self._cmd_stats(is_admin)

        return CommandResult(handled=False)

    def _cmd_help(self, is_admin: bool) -> CommandResult:
        lines = [
            "Comandos disponibles:",
            "- !sticker (respondiendo o adjuntando imagen/GIF/video corto)",
            "- !musica <url>",
            "- !sorteo <op1 | op2 ...> / !elegir <op1 | op2 ...>",
            "- !eventos / !falta",
        ]
        if is_admin:
            lines.extend(
                [
                    "Comandos admin:",
                    "- !evento <YYYY-MM-DD HH:MM | en 2h> <título> [--grupo general]",
                    "- !evento listar | !evento borrar <id>",
                    "- !recordar <en 30m | YYYY-MM-DD HH:MM> <texto> [--grupo general]",
                    "- !transcribir (con audio adjunto/citado)",
                    "- !resumen [N]",
                    "- !anunciar <texto>",
                    "- !silenciar / !activar / !stats",
                ]
            )
        return CommandResult(handled=True, text="\n".join(lines), is_admin=is_admin)

    def _cmd_sticker(
        self,
        chat_id: str,
        media_bytes: bytes | None,
        filename: str,
        content_type: str,
        is_admin: bool,
    ) -> CommandResult:
        try:
            webp_bytes = create_sticker_from_upload(
                media_bytes or b"",
                filename=filename or "upload.png",
                content_type=content_type,
                max_video_seconds=self.settings.max_sticker_video_seconds,
            )
        except MediaToolError as exc:
            return CommandResult(
                handled=True,
                reason="media_error",
                text=f"{self._pool_phrase(chat_id, 'generic_error')} ({exc})",
                is_admin=is_admin,
            )

        saved = self.media_store.save_bytes(webp_bytes, ext=".webp", media_type="image/webp")
        return CommandResult(
            handled=True,
            text=self._pool_phrase(chat_id, "sticker_done"),
            media_url=f"/v1/media/{saved.media_id}",
            media_type="image/webp",
            is_admin=is_admin,
        )

    def _cmd_musica(self, chat_id: str, args: str, is_admin: bool) -> CommandResult:
        url = args.split()[0] if args.strip() else ""
        try:
            audio_bytes, title, duration = self._download_audio(
                url, self.settings.max_audio_seconds
            )
        except MediaToolError as exc:
            return CommandResult(
                handled=True,
                reason="media_error",
                text=f"{self._pool_phrase(chat_id, 'generic_error')} ({exc})",
                is_admin=is_admin,
            )

        saved = self.media_store.save_bytes(
            audio_bytes,
            ext=".mp3",
            media_type="audio/mpeg",
            title=title,
            duration_seconds=duration,
        )
        ann = self.agent.announce(
            AnnouncementRequest(
                chat_id=chat_id,
                kind="tool_result",
                payload={"accion": "musica_descargada", "titulo": title},
            )
        )
        return CommandResult(
            handled=True,
            text=ann.text or f"ahí va: {title}",
            sticker_id=ann.sticker_id,
            media_url=f"/v1/media/{saved.media_id}",
            media_type="audio/mpeg",
            is_admin=is_admin,
        )

    def _cmd_pick(self, chat_id: str, args: str, is_admin: bool) -> CommandResult:
        try:
            winner, _ = pick_random_option(args, rng=self._rng)
        except ValueError as exc:
            return CommandResult(
                handled=True,
                reason="invalid_args",
                text=str(exc),
                is_admin=is_admin,
            )

        text = self._pool_phrase(chat_id, "sorteo_intro", payload={"result": winner})
        return CommandResult(handled=True, text=text, is_admin=is_admin)

    def _cmd_list_events(self, chat_id: str, now: datetime, is_admin: bool) -> CommandResult:
        items = self.events.list_upcoming(target_chat_id=chat_id, limit=10)
        if not items:
            return CommandResult(
                handled=True,
                text="No hay eventos ni recordatorios próximos para este chat.",
                is_admin=is_admin,
            )
        lines = ["Próximos eventos / recordatorios:"]
        for it in items:
            cd = format_countdown(it.scheduled_at, now)
            tag = "Evento" if it.kind == "event" else "Recordatorio"
            when = it.scheduled_at.strftime("%Y-%m-%d %H:%M")
            lines.append(f"- #{it.item_id} [{tag}] {it.title} ({when} — falta {cd})")
        return CommandResult(handled=True, text="\n".join(lines), is_admin=is_admin)

    def _cmd_schedule(
        self,
        chat_id: str,
        sender_jid: str,
        kind: str,
        args: str,
        now: datetime,
        is_admin: bool,
    ) -> CommandResult:
        low = args.strip().lower()
        if not low or low == "listar":
            return self._cmd_list_events(chat_id, now, is_admin)

        if low.startswith(("borrar ", "cancelar ")):
            parts = args.split()
            if len(parts) >= 2 and parts[1].lstrip("#").isdigit():
                item_id = int(parts[1].lstrip("#"))
                ok = self.events.cancel_item(item_id)
                msg = f"Cancelado #{item_id}." if ok else f"No encontré pendiente #{item_id}."
                return CommandResult(handled=True, text=msg, is_admin=is_admin)
            return CommandResult(
                handled=True,
                reason="invalid_args",
                text="Indicá el ID numérico (ej. !evento borrar 3).",
                is_admin=is_admin,
            )

        target_chat, clean_args = self._resolve_target_group(chat_id, args)
        try:
            scheduled_at, title = parse_schedule_expression(clean_args, now=now)
        except ValueError as exc:
            return CommandResult(
                handled=True,
                reason="invalid_args",
                text=str(exc),
                is_admin=is_admin,
            )

        item = self.events.create_item(
            kind=kind,  # type: ignore[arg-type]
            target_chat_id=target_chat,
            created_by_jid=sender_jid,
            title=title,
            scheduled_at=scheduled_at,
            now=now,
        )
        ann = self.agent.announce(
            AnnouncementRequest(
                chat_id=chat_id,
                kind=kind,  # type: ignore[arg-type]
                payload={
                    "accion": "agendado",
                    "id": item.item_id,
                    "titulo": item.title,
                    "fecha": item.scheduled_at.strftime("%Y-%m-%d %H:%M"),
                    "destino": "grupo general" if target_chat != chat_id else "este chat",
                },
            )
        )
        return CommandResult(
            handled=True,
            text=ann.text or f"Anotado #{item.item_id}: {item.title}",
            sticker_id=ann.sticker_id,
            is_admin=is_admin,
        )

    def _cmd_transcribe(
        self,
        chat_id: str,
        media_bytes: bytes | None,
        filename: str,
        content_type: str,
        is_admin: bool,
    ) -> CommandResult:
        try:
            transcript = self._transcribe_audio(
                media_bytes or b"",
                filename or "audio.ogg",
                self.settings,
                content_type=content_type or "audio/ogg",
            )
        except MediaToolError as exc:
            return CommandResult(
                handled=True,
                reason="media_error",
                text=f"{self._pool_phrase(chat_id, 'generic_error')} ({exc})",
                is_admin=is_admin,
            )
        return CommandResult(
            handled=True,
            text=f"Transcripción:\n{transcript}",
            is_admin=is_admin,
        )

    def _cmd_resumen(self, chat_id: str, args: str, is_admin: bool) -> CommandResult:
        limit = 40
        if args.strip().isdigit():
            limit = int(args.strip())
        res = summarize_chat_in_persona(self.agent, chat_id=chat_id, limit=limit)
        return CommandResult(handled=True, text=res.text, is_admin=is_admin)

    def _cmd_anunciar(self, chat_id: str, args: str, is_admin: bool) -> CommandResult:
        if not args.strip():
            return CommandResult(
                handled=True,
                reason="invalid_args",
                text="Escribí el mensaje del anuncio (ej. !anunciar torneo ARAM hoy 22hs).",
                is_admin=is_admin,
            )
        target_chat = self.settings.general_group_id.strip() or chat_id
        ann = self.agent.announce(
            AnnouncementRequest(
                chat_id=target_chat,
                kind="broadcast",
                payload={"mensaje": args.strip()},
            )
        )
        valid_sid, _ = self.agent._validate_sticker_id(ann.sticker_id)
        outbox = self.events.enqueue_outbox(
            target_chat_id=target_chat,
            kind="broadcast",
            text=ann.text,
            sticker_id=valid_sid,
            sticker_url=f"/v1/stickers/{valid_sid}" if valid_sid else None,
        )
        return CommandResult(
            handled=True,
            text=f"Anuncio encolado (#{outbox.outbox_id}) para {target_chat}:\n{ann.text}",
            is_admin=is_admin,
            enqueued_outbox_id=outbox.outbox_id,
        )

    def _cmd_silence(self, chat_id: str, silenced: bool, is_admin: bool) -> CommandResult:
        self.access.set_general_silenced(silenced)
        cat = "bot_silenced" if silenced else "bot_activated"
        return CommandResult(
            handled=True,
            text=self._pool_phrase(chat_id, cat),
            is_admin=is_admin,
        )

    def _cmd_stats(self, is_admin: bool) -> CommandResult:
        usage = self.agent.memory.get_usage_stats()
        pending_events = len(self.events.list_upcoming(limit=100))
        pending_outbox = len(self.events.list_pending_outbox(limit=100))
        silenced = "SÍ" if self.access.is_general_silenced() else "NO"
        ops_str = ", ".join(f"{k}={v}" for k, v in sorted(usage.by_operation.items())) or "ninguna"
        n_admins = len(self.access.list_all_admins())
        lines = [
            f"Stats {self.settings.target_person_name}:",
            f"- Llamadas LLM: {usage.total_calls} ({ops_str})",
            f"- Tokens: in={usage.total_input_tokens:,} | out={usage.total_output_tokens:,}",
            f"- Eventos/recordatorios pendientes: {pending_events} | Outbox: {pending_outbox}",
            f"- Grupo General silenciado: {silenced} | Admins: {n_admins}",
        ]
        return CommandResult(handled=True, text="\n".join(lines), is_admin=is_admin)

    def process_due_schedules(self, now: datetime | None = None) -> list[OutboxMessage]:
        """Dispara eventos/recordatorios vencidos redactándolos en personaje hacia la outbox."""
        due_items = self.events.pop_due_items(now=now)
        enqueued: list[OutboxMessage] = []
        for item in due_items:
            ann = self.agent.announce(
                AnnouncementRequest(
                    chat_id=item.target_chat_id,
                    kind=item.kind,
                    payload={"titulo": item.title, "fecha": item.scheduled_at.isoformat()},
                )
            )
            valid_sid, _ = self.agent._validate_sticker_id(ann.sticker_id)
            msg = self.events.enqueue_outbox(
                target_chat_id=item.target_chat_id,
                kind=item.kind,
                text=ann.text or item.title,
                sticker_id=valid_sid,
                sticker_url=f"/v1/stickers/{valid_sid}" if valid_sid else None,
                now=now,
            )
            enqueued.append(msg)
        return enqueued
