"""Aplicación FastAPI desacoplada para panchobot (agente, comandos !, tools y scheduler)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse

import panchobot
from panchobot.agent.engine import PanchobotAgent
from panchobot.agent.models import AnnouncementRequest
from panchobot.api.schemas import (
    AdminSyncRequest,
    AdminSyncResponse,
    AnnounceRequest,
    AnnounceResponse,
    ChatMemoryResponse,
    HealthResponse,
    ReplyRequest,
    ReplyResponse,
    SilenceRequest,
    SilenceResponse,
)
from panchobot.bridge.aliases import JidAliasMapper
from panchobot.bridge.evolution import EvolutionClient
from panchobot.bridge.handler import EvolutionWebhookHandler
from panchobot.commands.access import AccessController, ChatType
from panchobot.commands.router import CommandRouter
from panchobot.config import Settings, get_settings
from panchobot.memory.models import UsageStats
from panchobot.tools.events import EventReminderStore, OutboxMessage, ScheduledItem
from panchobot.tools.media import TempMediaStore

logger = logging.getLogger(__name__)


def _sticker_url(sticker_id: str | None) -> str | None:
    return f"/v1/stickers/{sticker_id}" if sticker_id else None


def create_app(
    settings: Settings | None = None,
    agent: PanchobotAgent | None = None,
    access_controller: AccessController | None = None,
    event_store: EventReminderStore | None = None,
    media_store: TempMediaStore | None = None,
    command_router: CommandRouter | None = None,
    evolution_client: EvolutionClient | None = None,
    enable_scheduler: bool = True,
    scheduler_interval_seconds: float = 30.0,
) -> FastAPI:
    """Factory principal de FastAPI con inyección limpia para producción y tests."""
    cfg = settings or get_settings()
    bot_agent = agent or PanchobotAgent.from_settings(cfg)
    access = access_controller or AccessController(
        settings=cfg,
        db_path=bot_agent.memory.db_path,
    )
    events = event_store or EventReminderStore(db_path=bot_agent.memory.db_path)
    temp_media = media_store or TempMediaStore(base_dir=cfg.store_dir / "tmp_media")
    router = command_router or CommandRouter(
        settings=cfg,
        agent=bot_agent,
        access=access,
        events=events,
        media_store=temp_media,
    )
    evo_client = evolution_client or EvolutionClient(
        base_url=cfg.evolution_api_url,
        api_key=cfg.evolution_api_key,
        instance=cfg.evolution_instance,
    )
    alias_mapper = JidAliasMapper(cfg.store_dir / "jid_aliases.json")
    webhook_handler = EvolutionWebhookHandler(
        settings=cfg,
        agent=bot_agent,
        access=access,
        router=router,
        events=events,
        media_store=temp_media,
        evolution=evo_client,
        alias_mapper=alias_mapper,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # Sincronización best-effort del Grupo Admin al arrancar FastAPI
        if cfg.admin_group_id.strip() and evo_client.is_configured:
            try:
                members = await asyncio.to_thread(
                    evo_client.fetch_group_participants,
                    cfg.admin_group_id,
                )
                synced, total = access.sync_admin_members(members)
                logger.info(
                    "Auto-sync inicial del Grupo Admin: %d miembros (%d admins totales).",
                    synced,
                    total,
                )
            except Exception as exc:
                logger.warning(
                    "Auto-sync inicial de admins omitido (%s: %s).",
                    type(exc).__name__,
                    exc,
                )

        task: asyncio.Task[None] | None = None
        if enable_scheduler:
            async def _scheduler_loop() -> None:
                while True:
                    await asyncio.sleep(scheduler_interval_seconds)
                    try:
                        router.process_due_schedules()
                        webhook_handler.deliver_pending_outbox()
                    except Exception:
                        pass

            task = asyncio.create_task(_scheduler_loop())
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    app = FastAPI(
        title="Panchobot API",
        version=panchobot.__version__,
        description="Backend HTTP desacoplado de agente, comandos !, stickers, memoria y RBAC.",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.agent = bot_agent
    app.state.access = access
    app.state.events = events
    app.state.media_store = temp_media
    app.state.router = router
    app.state.webhook_handler = webhook_handler

    def _command_result_to_reply(cmd_res) -> ReplyResponse:
        sid = cmd_res.sticker_id
        valid_sid, stk_path = bot_agent._validate_sticker_id(sid)
        return ReplyResponse(
            should_reply=cmd_res.should_reply,
            reason=cmd_res.reason,
            text=cmd_res.text,
            sticker_id=valid_sid,
            sticker_path=stk_path,
            sticker_url=_sticker_url(valid_sid),
            media_url=cmd_res.media_url,
            media_type=cmd_res.media_type,
            is_admin=cmd_res.is_admin,
            enqueued_outbox_id=cmd_res.enqueued_outbox_id,
        )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        stickers_count = (
            bot_agent.sticker_catalog.unique_stickers
            if bot_agent.sticker_catalog is not None
            else 0
        )
        return HealthResponse(
            version=panchobot.__version__,
            llm_provider=cfg.llm_provider,
            active_chat_model=cfg.active_chat_model,
            target_person_name=cfg.target_person_name,
            stickers_cataloged=stickers_count,
            rag_turns=len(bot_agent.style_rag.records),
            general_silenced=access.is_general_silenced(),
            synced_admins=len(access.list_synced_admins()),
        )

    @app.post("/v1/reply", response_model=ReplyResponse)
    def reply(req: ReplyRequest) -> ReplyResponse:
        # 1. Comandos explícitos (!...) primero: 0 tokens en routing y control de permisos
        cmd_res = router.dispatch(
            chat_id=req.chat_id,
            chat_type=req.chat_type,
            sender_alias=req.sender_alias,
            sender_jid=req.sender_jid,
            explicit_is_admin=req.is_admin,
            message=req.message,
            now=req.timestamp,
        )
        if cmd_res.handled:
            return _command_result_to_reply(cmd_res)

        # 2. Chat conversacional normal
        decision = access.check_chat_reply_allowed(
            chat_id=req.chat_id,
            chat_type=req.chat_type,
            sender_jid=req.sender_jid,
            sender_alias=req.sender_alias,
            is_mentioned=req.is_mentioned,
            explicit_is_admin=req.is_admin,
        )
        resolved_type = access.resolve_chat_type(req.chat_id, req.chat_type)
        if not decision.allowed:
            if resolved_type != "private":
                bot_agent.memory.add_message(
                    chat_id=req.chat_id,
                    sender_alias=req.sender_alias,
                    text=req.message,
                    is_bot=False,
                    timestamp=req.timestamp,
                )
            if decision.notify_phrase_category is not None:
                ann = bot_agent.announce(
                    AnnouncementRequest(
                        chat_id=req.chat_id,
                        kind="tool_result",
                        phrase_category=decision.notify_phrase_category,
                    )
                )
                return ReplyResponse(
                    should_reply=True,
                    reason=decision.reason,
                    text=ann.text,
                    is_admin=decision.is_admin,
                )
            return ReplyResponse(
                should_reply=False,
                reason=decision.reason,
                is_admin=decision.is_admin,
            )

        is_group = resolved_type != "private"
        turn_res = bot_agent.reply(
            chat_id=req.chat_id,
            sender_alias=req.sender_alias,
            message=req.message,
            is_group=is_group,
            timestamp=req.timestamp,
            extract_memory=req.extract_memory,
        )
        sid = turn_res.response.sticker_id
        return ReplyResponse(
            should_reply=True,
            reason="ok",
            text=turn_res.response.text,
            sticker_id=sid,
            sticker_path=turn_res.sticker_path,
            sticker_url=_sticker_url(sid),
            is_admin=decision.is_admin,
        )

    @app.post("/v1/command/media", response_model=ReplyResponse)
    async def command_with_media(
        chat_id: Annotated[str, Form()],
        message: Annotated[str, Form()],
        file: Annotated[UploadFile, File()],
        chat_type: Annotated[ChatType, Form()] = "general_group",
        sender_alias: Annotated[str, Form()] = "Persona_A",
        sender_jid: Annotated[str, Form()] = "",
        is_admin: Annotated[bool, Form()] = False,
    ) -> ReplyResponse:
        """Ejecuta comandos con adjunto (!sticker o !transcribir) recibiendo multipart/form-data."""
        raw_bytes = await file.read()
        cmd_res = router.dispatch(
            chat_id=chat_id,
            chat_type=chat_type,
            sender_alias=sender_alias,
            sender_jid=sender_jid,
            explicit_is_admin=is_admin,
            message=message,
            media_bytes=raw_bytes,
            media_filename=file.filename or "",
            media_content_type=file.content_type or "",
        )
        if not cmd_res.handled:
            raise HTTPException(status_code=400, detail="Comando con media no reconocido.")
        return _command_result_to_reply(cmd_res)

    @app.get("/v1/media/{media_id}")
    def get_generated_media(media_id: str) -> FileResponse:
        item = temp_media.get(media_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Archivo temporal no encontrado.")
        return FileResponse(path=item.path, media_type=item.media_type, filename=item.filename)

    @app.post("/v1/announce", response_model=AnnounceResponse)
    def announce(req: AnnounceRequest) -> AnnounceResponse:
        ann = bot_agent.announce(
            AnnouncementRequest(
                chat_id=req.target_chat_id,
                kind=req.kind,
                phrase_category=req.phrase_category,
                payload=req.payload,
            )
        )
        valid_sid, stk_path = bot_agent._validate_sticker_id(ann.sticker_id)
        return AnnounceResponse(
            target_chat_id=req.target_chat_id,
            text=ann.text,
            sticker_id=valid_sid,
            sticker_path=stk_path,
            sticker_url=_sticker_url(valid_sid),
        )

    @app.post("/v1/admin/sync", response_model=AdminSyncResponse)
    def sync_admins(req: AdminSyncRequest) -> AdminSyncResponse:
        if cfg.admin_group_id and req.admin_group_id:
            if req.admin_group_id.strip().lower() != cfg.admin_group_id.strip().lower():
                raise HTTPException(
                    status_code=403,
                    detail="admin_group_id no coincide con el configurado en el servidor.",
                )
        synced_count, total_admins = access.sync_admin_members(req.member_jids)
        return AdminSyncResponse(
            synced_count=synced_count,
            total_admins=total_admins,
            owner_included=bool(cfg.owner_jid.strip()),
        )

    @app.post("/v1/admin/silence", response_model=SilenceResponse)
    def set_silence(req: SilenceRequest) -> SilenceResponse:
        state = access.set_general_silenced(req.silenced)
        category = "bot_silenced" if state else "bot_activated"
        ann = bot_agent.announce(
            AnnouncementRequest(
                chat_id=cfg.general_group_id or "general",
                kind="tool_result",
                phrase_category=category,
            )
        )
        return SilenceResponse(
            general_silenced=state,
            confirmation_text=ann.text,
        )

    @app.get("/v1/stickers/{sticker_id}")
    def get_sticker(sticker_id: str) -> FileResponse:
        valid_sid, stk_path_str = bot_agent._validate_sticker_id(sticker_id)
        if valid_sid is None or stk_path_str is None:
            raise HTTPException(status_code=404, detail="Sticker no encontrado en el catálogo.")
        stk_path = Path(stk_path_str)
        if not stk_path.exists() or not stk_path.is_file():
            raise HTTPException(status_code=404, detail="Archivo de sticker faltante en disco.")
        return FileResponse(
            path=stk_path,
            media_type="image/webp",
            filename=stk_path.name,
        )

    @app.get("/v1/events", response_model=list[ScheduledItem])
    def list_events(chat_id: str | None = None, limit: int = 20) -> list[ScheduledItem]:
        return events.list_upcoming(target_chat_id=chat_id, limit=limit)

    @app.post("/v1/scheduler/tick", response_model=list[OutboxMessage])
    def trigger_scheduler_tick() -> list[OutboxMessage]:
        fired = router.process_due_schedules()
        webhook_handler.deliver_pending_outbox()
        return fired

    @app.post("/v1/webhooks/evolution")
    def evolution_webhook(
        payload: dict[str, Any],
        x_webhook_secret: Annotated[str | None, Header()] = None,
    ) -> dict[str, object]:
        """Recibe webhooks de Evolution API v2 (mensajes y cambios del Grupo Admin)."""
        expected = cfg.evolution_webhook_secret.strip()
        if expected and x_webhook_secret != expected:
            raise HTTPException(status_code=401, detail="Webhook secret inválido.")
        return webhook_handler.handle_webhook(payload)

    @app.get("/v1/outbox", response_model=list[OutboxMessage])
    def list_outbox(limit: int = 50) -> list[OutboxMessage]:
        return events.list_pending_outbox(limit=limit)

    @app.post("/v1/outbox/{outbox_id}/ack")
    def ack_outbox(outbox_id: int) -> dict[str, object]:
        ok = events.ack_outbox(outbox_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Mensaje de outbox no encontrado.")
        return {"outbox_id": outbox_id, "delivered": True}

    @app.get("/v1/memory/{chat_id}", response_model=ChatMemoryResponse)
    def get_memory(chat_id: str, limit: int = 20) -> ChatMemoryResponse:
        return ChatMemoryResponse(
            chat_id=chat_id,
            recent_messages=bot_agent.memory.get_recent_messages(chat_id, limit=limit),
            facts=bot_agent.memory.list_facts(chat_id, limit=50),
        )

    @app.delete("/v1/memory/{chat_id}/history")
    def clear_history(chat_id: str) -> dict[str, object]:
        deleted = bot_agent.memory.clear_chat_history(chat_id)
        return {"chat_id": chat_id, "deleted_messages": deleted}

    @app.get("/v1/stats", response_model=UsageStats)
    def get_stats() -> UsageStats:
        return bot_agent.memory.get_usage_stats()

    return app
