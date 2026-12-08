"""Aplicación FastAPI desacoplada para panchobot (puente HTTP hacia Fase 2)."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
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
from panchobot.commands.access import AccessController
from panchobot.config import Settings, get_settings
from panchobot.memory.models import UsageStats


def _sticker_url(sticker_id: str | None) -> str | None:
    return f"/v1/stickers/{sticker_id}" if sticker_id else None


def create_app(
    settings: Settings | None = None,
    agent: PanchobotAgent | None = None,
    access_controller: AccessController | None = None,
) -> FastAPI:
    """Factory principal de FastAPI con inyección limpia para producción y tests."""
    cfg = settings or get_settings()
    bot_agent = agent or PanchobotAgent.from_settings(cfg)
    access = access_controller or AccessController(
        settings=cfg,
        db_path=bot_agent.memory.db_path,
    )

    app = FastAPI(
        title="Panchobot API",
        version=panchobot.__version__,
        description="Backend HTTP desacoplado de agente, stickers, memoria y RBAC para WhatsApp.",
    )
    app.state.settings = cfg
    app.state.agent = bot_agent
    app.state.access = access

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
        decision = access.check_chat_reply_allowed(
            chat_id=req.chat_id,
            chat_type=req.chat_type,
            sender_jid=req.sender_jid,
            sender_alias=req.sender_alias,
            is_mentioned=req.is_mentioned,
            explicit_is_admin=req.is_admin,
        )
        if not decision.allowed:
            # Si corresponde aviso 0-token (ej. cooldown), devolverlo sin gastar tokens de LLM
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
                    sticker_id=None,
                    sticker_path=None,
                    sticker_url=None,
                    is_admin=decision.is_admin,
                )
            return ReplyResponse(
                should_reply=False,
                reason=decision.reason,
                is_admin=decision.is_admin,
            )

        resolved_type = access.resolve_chat_type(req.chat_id, req.chat_type)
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
