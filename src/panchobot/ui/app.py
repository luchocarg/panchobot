"""Chat web local en Streamlit para probar Panchobot con stickers .webp reales y debug."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from panchobot.agent.engine import PanchobotAgent
from panchobot.agent.models import AgentTurnResult, AnnouncementRequest
from panchobot.config import get_settings
from panchobot.ui.helpers import render_sticker_html


@st.cache_resource
def _load_agent() -> PanchobotAgent:
    settings = get_settings()
    return PanchobotAgent.from_settings(settings)


def _resolve_sticker_path(agent: PanchobotAgent, sticker_id: str | None) -> Path | None:
    if not sticker_id:
        return None
    _, path_str = agent._validate_sticker_id(sticker_id)
    return Path(path_str) if path_str else None


def main() -> None:
    st.set_page_config(
        page_title="Panchobot — Laboratorio Fase 1",
        page_icon="🤖",
        layout="wide",
    )

    agent = _load_agent()
    target_name = agent.settings.target_person_name

    st.title(f"💬 {target_name} — Chat Local de Pruebas (Fase 1)")
    st.caption(
        "Simulá chats 1 a 1 o grupales, visualizá stickers .webp reales (estáticos y animados) "
        "e inspeccioná RAG, memoria persistente y capa de anuncios en personaje."
    )

    with st.sidebar:
        st.header("Configuración de sesión")
        chat_id = st.text_input("Chat ID", value="lab_grupo_general")
        is_group = st.toggle("Modo grupo", value=True)
        sender_alias = st.selectbox(
            "Hablando como (alias)",
            options=["Persona_A", "Persona_B", "Persona_C", "Admin_1"],
            index=0,
        )
        extract_memory = st.toggle("Extraer memoria a largo plazo", value=True)

        col_a, col_b = st.columns(2)
        if col_a.button("Limpiar historial", use_container_width=True):
            agent.memory.clear_chat_history(chat_id)
            st.session_state.pop("last_turn_result", None)
            st.rerun()
        if col_b.button("Recargar perfil", use_container_width=True):
            st.cache_resource.clear()
            st.rerun()

        st.divider()
        st.subheader("Probar capa de voz (avisos)")
        announce_mode = st.selectbox(
            "Tipo de prueba",
            options=[
                "Pool 0-token: !sticker listo",
                "Pool 0-token: permiso denegado",
                "Pool 0-token: !sorteo",
                "Flash-Lite: recordatorio con contexto",
                "Flash-Lite: evento del grupo",
            ],
        )
        announce_detail = st.text_input(
            "Detalle / resultado",
            value="Asado el viernes a las 21hs",
        )
        if st.button("Disparar aviso en personaje", use_container_width=True):
            if announce_mode == "Pool 0-token: !sticker listo":
                req = AnnouncementRequest(
                    chat_id=chat_id,
                    kind="tool_result",
                    phrase_category="sticker_done",
                )
            elif announce_mode == "Pool 0-token: permiso denegado":
                req = AnnouncementRequest(
                    chat_id=chat_id,
                    kind="tool_result",
                    phrase_category="permission_denied",
                )
            elif announce_mode == "Pool 0-token: !sorteo":
                req = AnnouncementRequest(
                    chat_id=chat_id,
                    kind="tool_result",
                    phrase_category="sorteo_intro",
                    payload={"result": announce_detail or "Opción 1"},
                )
            elif announce_mode == "Flash-Lite: recordatorio con contexto":
                req = AnnouncementRequest(
                    chat_id=chat_id,
                    kind="reminder",
                    payload={"recordatorio": announce_detail},
                )
            else:
                req = AnnouncementRequest(
                    chat_id=chat_id,
                    kind="event",
                    payload={"evento": announce_detail},
                )

            try:
                ann = agent.announce(req)
                agent.memory.add_message(
                    chat_id=chat_id,
                    sender_alias=target_name,
                    text=ann.text or "",
                    sticker_id=ann.sticker_id,
                    is_bot=True,
                )
                st.success(f"Aviso generado ({ann.reasoning or 'Flash-Lite'})")
                st.rerun()
            except Exception as exc:
                st.error(f"Error al generar aviso: {exc}")

        st.divider()
        usage = agent.memory.get_usage_stats()
        st.subheader("Consumo registrado")
        st.metric("Llamadas LLM", usage.total_calls)
        st.caption(
            f"Tokens in: {usage.total_input_tokens:,} | out: {usage.total_output_tokens:,}"
        )

    chat_col, debug_col = st.columns([3, 2], gap="large")

    with chat_col:
        history = agent.memory.get_recent_messages(chat_id, limit=40)
        for msg in history:
            role = "assistant" if msg.is_bot else "user"
            with st.chat_message(role):
                st.markdown(f"**{msg.sender_alias}**")
                if msg.text:
                    st.write(msg.text)
                if msg.sticker_id:
                    stk_path = _resolve_sticker_path(agent, msg.sticker_id)
                    if stk_path is not None:
                        st.markdown(
                            render_sticker_html(stk_path, alt_text=msg.sticker_id, size_px=150),
                            unsafe_allow_html=True,
                        )
                    st.caption(f"Sticker: `{msg.sticker_id}`")

        prompt = st.chat_input(f"Escribile a {target_name} como {sender_alias}...")
        if prompt:
            with st.spinner(f"{target_name} está escribiendo..."):
                try:
                    turn_result = agent.reply(
                        chat_id=chat_id,
                        sender_alias=sender_alias,
                        message=prompt,
                        is_group=is_group,
                        extract_memory=extract_memory,
                    )
                    st.session_state["last_turn_result"] = turn_result
                    st.rerun()
                except Exception as exc:
                    st.error(f"Error llamando a Gemini API: {exc}")

    with debug_col:
        st.subheader("🔍 Panel de Depuración")
        tab_rag, tab_mem, tab_stk = st.tabs(["RAG Estilo", "Memoria SQLite", "Stickers"])
        last_res: AgentTurnResult | None = st.session_state.get("last_turn_result")

        with tab_rag:
            if last_res and last_res.response.reasoning:
                st.info(f"**Reasoning:** {last_res.response.reasoning}")
            if last_res and last_res.retrieved_examples:
                for idx, ex in enumerate(last_res.retrieved_examples, start=1):
                    with st.expander(
                        f"#{idx} ({ex.chat_id}) — score {ex.score}",
                        expanded=(idx <= 2),
                    ):
                        st.code(ex.context_text, language="text")
                        st.markdown(
                            f"**Real:** {ex.target_text or '(solo sticker)'} "
                            f"| sticker: `{ex.sticker_id}`"
                        )
            else:
                st.caption("Enviá un mensaje para ver los ejemplos reales recuperados por RAG.")

        with tab_mem:
            if last_res and last_res.extracted_facts:
                st.success("Hechos recién extraídos:")
                for ef in last_res.extracted_facts:
                    st.markdown(f"- {ef}")
            all_facts = agent.memory.list_facts(chat_id, limit=30)
            st.markdown(f"**Hechos persistidos en `{chat_id}` ({len(all_facts)}):**")
            if all_facts:
                for fact in all_facts:
                    st.markdown(f"- **[{fact.subject_alias}]** {fact.content}")
            else:
                st.caption("Todavía no hay recuerdos persistentes guardados para este chat.")

        with tab_stk:
            if last_res and last_res.candidate_stickers:
                for cand in last_res.candidate_stickers:
                    stk_path = _resolve_sticker_path(agent, cand.sticker_id)
                    st.markdown(
                        f"**`{cand.sticker_id}`** — {cand.short_label} "
                        f"({cand.use_count} usos, score `{cand.score}`)"
                    )
                    if stk_path is not None:
                        st.markdown(
                            render_sticker_html(stk_path, alt_text=cand.sticker_id, size_px=96),
                            unsafe_allow_html=True,
                        )
            else:
                st.caption("Enviá un mensaje para ver los stickers candidatos del turno.")


if __name__ == "__main__":
    main()
