"""Cliente HTTP liviano para Evolution API v2 (envío de texto, stickers, audios y grupos)."""

from __future__ import annotations

import base64
from typing import Any

import httpx


class EvolutionClientError(RuntimeError):
    """Error al comunicarse con la instancia local de Evolution API."""


class EvolutionClient:
    """Wrapper mínimo sobre la API REST de Evolution API v2."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        instance: str,
        timeout_seconds: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self.instance = instance.strip()
        self.timeout_seconds = timeout_seconds
        self._http = http_client

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url and self.api_key and self.instance)

    def _headers(self) -> dict[str, str]:
        return {
            "apikey": self.api_key,
            "Content-Type": "application/json",
        }

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        if self._http is not None:
            resp = self._http.request(
                method,
                url,
                headers=self._headers(),
                params=params,
                json=json_body,
            )
        else:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.request(
                    method,
                    url,
                    headers=self._headers(),
                    params=params,
                    json=json_body,
                )
        if resp.status_code >= 400:
            raise EvolutionClientError(
                f"Evolution API error {resp.status_code} en {path}: {resp.text[:300]}"
            )
        return resp.json() if resp.content else {}

    def create_instance(self, webhook_url: str = "") -> dict[str, Any]:
        payload: dict[str, Any] = {
            "instanceName": self.instance,
            "qrcode": True,
            "integration": "WHATSAPP-BAILEYS",
        }
        if webhook_url.strip():
            payload["webhook"] = {
                "enabled": True,
                "url": webhook_url.strip(),
                "byEvents": False,
                "base64": False,
                "events": [
                    "MESSAGES_UPSERT",
                    "GROUP_PARTICIPANTS_UPDATE",
                    "CONNECTION_UPDATE",
                ],
            }
        return self._request("POST", "/instance/create", json_body=payload)

    def send_presence(
        self,
        remote_jid: str,
        presence: str = "composing",
        delay_ms: int = 1200,
    ) -> None:
        try:
            self._request(
                "POST",
                f"/chat/sendPresence/{self.instance}",
                json_body={"number": remote_jid, "presence": presence, "delay": delay_ms},
            )
        except Exception:
            # Presencia ("escribiendo...") es opcional; nunca debe frenar una respuesta
            pass

    def send_text(
        self,
        remote_jid: str,
        text: str,
        quoted_key: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"number": remote_jid, "text": text}
        if quoted_key:
            payload["quoted"] = {"key": quoted_key}
        return self._request("POST", f"/message/sendText/{self.instance}", json_body=payload)

    def send_sticker_bytes(self, remote_jid: str, webp_bytes: bytes) -> dict[str, Any]:
        b64 = base64.b64encode(webp_bytes).decode("ascii")
        payload = {
            "number": remote_jid,
            "sticker": b64,
        }
        return self._request("POST", f"/message/sendSticker/{self.instance}", json_body=payload)

    def send_audio_bytes(self, remote_jid: str, audio_bytes: bytes) -> dict[str, Any]:
        b64 = base64.b64encode(audio_bytes).decode("ascii")
        payload = {
            "number": remote_jid,
            "audio": b64,
        }
        return self._request(
            "POST",
            f"/message/sendWhatsAppAudio/{self.instance}",
            json_body=payload,
        )

    def fetch_all_groups(self) -> list[dict[str, Any]]:
        data = self._request(
            "GET",
            f"/group/fetchAllGroups/{self.instance}",
            params={"getParticipants": "false"},
        )
        return data if isinstance(data, list) else []

    def fetch_group_participants(self, group_jid: str) -> list[str]:
        data = self._request(
            "GET",
            f"/group/participants/{self.instance}",
            params={"groupJid": group_jid},
        )
        participants = data.get("participants", []) if isinstance(data, dict) else []
        jids: list[str] = []
        for p in participants:
            if isinstance(p, dict):
                # Guardar tanto id (@lid) como phoneNumber (@s.whatsapp.net) para grupos y privados
                for field in ("id", "phoneNumber", "lid", "jid"):
                    val = p.get(field)
                    if isinstance(val, str) and val.strip():
                        jids.append(val.strip())
            elif isinstance(p, str) and p.strip():
                jids.append(p.strip())
        return list(dict.fromkeys(jids))

    def download_media_base64(self, message_data: dict[str, Any]) -> tuple[bytes, str]:
        """Descarga la media de un mensaje (o mensaje citado) vía Evolution API."""
        data = self._request(
            "POST",
            f"/chat/getBase64FromMediaMessage/{self.instance}",
            json_body={"message": message_data, "convertToMp4": False},
        )
        raw_b64 = str(data.get("base64") or "")
        if "," in raw_b64 and raw_b64.startswith("data:"):
            raw_b64 = raw_b64.split(",", 1)[1]
        if not raw_b64:
            raise EvolutionClientError("Evolution API no devolvió contenido base64 para la media.")
        mimetype = str(data.get("mimetype") or "application/octet-stream")
        return base64.b64decode(raw_b64), mimetype
