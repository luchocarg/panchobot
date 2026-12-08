"""CLI de utilidad para vincular y administrar la instancia de Evolution API."""

from __future__ import annotations

import argparse
import json

from panchobot.bridge.evolution import EvolutionClient
from panchobot.commands.access import AccessController
from panchobot.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Utilidades CLI del puente Evolution API.")
    parser.add_argument(
        "--create-instance",
        action="store_true",
        help="Crea la instancia WhatsApp en Evolution API y devuelve datos para el QR.",
    )
    parser.add_argument(
        "--webhook-url",
        default="http://host.docker.internal:8000/v1/webhooks/evolution",
        help="URL del webhook FastAPI vista desde Evolution API.",
    )
    parser.add_argument(
        "--list-groups",
        action="store_true",
        help="Lista los grupos unidos con su JID (@g.us) para configurar ADMIN/GENERAL_GROUP_ID.",
    )
    parser.add_argument(
        "--sync-admins",
        action="store_true",
        help="Sincroniza ahora los miembros actuales de ADMIN_GROUP_ID hacia SQLite.",
    )
    args = parser.parse_args()

    settings = get_settings()
    client = EvolutionClient(
        base_url=settings.evolution_api_url,
        api_key=settings.evolution_api_key,
        instance=settings.evolution_instance,
    )
    if not client.is_configured:
        raise SystemExit(
            "Configurá EVOLUTION_API_URL, EVOLUTION_API_KEY y EVOLUTION_INSTANCE en .env."
        )

    if args.create_instance:
        res = client.create_instance(webhook_url=args.webhook_url)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.list_groups:
        groups = client.fetch_all_groups()
        for g in groups:
            print(f"{g.get('id')}  |  {g.get('subject')}  (miembros: {g.get('size', '?')})")
        return

    if args.sync_admins:
        if not settings.admin_group_id.strip():
            raise SystemExit("Definí ADMIN_GROUP_ID en .env antes de ejecutar --sync-admins.")
        members = client.fetch_group_participants(settings.admin_group_id)
        access = AccessController(settings=settings)
        synced, total = access.sync_admin_members(members)
        print(
            json.dumps(
                {
                    "admin_group_id": settings.admin_group_id,
                    "synced_count": synced,
                    "total_admins": total,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    parser.print_help()


if __name__ == "__main__":
    main()
