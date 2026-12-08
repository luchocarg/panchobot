# Panchobot — Puente WhatsApp con Evolution API (Fase 2 / Hito 2.1)

Este directorio levanta únicamente el transporte liviano de WhatsApp (**Evolution API v2** en Docker). Toda la lógica de IA, permisos, comandos `!`, stickers, memoria y *scheduler* vive centralizada en el backend Python (`src/panchobot/`).

## Puesta en marcha paso a paso

### 1. Configurar variables locales del bridge
```bash
cd whatsapp-bridge
cp .env.example .env
# Editá .env y definí EVOLUTION_API_KEY y POSTGRES_PASSWORD
```
En el `.env` de la **raíz del proyecto** configurá los mismos valores:
```env
EVOLUTION_API_URL=http://127.0.0.1:8080
EVOLUTION_API_KEY=<la_misma_clave>
EVOLUTION_INSTANCE=panchobot
API_HOST=0.0.0.0
API_PORT=8000
OWNER_JID=569XXXXXXXX@s.whatsapp.net
```
*(Nota: `API_HOST=0.0.0.0` permite que el contenedor Docker llegue a FastAPI vía `host.docker.internal:8000`.)*

### 2. Levantar Evolution API y el backend FastAPI
```bash
# Terminal 1: Evolution API (Docker)
cd whatsapp-bridge && docker compose up -d

# Terminal 2: Backend Python FastAPI
uv run --no-sync python -m panchobot.api.cli
```

### 3. Crear la instancia y vincular WhatsApp por QR
```bash
uv run --no-sync python -m panchobot.bridge.cli --create-instance
```
Escaneá el QR desde **WhatsApp → Dispositivos vinculados** en el número secundario del bot (o abrí `http://127.0.0.1:8080/manager` con tu `EVOLUTION_API_KEY`).

### 4. Obtener IDs de grupos y sincronizar administradores
```bash
# Listar tus grupos con su JID exacto (@g.us)
uv run --no-sync python -m panchobot.bridge.cli --list-groups
```
Pegá `ADMIN_GROUP_ID` y `GENERAL_GROUP_ID` en el `.env` raíz, reiniciá FastAPI y ejecutá la primera sincronización:
```bash
uv run --no-sync python -m panchobot.bridge.cli --sync-admins
```
A partir de ese momento, cada alta/baja en el **Grupo Admin** se sincroniza automáticamente vía webhook (`GROUP_PARTICIPANTS_UPDATE`).
