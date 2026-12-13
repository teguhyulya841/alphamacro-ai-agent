# Rencana Implementasi Fase 3 (Paket C – H)

- **Paket C (Operasional & CI):**
  - Perbarui `Dockerfile` ke Python 3.13 slim + non-root user + `HEALTHCHECK` ke `/healthz`.
  - Perbarui `docker-compose.yml` dengan menambahkan layanan `bot` (Telegram bot) yang terhubung ke `redis` bersama.
  - Buat `requirements.lock` dari dependensi proyek dan perbarui `.env.example` dengan variabel baru Fase 3 (`API_REQUEST_TIMEOUT_S`, format `API_KEY_HASHES` dengan `:scope:expiry`).
  - Perbarui `.github/workflows/ci.yml` dengan matriks Python 3.12–3.14, service container Redis, batas coverage `--cov-fail-under=80`, dan `pip-audit`.
  - Tambahkan pengujian unit/lifecycle untuk `worker.py` dan `api/server.py`.

- **Paket D (Kontrol Biaya Bot):**
  - Tambahkan `BOT_ALLOW_PUBLIC` (default `true`) dan `BOT_DAILY_QUOTA` di `BotSettings` (`config.py`).
  - Gunakan `RateLimiter` berbasis state backend pada `telegram_bot/handlers.py` untuk menegakkan kuota harian per `user_id`.
  - Catat peringatan log saat `BOT_ALLOW_PUBLIC=true` aktif; terapkan mode *fail-closed* apabila `BOT_ALLOW_PUBLIC=false` dan `allowed_user_ids` kosong.

- **Paket E (Data & Domain):**
  - Buat `src/alphamacro/tools/fred.py` untuk mengambil seri makro Federal Reserve (`CPIAUCSL`, `FEDFUNDS`, `DGS10`) beserta tanggal rilis resmi untuk sitasi terverifikasi, lalu daftarkan ke `engine.py` dan `prompts.py`.
  - Tambahkan konfigurasi `COINGECKO_PLAN` (`demo` | `pro`, default `demo`) di `config.py` dan sesuaikan header (`x-cg-demo-api-key` vs `x-cg-pro-api-key`) serta base URL pada `tools/coingecko.py`.

- **Paket F (Evaluasi Model):**
  - Buat `tests/eval/questions.yaml` (~30 pertanyaan tetap mencakup MACRO, CRYPTO, TECHNICAL, HYBRID, CONVERSATIONAL) beserta ekspektasi kategori, tool, dan skor grounding minimum.
  - Buat `scripts/run_eval.py` (mendukung mode rekaman deterministik untuk CI dan mode live).
  - Buat `.github/workflows/eval.yml` untuk menjalankan evaluasi rekaman di CI dan evaluasi live via `workflow_dispatch`.

- **Paket G (Pembersihan Arsitektur):**
  - Tandai jalur sinkron lama berbasis `requests` pada `tools/coingecko.py` sebagai deprecated (`warnings.warn(..., DeprecationWarning)`).
  - Ekstrak logika presentasi markdown (`render_markdown`) dari `models.py` ke modul baru `src/alphamacro/rendering.py` (pertahankan re-export di `models.py` agar kompatibel mundur).
  - Pecah `engine._arun` menjadi tahap-tahap kecil yang terpisah dan sediakan factory `build_engine(settings)` di `engine.py`.

- **Paket H (Dokumentasi):**
  - Perbarui `README.md`, `CHANGELOG.md`, `docs/ENTERPRISE_READINESS.md`, `CONTRIBUTING.md`, dan `__version__` di `src/alphamacro/__init__.py` menuju rilis `v2.1.0`.