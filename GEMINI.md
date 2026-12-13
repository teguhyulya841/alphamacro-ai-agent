# Aturan Pengembangan AlphaMacro-Crypto

## 1. Standar Kode & Anti-Halusinasi
- Target runtime: Python 3.12+ (gunakan `UTC` dari `datetime`, tipe union `X | None`, dan `StrEnum`).
- Panjang baris maksimal **88 karakter** sesuai konfigurasi `ruff`.
- Dilarang mengarang package, library, fungsi, method, flag CLI, atau parameter API yang belum terpasang di `pyproject.toml` tanpa menambahkannya secara eksplisit.
- Jangan menghapus atau mengubah logika yang sudah lulus tes di luar cakupan paket yang diminta.
- Pertahankan rantai exception (`raise ... from exc`) dan hindari `except Exception: pass` kosong.
- Pastikan seluruh kode dapat diuji tanpa koneksi jaringan eksternal (gunakan dependency injection / stub / `MockTransport`).

## 2. Gerbang Kualitas Wajib (Definition of Done)
Setiap selesai mengerjakan **satu paket**, wajib jalankan perintah berikut di terminal dan pastikan **0 error** sebelum melaporkan selesai:
1. `ruff format src tests`
2. `ruff check src tests`
3. `mypy src tests`
4. `pytest -q`

## 3. Konteks Progres Saat Ini
- Fase 0, Fase 1, Fase 2, Fase 3 Paket A (API & Auth), dan Fase 3 Paket B (Observability `/metrics` & `request_id`) **sudah selesai dan lulus seluruh tes (276 passed)**.
- Jangan menimpa implementasi pada `api/auth.py`, `api/app.py`, `observability.py`, `logging_config.py`, `infra/caching.py`, dan `engine.py` yang sudah berjalan kecuali untuk menambahkan fitur paket berikutnya.