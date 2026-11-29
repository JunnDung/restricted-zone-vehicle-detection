# Contributing to ZoneGuard

Cảm ơn bạn đã quan tâm và đóng góp cho **ZoneGuard** (Restricted Zone Vehicle Detection)!

## Quy trình đóng góp
1. Fork repository và tạo branch mới (ví dụ: `feat/zone-export` hoặc `fix/tracker-id`).
2. Cài đặt môi trường theo hướng dẫn trong `README.md` (`setup.ps1` hoặc `pip install -r requirements.txt`).
3. Chạy bộ kiểm thử hiện có để đảm bảo CI xanh trước khi tạo PR:
   ```bash
   pytest
   ```
4. Mở Pull Request mô tả rõ thay đổi, file ảnh hưởng (`pipeline.py`, `zones.py`, `classification.py`, `store.py`, `web/`) và kết quả kiểm thử.