"""
ШАГ 7 ПАЙПЛАЙНА — публикация обновлённой базы Neo4j на Hugging Face
(dataset OlegChausov/drug-llm-storage).

Порядок: остановить Neo4j → скопировать storage/neo4j_data → запустить Neo4j
→ залить копию. Заливать живой каталог нельзя: в датасет попадут
недописанные transaction-логи.

Загружает ТОЛЬКО подпапку neo4j_data, остальное (qdrant) не трогает.

    python Data_making/upload_neo4j_hf.py --src backend_export/neo4j_data
    python Data_making/upload_neo4j_hf.py --src backend_export/neo4j_data --prune

--prune удаляет из репозитория файлы neo4j_data/*, которых нет в источнике
(зеркалирование). Без флага — только добавление/обновление.
"""
import argparse
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from huggingface_hub import HfApi  # noqa: E402

REPO_ID = os.getenv("HF_REPO_ID", "OlegChausov/drug-llm-storage")
REPO_TYPE = "dataset"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="backend_export/neo4j_data",
                    help="локальная папка с данными Neo4j")
    ap.add_argument("--path-in-repo", default="neo4j_data")
    ap.add_argument("--prune", action="store_true",
                    help="удалить из репозитория файлы, которых нет локально")
    args = ap.parse_args()

    src = Path(args.src)
    if not src.is_absolute():
        src = ROOT / src
    if not src.exists():
        print(f"🛑 Нет папки: {src}")
        sys.exit(1)

    files = [p for p in src.rglob("*") if p.is_file()]
    size_mb = sum(p.stat().st_size for p in files) / 1024 / 1024
    print(f"Источник : {src}")
    print(f"Файлов   : {len(files)}  ({size_mb:.1f} MB)")
    print(f"Репозиторий: {REPO_ID} ({REPO_TYPE}) → {args.path_in_repo}/\n")

    token = os.getenv("HF_TOKEN")
    if not token:
        print("🛑 HF_TOKEN не найден в .env")
        sys.exit(1)

    api = HfApi(token=token)
    who = api.whoami()
    print(f"✅ Авторизация: {who.get('name')}\n")

    api.create_repo(repo_id=REPO_ID, repo_type=REPO_TYPE, exist_ok=True)

    # --prune: зеркалирование. delete_patterns у upload_folder ненадёжен — он
    # не удаляет ЧАСТЬ вложенных файлов старой базы (проверено на реальном
    # аплоаде: оставались transactions/neo4j/neostore.transaction.db.1 и
    # checkpoint.1, 268 MB). Это не просто мусор: устаревший transaction log
    # Neo4j при восстановлении из датасета может попытаться проиграть.
    # Поэтому разницу считаем сами и удаляем явно.
    if args.prune:
        local_paths = {
            f"{args.path_in_repo}/" + p.relative_to(src).as_posix() for p in files
        }
        stale = []
        try:
            info = api.repo_info(repo_id=REPO_ID, repo_type=REPO_TYPE, files_metadata=True)
            remote = {s.rfilename for s in info.siblings
                      if s.rfilename.startswith(args.path_in_repo + "/")}
            stale = sorted(remote - local_paths)
        except Exception as e:
            print(f"⚠ не удалось прочитать листинг репозитория: {e}")

        if stale:
            print(f"🗑 Устаревшие файлы в репозитории: {len(stale)}")
            for name in stale[:10]:
                print(f"   {name}")
            api.delete_files(
                repo_id=REPO_ID,
                repo_type=REPO_TYPE,
                delete_patterns=stale,
                commit_message=(
                    f"{args.path_in_repo}: удалены устаревшие файлы ({len(stale)})"
                ),
            )
        else:
            print("🗑 Устаревших файлов нет")

    print("Загрузка... (516 MB, обычно 5–20 минут)\n")
    api.upload_folder(
        folder_path=str(src),
        path_in_repo=args.path_in_repo,
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        ignore_patterns=["*.log"],
        commit_message=f"Neo4j: обновлённый граф ({len(files)} файлов)",
    )

    print(f"\n✅ Готово: https://huggingface.co/datasets/{REPO_ID}/tree/main/{args.path_in_repo}")

    try:
        info = api.repo_info(repo_id=REPO_ID, repo_type=REPO_TYPE, files_metadata=True)
        n = sum(1 for s in info.siblings if s.rfilename.startswith(args.path_in_repo + "/"))
        total = sum((s.size or 0) for s in info.siblings
                    if s.rfilename.startswith(args.path_in_repo + "/")) / 1024 / 1024
        print(f"   На HF сейчас: {n} файлов, {total:.1f} MB в {args.path_in_repo}/")
    except Exception as e:
        print(f"   (проверка листинга не удалась: {e})")


if __name__ == "__main__":
    main()
