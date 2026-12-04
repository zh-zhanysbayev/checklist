"""Скилл-проверяльщик: документы + промпт из SKILL.md -> Gemini -> Markdown-таблица.

Запуск:
    python run_check.py                  # проверит doc1.txt и doc2.txt
    python run_check.py my_text.txt      # проверит указанные файлы

Нужен ключ GOOGLE_API_KEY (в переменной окружения или в файле .env рядом со скриптом).
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent
SKILL_PATH = ROOT / "SKILL.md"
DEFAULT_DOCS = ("doc1.txt", "doc2.txt")
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
STATUS_LABELS = {"pass": "✅ Пройден", "fail": "❌ Ошибка"}


def checklist_titles(skill: str) -> dict[int, str]:
    """Названия пунктов из строк вида «1. **Название** — описание» в SKILL.md."""
    titles = {int(n): title for n, title in re.findall(r"^(\d+)\. \*\*(.+?)\*\*", skill, re.MULTILINE)}
    if not titles:
        raise ValueError("в SKILL.md не найден чек-лист")
    return titles


def parse_report(text: str | None, titles: dict[int, str]) -> dict[int, tuple[str, str]]:
    """JSON ответа модели -> {номер пункта: (статус, комментарий)}. Неполный ответ — ошибка."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        raise ValueError("модель не вернула JSON")
    report = {}
    for item in json.loads(match.group(0)).get("items", []):
        if item.get("status") in STATUS_LABELS:
            report[item.get("n")] = (item["status"], " ".join(str(item.get("comment", "")).split()))
    missing = sorted(set(titles) - set(report))
    if missing:
        raise ValueError(f"в ответе нет оценки пунктов: {missing}")
    return report


def to_markdown(name: str, titles: dict[int, str], report: dict[int, tuple[str, str]]) -> str:
    """Таблица и итог. Итог считает код: любая ошибка — документ не прошёл проверку."""
    lines = [f"### {name}", "", "| № | Пункт | Результат | Комментарий |", "|---|---|---|---|"]
    for number, title in sorted(titles.items()):
        status, comment = report[number]
        lines.append(f"| {number} | {title} | {STATUS_LABELS[status]} | {comment.replace('|', '/')} |")
    failed = sum(report[number][0] == "fail" for number in titles)
    verdict = f"не пройдена, ошибок по пунктам: {failed}" if failed else "пройдена"
    lines += ["", f"**Итог:** проверка {verdict}."]
    return "\n".join(lines)


def check(client: OpenAI, model: str, skill: str, document: str) -> str | None:
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[{"role": "system", "content": skill}, {"role": "user", "content": document}],
    )
    return response.choices[0].message.content


def main(paths: list[str]) -> int:
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("Не задан GOOGLE_API_KEY (переменная окружения или .env)", file=sys.stderr)
        return 1
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    skill = SKILL_PATH.read_text(encoding="utf-8")
    titles = checklist_titles(skill)
    client = OpenAI(api_key=api_key, base_url=BASE_URL, timeout=90.0, max_retries=3)
    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)

    failures = 0
    for name in paths or DEFAULT_DOCS:
        path = Path(name) if Path(name).is_absolute() else ROOT / name
        try:
            document = path.read_text(encoding="utf-8")
            print(to_markdown(path.name, titles, parse_report(check(client, model, skill, document), titles)))
            print()
        except Exception as error:  # проблема с одним документом не должна отменять остальные
            failures += 1
            print(f"{path.name}: проверить не удалось: {error}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
