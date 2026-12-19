"""
Telegram-бот с короткой памятью (history buffer).

Стек:
  - aiogram 3.x
  - OpenAI Chat Completions через прокси GenAPI, как в VPf05:
      OpenAI(api_key=GENAPI_KEY, base_url=GENAPI_BASE_URL)

Память хранится в оперативке:
  user_id -> список последних N сообщений диалога (user + assistant).

Запуск:
  pip install aiogram openai python-dotenv
  заполните .env (BOT_TOKEN и GENAPI_KEY)
  python bot_short_memory.py
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import Message
from dotenv import load_dotenv
from openai import AsyncOpenAI

# Грузим .env рядом со скриптом, даже если бот запущен из другой папки.
load_dotenv(Path(__file__).resolve().parent / ".env")

# ---------------------------------------------------------------------------
# Настройки (как в VPf05: ключ и base_url GenAPI из .env)
# ---------------------------------------------------------------------------

# Сколько последних сообщений диалога хранить для каждого пользователя.
# Считаются и реплики пользователя, и ответы бота.
HISTORY_LIMIT = 10

SYSTEM_PROMPT = (
    "Ты дружелюбный помощник в Telegram. "
    "Отвечай кратко, по делу и на языке пользователя. "
    "Учитывай предыдущие сообщения диалога."
)

# Telegram ограничивает одно сообщение 4096 символами.
TELEGRAM_MAX_MESSAGE_LEN = 4096

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("bot_short_memory")


def require_env(name: str) -> str:
    """Прочитать обязательную переменную из .env / окружения."""
    value = os.getenv(name, "").strip()
    if not value:
        raise SystemExit(
            f"Не задана переменная {name}. "
            f"Заполните файл .env (BOT_TOKEN и GENAPI_KEY)."
        )
    return value


# Параметры подключения читаются один раз при старте.
BOT_TOKEN = require_env("BOT_TOKEN")
GENAPI_KEY = require_env("GENAPI_KEY")
GENAPI_BASE_URL = os.getenv("GENAPI_BASE_URL", "https://proxy.gen-api.ru/v1").strip()
MODEL = os.getenv("MODEL", "gpt-4o-mini").strip()
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "500"))

# ---------------------------------------------------------------------------
# Короткая память: user_id -> последние HISTORY_LIMIT сообщений
# Каждое сообщение: {"role": "user"|"assistant", "content": "..."}
# ---------------------------------------------------------------------------

dialog_history: dict[int, list[dict[str, str]]] = defaultdict(list)


def get_history(user_id: int) -> list[dict[str, str]]:
    """Вернуть копию текущей истории пользователя (не больше HISTORY_LIMIT)."""
    return list(dialog_history[user_id][-HISTORY_LIMIT:])


def append_to_history(user_id: int, role: str, content: str) -> None:
    """Добавить сообщение в историю и обрезать её до последних HISTORY_LIMIT."""
    dialog_history[user_id].append({"role": role, "content": content})
    # Оставляем только хвост: самые свежие N сообщений.
    if len(dialog_history[user_id]) > HISTORY_LIMIT:
        dialog_history[user_id] = dialog_history[user_id][-HISTORY_LIMIT:]


def clear_history(user_id: int) -> None:
    """Сбросить короткую память пользователя."""
    dialog_history.pop(user_id, None)


def split_telegram_text(text: str, limit: int = TELEGRAM_MAX_MESSAGE_LEN) -> list[str]:
    """Разрезать длинный ответ на части, которые Telegram примет."""
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + limit])
        start += limit
    return chunks


def message_text(content: Any) -> str:
    """Достать текст из ответа модели: строка или список частей, как в VPf05."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or ""))
            else:
                text = getattr(item, "text", None)
                parts.append(text if isinstance(text, str) else str(item))
        return "".join(parts)
    return str(content)


# ---------------------------------------------------------------------------
# GenAPI / OpenAI-клиент: история + текущее сообщение
# ---------------------------------------------------------------------------

async def ask_model(
    client: AsyncOpenAI,
    history: list[dict[str, str]],
    user_text: str,
) -> str:
    """
    Собрать Chat Completions и отправить через OpenAI-клиент, как в VPf05:
      client = AsyncOpenAI(api_key=GENAPI_KEY, base_url=GENAPI_BASE_URL)
      client.chat.completions.create(model=..., messages=...)
    """
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *history,
        {"role": "user", "content": user_text},
    ]

    logger.info(
        "Отправка в GenAPI model=%s base_url=%s temperature=%s "
        "max_tokens=%s messages_count=%s",
        MODEL,
        GENAPI_BASE_URL,
        TEMPERATURE,
        MAX_TOKENS,
        len(messages),
    )

    try:
        response = await client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
    except Exception as exc:
        # Некоторые модели GenAPI не принимают temperature — повтор без него.
        if "temperature" not in str(exc).lower():
            raise
        logger.warning("Модель отклонила temperature, повтор без этого параметра")
        response = await client.chat.completions.create(
            model=MODEL,
            messages=messages,
            max_tokens=MAX_TOKENS,
        )

    if not response.choices or response.choices[0].message is None:
        return "Не удалось получить ответ от модели. Попробуйте ещё раз."

    answer = message_text(response.choices[0].message.content).strip()
    if not answer:
        return "Не удалось получить ответ от модели. Попробуйте ещё раз."
    return answer


# ---------------------------------------------------------------------------
# Обработчики aiogram 3.x
# ---------------------------------------------------------------------------

dp = Dispatcher()


@dp.message(CommandStart())
async def cmd_start(message: Message) -> None:
    """Приветствие. Историю не сбрасываем, чтобы /start не ломал диалог."""
    await message.answer(
        "Привет! Я бот с короткой памятью.\n"
        f"Помню последние {HISTORY_LIMIT} сообщений нашего диалога.\n"
        "Просто напишите сообщение.\n"
        "Команда /reset очищает память."
    )


@dp.message(Command("reset"))
async def cmd_reset(message: Message) -> None:
    """Очистить историю текущего пользователя."""
    if message.from_user is None:
        return
    clear_history(message.from_user.id)
    await message.answer("Память очищена. Можно начать диалог заново.")


@dp.message(F.text)
async def handle_text(message: Message, openai_client: AsyncOpenAI) -> None:
    """
    Основной сценарий:
      1. Пользователь пишет сообщение.
      2. Берём последние 10 сообщений этого user_id.
      3. Отправляем модели историю + текущее сообщение.
      4. Получаем ответ.
      5. Отправляем ответ пользователю и кладём обе реплики в историю.
    """
    if message.from_user is None or not message.text:
        return

    user_id = message.from_user.id
    user_text = message.text.strip()
    if not user_text:
        return

    # Показываем, что бот «думает», пока ждём модель.
    await message.bot.send_chat_action(chat_id=message.chat.id, action="typing")

    history = get_history(user_id)

    try:
        answer = await ask_model(openai_client, history, user_text)
    except Exception as exc:
        logger.exception("Ошибка при запросе к GenAPI, user_id=%s", user_id)
        await message.answer(
            "Сейчас не получилось обратиться к модели.\n"
            f"{type(exc).__name__}: {exc}"
        )
        return

    # Сначала фиксируем реплику пользователя, затем ответ бота.
    append_to_history(user_id, "user", user_text)
    append_to_history(user_id, "assistant", answer)

    for chunk in split_telegram_text(answer):
        await message.answer(chunk)


@dp.message()
async def handle_non_text(message: Message) -> None:
    """Фото, стикеры и прочее без текста модель не обрабатывает."""
    await message.answer("Пожалуйста, отправьте текстовое сообщение.")


# ---------------------------------------------------------------------------
# Точка входа
# ---------------------------------------------------------------------------

async def main() -> None:
    bot = Bot(token=BOT_TOKEN)
    # Как в VPf05: официальный OpenAI-клиент и base_url прокси GenAPI.
    openai_client = AsyncOpenAI(
        api_key=GENAPI_KEY,
        base_url=GENAPI_BASE_URL,
        timeout=180.0,
    )
    dp["openai_client"] = openai_client

    logger.info(
        "Бот запущен. model=%s base_url=%s temperature=%s max_tokens=%s "
        "history_limit=%s",
        MODEL,
        GENAPI_BASE_URL,
        TEMPERATURE,
        MAX_TOKENS,
        HISTORY_LIMIT,
    )
    try:
        await dp.start_polling(bot)
    finally:
        await openai_client.close()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
