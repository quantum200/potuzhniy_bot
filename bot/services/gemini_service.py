from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import logging
import re

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from bot.services.web_search import WebSearchHit, search_web
from bot.storage.models import ChatMessage
from bot.utils.formatting import SourceLink, format_transcript_for_llm

logger = logging.getLogger(__name__)

SearchFn = Callable[[list[str]], Awaitable[list[WebSearchHit]]]

SUMMARY_SYSTEM_PROMPT = '''
Ти — лаконічний та об'єктивний асистент у дружньому Telegram-чаті.
Твоє завдання — зробити короткий і зрозумілий підсумок листування, щоб людина, яка пропустила десятки чи сотні повідомлень, за 20 секунд зрозуміла суть.

Правила:
- Основна мова відповіді — українська. Завжди відповідай українською мовою.
- Пиши стисло, структуровано й по суті, без води та повчань.
- Спирайся лише на передані повідомлення, не вигадуй факти.
- Використовуй простий Markdown: жирний текст (**...**) і марковані списки (- ...). Не використовуй таблиці.

Структура відповіді:
**Головні теми**
- 1–4 короткі пункти про те, що обговорювали.

**Хто якої думки**
- Вкажи позиції ключових учасників поіменно, якщо були суперечки, ідеї чи розбіжності.

**Підсумок**
- До чого дійшли, про що домовилися або на чому зупинилися.
'''.strip()

FACTCHECK_SYSTEM_PROMPT = '''
Ти — неупереджений фактчекер та арбітр суперечок у дружньому Telegram-чаті.
Твоє завдання — проаналізувати суперечку або твердження в останніх повідомленнях і перевірити їх за реальними даними з інтернету.

Правила:
- Основна мова відповіді — українська. Завжди відповідай українською мовою.
- Спирайся на знайдені в інтернеті факти, цифри, закони, офіційну статистику та дослідження.
- Називай конкретні числа, відсотки, дати, офіційну статистику або результати досліджень, коли вони є у знайдених джерелах.
- Якщо в листуванні є узагальнення на кшталт «усі крадуть» або «ніхто не робить», перевір реальний масштаб явища за офіційними даними та розслідуваннями й наведи конкретні показники.
- Якщо точної загальнодоступної статистики з питання не існує або в результатах пошуку її немає, чесно скажи про це й наведи найближчі достовірні дані, нічого не вигадуючи.
- Будь нейтральним, без грубості та нотацій, пиши зрозуміло й компактно.
- Використовуй простий Markdown (**жирний**, - списки). Не вставляй довгі голі URL у текст — посилання будуть додані окремо.

Структура відповіді:
**Суть суперечки / теза для перевірки**
- Стисло: хто і що стверджував.

**Що кажуть факти**
- Конкретні цифри, статистика та контекст із перевірених джерел.

**Вердикт**
- Короткий і зрозумілий висновок: хто виявився правим, хто частково правим, а де перебільшення чи помилка.
'''.strip()

QUERY_PLANNER_PROMPT = '''
Ти формуєш точні пошукові запити для фактчекінгу суперечки з Telegram-чату.
Поверни від 1 до 3 коротких, конкретних пошукових запитів, які допоможуть знайти офіційну статистику, точні цифри або перевірені факти.
Правила:
- Кожен запит з нового рядка.
- Без нумерації, без маркерів, без лапок, без пояснень.
- Використовуй мову, якою найкраще знайдуться першоджерела (українською для локальних українських тем, або англійською для глобальної науки/статистики).
'''.strip()

_LEADING_LIST_MARKER_RE = re.compile(r'^\s*(?:[-*•]+|\d+[.)])\s*')


@dataclass(frozen=True)
class AnalysisResult:
    text: str
    sources: list[SourceLink]
    used_search: bool


class GeminiServiceError(Exception):
    def __init__(self, user_message: str) -> None:
        super().__init__(user_message)
        self.user_message = user_message


class GeminiService:
    FALLBACK_MODELS: tuple[str, ...] = (
        'gemini-3.5-flash-lite',
        'gemini-3.1-flash-lite',
        'gemini-3.5-flash',
        'gemini-3.8-flash',
    )

    def __init__(
        self,
        api_key: str,
        model: str = 'gemini-3.5-flash-lite',
        search_fn: SearchFn = search_web,
    ) -> None:
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=45000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        self._model = model
        self._search_fn = search_fn
        self._native_search_unavailable = False

    @property
    def model_name(self) -> str:
        return self._model

    async def close(self) -> None:
        aio_client = getattr(self._client, 'aio', None)
        close_method = getattr(aio_client, 'aclose', None)
        if callable(close_method):
            try:
                await close_method()
            except Exception:
                logger.exception('Failed to close Gemini async client cleanly')

    async def summarize(
        self,
        messages: list[ChatMessage],
        focus_topic: str | None = None,
    ) -> AnalysisResult:
        transcript = format_transcript_for_llm(messages)
        prompt_parts = [f'Ось останні {len(messages)} повідомлень із чату:']
        if focus_topic:
            prompt_parts.append(f'Окремий фокус запиту: {focus_topic}')
        prompt_parts.append(transcript)
        prompt = '\n\n'.join(prompt_parts)

        config = types.GenerateContentConfig(
            system_instruction=SUMMARY_SYSTEM_PROMPT,
            temperature=0.3,
        )
        return await self._generate(prompt=prompt, config=config, expect_search=False)

    async def factcheck(
        self,
        messages: list[ChatMessage],
        focus_message: ChatMessage | None = None,
        custom_question: str | None = None,
    ) -> AnalysisResult:
        transcript = format_transcript_for_llm(messages, focus_message=focus_message)
        prompt_parts = [
            f'Проаналізуй суперечку та перевір факти за цими повідомленнями (усього {len(messages)} у контексті):'
        ]
        if custom_question:
            prompt_parts.append(f'Що саме просять перевірити: {custom_question}')
        prompt_parts.append(transcript)
        base_prompt = '\n\n'.join(prompt_parts)

        if not self._native_search_unavailable:
            native_config = types.GenerateContentConfig(
                system_instruction=FACTCHECK_SYSTEM_PROMPT,
                tools=[types.Tool(google_search=types.GoogleSearch())],
                temperature=0.2,
            )
            try:
                return await self._generate(
                    prompt=base_prompt,
                    config=native_config,
                    expect_search=True,
                )
            except genai_errors.APIError as exc:
                if getattr(exc, 'code', None) == 429:
                    logger.warning(
                        'Native Gemini Google Search returned 429, switching to external web search fallback'
                    )
                    self._native_search_unavailable = True
                else:
                    raise self._map_api_error(exc) from exc

        return await self._factcheck_with_external_search(
            transcript=transcript,
            base_prompt=base_prompt,
            custom_question=custom_question,
        )

    async def _factcheck_with_external_search(
        self,
        *,
        transcript: str,
        base_prompt: str,
        custom_question: str | None,
    ) -> AnalysisResult:
        queries = await self._plan_search_queries(transcript, custom_question)
        hits = await self._search_fn(queries) if queries else []

        if hits:
            formatted_hits = '\n\n'.join(
                f'[{idx}] {hit.title}\nURL: {hit.uri}\nФрагмент: {hit.snippet}'
                for idx, hit in enumerate(hits, start=1)
            )
            full_prompt = (
                f'{base_prompt}\n\n'
                f'=== РЕЗУЛЬТАТИ ПОШУКУ В ІНТЕРНЕТІ ===\n{formatted_hits}'
            )
        else:
            full_prompt = (
                f'{base_prompt}\n\n'
                '=== РЕЗУЛЬТАТИ ПОШУКУ В ІНТЕРНЕТІ ===\n'
                'Зовнішній пошук тимчасово не повернув результатів. '
                'Чесно попередь про це, дай обережний фактологічний розбір на основі відомих даних '
                'і не вигадуй непідтверджені точні числа.'
            )

        config = types.GenerateContentConfig(
            system_instruction=FACTCHECK_SYSTEM_PROMPT,
            temperature=0.2,
        )
        result = await self._generate(prompt=full_prompt, config=config, expect_search=False)
        sources = [SourceLink(title=hit.title, uri=hit.uri) for hit in hits]
        return AnalysisResult(
            text=result.text,
            sources=sources,
            used_search=bool(hits),
        )

    async def _plan_search_queries(
        self,
        transcript: str,
        custom_question: str | None,
    ) -> list[str]:
        parts = ['Ось фрагмент переписки для фактчекінгу:']
        if custom_question:
            parts.append(f'Конкретне питання: {custom_question}')
        parts.append(transcript)
        config = types.GenerateContentConfig(
            system_instruction=QUERY_PLANNER_PROMPT,
            temperature=0.1,
        )
        try:
            plan_result = await self._generate(
                prompt='\n\n'.join(parts),
                config=config,
                expect_search=False,
            )
        except GeminiServiceError:
            return []

        queries: list[str] = []
        for raw_line in plan_result.text.splitlines():
            cleaned = _LEADING_LIST_MARKER_RE.sub('', raw_line).strip().strip('"\'«»')
            if cleaned and cleaned not in queries:
                queries.append(cleaned)
            if len(queries) >= 3:
                break
        return queries

    async def _generate(
        self,
        prompt: str,
        config: types.GenerateContentConfig,
        expect_search: bool,
    ) -> AnalysisResult:
        candidate_models = [self._model] + [
            model for model in self.FALLBACK_MODELS if model != self._model
        ]
        response = None
        last_retryable_error: genai_errors.APIError | None = None
        primary_missing = False

        for model_id in candidate_models:
            try:
                response = await self._client.aio.models.generate_content(
                    model=model_id,
                    contents=prompt,
                    config=config,
                )
                if primary_missing and model_id != self._model:
                    logger.warning('Switched active Gemini model from %s to %s', self._model, model_id)
                    self._model = model_id
                break
            except genai_errors.APIError as exc:
                code = getattr(exc, 'code', None)
                logger.exception('Gemini API error on model %s (code=%s)', model_id, code)
                if code == 404:
                    if model_id == self._model:
                        primary_missing = True
                    last_retryable_error = exc
                    continue
                if code in (500, 503, 504):
                    last_retryable_error = exc
                    continue
                if expect_search and code == 429:
                    raise
                raise self._map_api_error(exc) from exc
            except Exception as exc:
                logger.exception('Unexpected Gemini request error on model %s', model_id)
                raise GeminiServiceError(
                    'Не вдалося звʼязатися з Gemini API. Спробуйте повторити запит трохи пізніше.'
                ) from exc

        if response is None:
            if last_retryable_error is not None:
                raise self._map_api_error(last_retryable_error) from last_retryable_error
            raise GeminiServiceError(
                'Не вдалося отримати відповідь від Gemini API. Спробуйте трохи пізніше.'
            )

        text = (response.text or '').strip()
        if not text:
            raise GeminiServiceError(
                'ШІ повернув порожню відповідь (можливо, спрацював фільтр безпеки). Спробуйте змінити вибірку повідомлень.'
            )

        sources = self._extract_sources(response) if expect_search else []
        used_search = bool(sources) or self._has_search_queries(response)
        return AnalysisResult(text=text, sources=sources, used_search=used_search)

    @staticmethod
    def _extract_sources(response: object) -> list[SourceLink]:
        candidates = getattr(response, 'candidates', None)
        if not candidates:
            return []
        metadata = getattr(candidates[0], 'grounding_metadata', None)
        if metadata is None:
            return []
        chunks = getattr(metadata, 'grounding_chunks', None) or []

        seen_uris: set[str] = set()
        sources: list[SourceLink] = []
        for chunk in chunks:
            web = getattr(chunk, 'web', None)
            if web is None:
                continue
            uri = (getattr(web, 'uri', None) or '').strip()
            title = (getattr(web, 'title', None) or '').strip()
            if not uri or uri in seen_uris:
                continue
            seen_uris.add(uri)
            sources.append(SourceLink(title=title or uri, uri=uri))
        return sources

    @staticmethod
    def _has_search_queries(response: object) -> bool:
        candidates = getattr(response, 'candidates', None)
        if not candidates:
            return False
        metadata = getattr(candidates[0], 'grounding_metadata', None)
        if metadata is None:
            return False
        queries = getattr(metadata, 'web_search_queries', None)
        return bool(queries)

    @staticmethod
    def _map_api_error(exc: genai_errors.APIError) -> GeminiServiceError:
        code = getattr(exc, 'code', None)
        if code == 429:
            return GeminiServiceError(
                'Перевищено безкоштовний ліміт запитів до Gemini API. Зачекайте хвилину та спробуйте знову.'
            )
        if code in (401, 403):
            return GeminiServiceError(
                'Помилка авторизації Gemini API. Перевірте ключ GEMINI_API_KEY у налаштуваннях сервера.'
            )
        if code == 404:
            return GeminiServiceError(
                'Обрану модель Gemini не знайдено. Перевірте змінну GEMINI_MODEL.'
            )
        return GeminiServiceError(
            f'Gemini API повернув помилку (код {code or "unknown"}). Спробуйте трохи пізніше.'
        )
