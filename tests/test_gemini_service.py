from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

from google.genai import errors as genai_errors
import pytest

from bot.services.gemini_service import GeminiService
from bot.services.web_search import WebSearchHit
from bot.storage.models import ChatMessage


def _sample_messages() -> list[ChatMessage]:
    return [
        ChatMessage(
            chat_id=-1001,
            thread_id=0,
            message_id=1,
            user_id=1,
            author_name='Артем',
            text='У нас 100% депутатів замішані в корупції',
            reply_to_author=None,
            reply_to_message_id=None,
            created_at=datetime(2026, 5, 1, 18, 0, tzinfo=timezone.utc),
        ),
        ChatMessage(
            chat_id=-1001,
            thread_id=0,
            message_id=2,
            user_id=2,
            author_name='Олег',
            text='Ні, офіційних справ у рази менше',
            reply_to_author='Артем',
            reply_to_message_id=1,
            created_at=datetime(2026, 5, 1, 18, 1, tzinfo=timezone.utc),
        ),
    ]


@pytest.mark.asyncio
async def test_summarize_does_not_enable_google_search() -> None:
    service = GeminiService(api_key='test-key', model='gemini-3.8-flash')
    fake_response = SimpleNamespace(text='**Головні теми**\n- Суперечка про статистику', candidates=[])
    mock_generate = AsyncMock(return_value=fake_response)
    service._client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=mock_generate)))

    result = await service.summarize(_sample_messages())

    assert result.text.startswith('**Головні теми**')
    assert result.sources == []
    assert result.used_search is False
    call_kwargs = mock_generate.await_args.kwargs
    assert call_kwargs['config'].tools is None


@pytest.mark.asyncio
async def test_factcheck_enables_google_search_and_deduplicates_sources() -> None:
    service = GeminiService(api_key='test-key', model='gemini-3.8-flash')
    chunks = [
        SimpleNamespace(web=SimpleNamespace(title='Джерело 1', uri='https://example.org/1')),
        SimpleNamespace(web=SimpleNamespace(title='Дублікат', uri='https://example.org/1')),
        SimpleNamespace(web=SimpleNamespace(title='Джерело 2', uri='https://example.org/2')),
    ]
    grounding = SimpleNamespace(
        web_search_queries=['official statistics'],
        grounding_chunks=chunks,
    )
    fake_response = SimpleNamespace(
        text='**Вердикт**\n- Реальний показник помітно нижчий за 100%.',
        candidates=[SimpleNamespace(grounding_metadata=grounding)],
    )
    mock_generate = AsyncMock(return_value=fake_response)
    service._client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=mock_generate)))

    result = await service.factcheck(_sample_messages())

    assert result.used_search is True
    assert len(result.sources) == 2
    assert result.sources[0].uri == 'https://example.org/1'
    assert result.sources[1].uri == 'https://example.org/2'

    call_kwargs = mock_generate.await_args.kwargs
    tools = call_kwargs['config'].tools
    assert tools is not None
    assert len(tools) == 1
    assert tools[0].google_search is not None


@pytest.mark.asyncio
async def test_generate_falls_back_on_404_model_not_found() -> None:
    service = GeminiService(api_key='test-key', model='gemini-2.5-flash')
    not_found_error = genai_errors.APIError(
        code=404,
        response_json={'error': {'message': 'models/gemini-2.5-flash is not found'}},
    )
    ok_response = SimpleNamespace(text='**Головні теми**\n- Усе працює', candidates=[])
    mock_generate = AsyncMock(side_effect=[not_found_error, ok_response])
    service._client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=mock_generate)))

    result = await service.summarize(_sample_messages())

    assert result.text == '**Головні теми**\n- Усе працює'
    assert service.model_name == 'gemini-3.5-flash-lite'
    assert mock_generate.await_count == 2


@pytest.mark.asyncio
async def test_factcheck_falls_back_to_external_web_search_on_429() -> None:
    mock_search = AsyncMock(
        return_value=[
            WebSearchHit(
                title='НАБУ: 68 нардепів отримали підозри',
                uri='https://focus.ua/example',
                snippet='За 2016–2024 роки підозри отримали 68 народних депутатів України.',
            )
        ]
    )
    service = GeminiService(api_key='test-key', model='gemini-3.8-flash', search_fn=mock_search)
    quota_error = genai_errors.APIError(
        code=429,
        response_json={'error': {'message': 'You exceeded your current quota'}},
    )
    query_plan_response = SimpleNamespace(
        text='НАБУ кількість народних депутатів підозри статистика',
        candidates=[],
    )
    verdict_response = SimpleNamespace(
        text='**Вердикт**\n- Підозри отримали 68 нардепів, а не 100%.',
        candidates=[],
    )
    mock_generate = AsyncMock(side_effect=[quota_error, query_plan_response, verdict_response])
    service._client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=mock_generate)))

    result = await service.factcheck(_sample_messages())

    assert result.used_search is True
    assert len(result.sources) == 1
    assert result.sources[0].uri == 'https://focus.ua/example'
    assert '68 нардепів' in result.text
    mock_search.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_style_instructions_and_custom_style_injection() -> None:
    service = GeminiService(api_key='test-key', model='gemini-3.5-flash-lite')
    structured_response = SimpleNamespace(
        text='**Локальні меми**\n- Жартуй про сервер Колі',
        candidates=[],
    )
    summary_response = SimpleNamespace(
        text='**Головні теми**\n- Тест',
        candidates=[],
    )
    empty_response = SimpleNamespace(text='EMPTY', candidates=[])
    mock_generate = AsyncMock(side_effect=[structured_response, summary_response, empty_response])
    service._client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=mock_generate)))

    updated = await service.update_style_instructions(
        current_instructions='',
        edit_request='Жартуй про сервер Колі',
        author_name='Саша',
    )
    assert 'Жартуй про сервер Колі' in updated

    await service.summarize(_sample_messages(), custom_style=updated)
    summary_config = mock_generate.await_args_list[1].kwargs['config']
    assert 'ДОДАТКОВІ ІНСТРУКЦІЇ СТИЛЮ ВІД ЧАТУ' in summary_config.system_instruction
    assert 'Жартуй про сервер Колі' in summary_config.system_instruction

    cleared = await service.update_style_instructions(
        current_instructions=updated,
        edit_request='Прибери все',
    )
    assert cleared == ''
