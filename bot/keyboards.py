from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

SUMMARY_PRESETS: tuple[int, ...] = (10, 50, 100, 200, 500)
FACTCHECK_PRESETS: tuple[int, ...] = (10, 15, 30, 50)


def build_count_keyboard(
    mode: str,
    presets: tuple[int, ...],
    max_count: int,
) -> InlineKeyboardMarkup:
    count_buttons = [
        InlineKeyboardButton(
            text=str(count),
            callback_data=f'digest:{mode}:{count}',
        )
        for count in presets
        if count <= max_count
    ]
    if not count_buttons:
        count_buttons = [
            InlineKeyboardButton(
                text=str(max_count),
                callback_data=f'digest:{mode}:{max_count}',
            )
        ]

    cancel_row = [
        InlineKeyboardButton(
            text='Скасувати',
            callback_data='digest:cancel',
        )
    ]
    return InlineKeyboardMarkup(inline_keyboard=[count_buttons, cancel_row])


def build_menu_keyboard(max_count: int) -> InlineKeyboardMarkup:
    summary_row_1 = [
        InlineKeyboardButton(text='Підсумок 10', callback_data='menu:summary:10'),
        InlineKeyboardButton(text='50', callback_data='menu:summary:50'),
        InlineKeyboardButton(text='100', callback_data='menu:summary:100'),
    ]
    summary_row_2 = [
        InlineKeyboardButton(text=f'Підсумок {count}', callback_data=f'menu:summary:{count}')
        for count in (200, 500)
        if count <= max_count
    ]
    fact_row = [
        InlineKeyboardButton(text='Фактчек 15', callback_data='menu:fact:15'),
        InlineKeyboardButton(text='30', callback_data='menu:fact:30'),
        InlineKeyboardButton(text='50', callback_data='menu:fact:50'),
    ]
    utility_row = [
        InlineKeyboardButton(text='Стиль бота', callback_data='menu:style'),
        InlineKeyboardButton(text='Статус буфера', callback_data='menu:status'),
        InlineKeyboardButton(text='Інструкція', callback_data='menu:help'),
    ]

    rows: list[list[InlineKeyboardButton]] = [summary_row_1]
    if summary_row_2:
        rows.append(summary_row_2)
    rows.append(fact_row)
    rows.append(utility_row)
    return InlineKeyboardMarkup(inline_keyboard=rows)
