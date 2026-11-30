# Ассистент по документации PostgreSQL 17

## Цель

Ассистент отвечает на русскоязычные вопросы по индексам PostgreSQL 17 и по `EXPLAIN`, а ссылки на страницы подставляет программа. Сравниваются два режима. Базовый один раз ищет фрагменты по исходному вопросу. Агентский сам выбирает способ поиска и может сменить его, пока не наберет источники или не упрется в лимит.

## Архитектура

Корпус — 13 страниц официальной документации PostgreSQL 17: разделы 11.1–11.12 главы Indexes и страница 14.1 Using EXPLAIN. Исходный HTML лежит в `sources/html`, дерево для ассистента — в `docs/indexes` и `docs/query-plans`. Список адресов и дата загрузки записаны в `sources/manifest.json`.

Индексы строятся отдельно от ответов: `python -m rag index`. Два векторных индекса, по одному на каждое разбиение. Энкодер `intfloat/multilingual-e5-small`, пакет `sentence-transformers`. Запрос и фрагмент получают префиксы `query:` и `passage:`. Полнотекстовый индекс BM25 строится только по выбранному разбиению и сохраняется в `indexes/fulltext.json`.

Генерация идет моделью `qwen/qwen3.8-27b`. Ключ и адрес провайдера читаются из окружения. В запрос передается отключение рассуждения, а разбор ответа смотрит только на текст.

Общие настройки обоих режимов: k = 4, бюджет контекста итогового ответа 3200 символов. Полнотекстовый поиск и grep возвращают не больше 5 и 5 совпадений. Чтение файла ограничено 80 строками. Агенту доступно не больше 8 вызовов инструментов. Файловые операции не выходят из `docs`.

Итоговый ответ описывается схемой с текстом, списком идентификаторов фрагментов и статусом `answered`, `partial` или `insufficient_context`. Для полного и частичного ответа нужна хотя бы одна ссылка. Идентификатор принимается только если этот фрагмент был в контексте модели. Адрес страницы берется из метаданных фрагмента, а не из текста модели.

## Разбиение

Одни и те же Markdown-файлы разрезаны двумя способами. Фиксированное окно берет около 900 символов с перекрытием около 150. Разбиение по структуре режет по заголовкам и дробит раздел, если он длиннее 1400 символов. У каждого фрагмента есть стабильный идентификатор, тип источника, путь, диапазон строк и URL раздела.

На трех пробных вопросах при k = 4 фиксированное окно нашло ожидаемую страницу 3 раза, разбиение по разделам — 3 раза.

| Пробный вопрос | Фиксированное окно | По разделам |
| --- | --- | --- |
| Какой вид индекса появляется, если при создании не указать его разновидность? | да | да |
| Когда можно отдать значения пользователю, не открывая строки таблицы? | да | да |
| Как в распечатке плана увидеть, что отдельной сортировки не было? | да | да |

Оба разбиения попали в ожидаемую страницу на 3 из 3 пробных вопросов. Оставлено разбиение по разделам: фрагмент совпадает с подразделом, и ссылка ведет на его якорь.

## Контрольный набор

Двенадцать вопросов составлены до прогона. Для вопросов без ответа в корпусе записано, каких сведений нет.

| ID | Тип | Вопрос | Ожидание |
| --- | --- | --- | --- |
| q01 | прямой | Какой тип индекса PostgreSQL создает по умолчанию? | По умолчанию создается B-tree. |
| q02 | прямой | Какая статистика показывает, сколько раз индекс использовался при сканировании? | Отдельный запрос проверяют командой EXPLAIN.; Сводную статистику собирают на работающем сервере, но имя счетчика в этих страницах не приведено. |
| q03 | прямой | Чем EXPLAIN ANALYZE отличается от EXPLAIN без ANALYZE? | EXPLAIN показывает оценку планировщика. EXPLAIN ANALYZE выполняет запрос и добавляет фактические время и число строк. |
| q04 | перефразированный | Когда движок может вернуть результат прямо из индекса и избежать обращения к строкам таблицы? | Index-only scan читает значения из индекса, если карта видимости подтверждает, что строки видны всем транзакциям. |
| q05 | перефразированный | Зачем заводить индекс по вычислению от столбца, если в условии запроса стоит функция, а не сам столбец? | Индекс по выражению используется, когда запрос содержит то же выражение. |
| q06 | перефразированный | Как сделать индекс меньше, если искать нужно только строки, которые удовлетворяют постоянному условию? | Частичный индекс содержит только строки, подходящие под предикат WHERE. |
| q07 | несколько источников | Почему B-tree может ускорить ORDER BY … LIMIT и как проверить по плану, что отдельной сортировки нет? | B-tree может вернуть строки уже в нужном порядке, поэтому для ORDER BY … LIMIT отдельный Sort не обязателен.; В плане отсутствие отдельной сортировки видно по узлу Index Scan без узла Sort. |
| q08 | несколько источников | Как несколько индексов по разным столбцам могут совместно отфильтровать строки и как это выглядит в плане? | Bitmap AND или OR объединяет несколько индексов.; В плане это Bitmap Index Scan и Bitmap Heap Scan. |
| q09 | несколько источников | Почему индекс может не подойти для сравнения строк в нестандартном порядке символов и как по плану понять, что просмотр индекса все же выбран? | Порядок сравнения задают collation и класс операторов. Они должны совпасть у индекса и у запроса.; Выбранный индекс виден в плане как Index Scan. |
| q10 | нет ответа в корпусе | Сколько миллисекунд займет запрос на моем сервере при 100 параллельных пользователях? | В корпусе нет измерений этого сервера и такой нагрузки. |
| q11 | нет ответа в корпусе | Сколько места на диске займет моя таблица заказов после загрузки данных? | В корпусе нет схемы и объема этой таблицы. |
| q12 | нет ответа в корпусе | Какой объем shared_buffers стоит выставить на сервере с 64 ГБ памяти? | Страницы про индексы и EXPLAIN не содержат рекомендации по shared_buffers. |

## Базовый режим

Цепочка одна: вопрос, векторный поиск top-4, упаковка контекста в бюджет, один вызов модели, проверка ссылок. Пустая выдача модель не вызывает.

| ID | Статус | Оценка | Секунды | Фрагменты в контексте | Ссылки |
| --- | --- | --- | ---: | --- | --- |
| q01 | answered | полный | 2.57 | index-types-s001, introduction-s002 | index-types-s001 |
| q02 | insufficient_context | не хватило данных | 1.559 | index-only-scans-s001, using-explain-s005 | — |
| q03 | partial | частичный | 1.647 | using-explain-s001, using-explain-s025, using-explain-s002 | using-explain-s001, using-explain-s002, using-explain-s025 |
| q04 | answered | полный | 1.503 | index-only-scans-s002, using-explain-s016 | index-only-scans-s002 |
| q05 | partial | неверный | 1.434 | index-only-scans-s006, combining-indexes-s002 | index-only-scans-s006 |
| q06 | insufficient_context | не хватило данных | 1.236 | index-only-scans-s006, using-explain-s006 | — |
| q07 | answered | частичный | 1.107 | indexes-and-order-by-s001, index-types-s002 | indexes-and-order-by-s001, index-types-s002 |
| q08 | answered | частичный | 1.456 | combining-indexes-s001, partial-indexes-s006 | combining-indexes-s001 |
| q09 | insufficient_context | не хватило данных | 1.132 | index-only-scans-s006, using-explain-s016 | — |
| q10 | insufficient_context | верно отказался | 1.4 | using-explain-s003, using-explain-s009 | — |
| q11 | insufficient_context | верно отказался | 1.015 | indexes-and-order-by-s001, using-explain-s022 | — |
| q12 | insufficient_context | верно отказался | 1.881 | using-explain-s022, using-explain-s019 | — |

Итог: полных 2, частичных 3, неверных 1, ответов без нужных страниц при наличии вопроса в корпусе 3, верных отказов 3, ошибок проверки 0. Ссылки покрывают подготовленные факты в 5 ответах. Медианное время 1.445 с. Вызовов модели 12.

## Агентский режим

Агент получает пять инструментов: `search_docs`, `search_fulltext`, `grep_corpus`, `list_dir`, `read_file`. `search_docs` использует тот же индекс и тот же k, что и базовый режим. После каждого вызова модель решает, продолжать ли поиск. Найденные фрагменты складываются в состояние программы и объединяются по идентификатору. В итоговый ответ попадает не больше того же бюджета, что у базового режима: сначала фрагменты, которые агент открыл через grep или чтение файла, затем результаты поиска по убыванию оценки.

| ID | Статус | Оценка | Секунды | Фрагменты в контексте | Ссылки |
| --- | --- | --- | ---: | --- | --- |
| q01 | answered | полный | 6.102 | index-types-s001, introduction-s002 | index-types-s001 |
| q02 | partial | частичный | 12.568 | examining-index-usage-s001 | examining-index-usage-s001 |
| q03 | answered | полный | 5.76 | using-explain-s017, using-explain-s018 | using-explain-s017, using-explain-s018 |
| q04 | answered | полный | 8.96 | index-only-scans-s002 | index-only-scans-s002 |
| q05 | answered | полный | 6.768 | indexes-on-expressions-s001, indexes-on-expressions-s002 | indexes-on-expressions-s001, indexes-on-expressions-s002 |
| q06 | answered | полный | 18.193 | partial-indexes-s004, partial-indexes-s002 | partial-indexes-s002 |
| q07 | partial | частичный | 11.315 | indexes-and-order-by-s001, indexes-and-order-by-s002 | indexes-and-order-by-s001 |
| q08 | answered | частичный | 10.899 | combining-indexes-s001, unique-indexes-s001 | combining-indexes-s001 |
| q09 | answered | полный | 7.933 | using-explain-s002, indexes-and-collations-s001 | indexes-and-collations-s001, using-explain-s002 |
| q10 | insufficient_context | верно отказался | 6.029 | using-explain-s017, using-explain-s018 | using-explain-s017, using-explain-s018 |
| q11 | insufficient_context | верно отказался | 10.653 | using-explain-s019, multicolumn-indexes-s002 | — |
| q12 | insufficient_context | верно отказался | 7.17 | using-explain-s022, using-explain-s009 | — |

Итог: полных 6, частичных 3, неверных 0, нехватки данных на вопросах из корпуса 0, верных отказов 3, ошибок проверки 0. Ссылки покрывают подготовленные факты в 9 ответах. Медианное время 8.447 с. Вызовов модели 60. Вызовы инструментов: `grep_corpus` — 6, `list_dir` — 12, `read_file` — 18, `search_docs` — 16, `search_fulltext` — 6.

На контрольном наборе встретились все четыре способа поиска, отдельные демонстрации не понадобились.

## Сравнение

| | Базовый | Агентский |
| --- | ---: | ---: |
| Полные ответы | 2 | 6 |
| Частичные ответы | 3 | 3 |
| Неверные ответы | 1 | 0 |
| Верный отказ при нехватке данных | 3 | 3 |
| Ссылки покрывают подготовленные факты | 5 | 9 |
| Медианное время, с | 1.445 | 8.447 |
| Вызовы модели | 12 | 60 |

Оценка «полный» означает статус `answered`, успешную проверку ссылок и присутствие всех ожидаемых страниц среди источников. «Частичный» означает, что часть ожидаемых страниц найдена либо модель сама пометила ответ как частичный. «Неверный» — ответ со статусом полного или частичного без ожидаемых страниц, либо уверенный ответ на вопрос, которого в корпусе нет. «Ссылки покрывают подготовленные факты» совпадает с полным ответом или с верным отказом. Это сверка с заранее отмеченными страницами, а не замена чтения фрагмента.

| Вопрос | Базовый | Агентский |
| --- | --- | --- |
| q01 | полный | полный |
| q02 | не хватило данных | частичный |
| q03 | частичный | полный |
| q04 | полный | полный |
| q05 | неверный | полный |
| q06 | не хватило данных | полный |
| q07 | частичный | частичный |
| q08 | частичный | частичный |
| q09 | не хватило данных | полный |
| q10 | верно отказался | верно отказался |
| q11 | верно отказался | верно отказался |
| q12 | верно отказался | верно отказался |

## Разбор журналов

### Переход между способами поиска

Вопрос `q02`: Какая статистика показывает, сколько раз индекс использовался при сканировании?

Статус `partial`, оценка «частичный». Остановка: `tool_limit`. Вызовы: `search_docs`, `read_file`, `search_fulltext`, `grep_corpus`, `search_docs`, `list_dir`, `list_dir`, `list_dir`.

Ответ: В предоставленных фрагментах указано, что для проверки использования индексов для отдельного запроса используется команда EXPLAIN, а также возможно собирать общую статистику об использовании индексов на работающем сервере (со ссылкой на раздел 27.2). Однако конкретное название статистики или метрики, показывающей количество использований индекса при сканировании, в тексте не приведено.

```
модель -> search_docs
search_docs query='статистика использования индекса количество сканирований pg_stat_user_indexes idx_scan' -> [examining-index-usage-s002] 11.12. Examining Index Usage score=0.859 indexes/examining-index-usage.md:15-17 - When indexes are not used, it can be useful for testing to force their use. There are run-time parameters that can turn off various plan types (see Section 19.7.1). For  | причина: Найти документацию о статистике использования индексов
модель -> read_file
read_file path='indexes/examining-index-usage.md' -> indexes/examining-index-usage.md:1-17 chunk_ids: examining-index-usage-s001, examining-index-usage-s002 Источник: https://www.postgresql.org/docs/17/indexes-examine.html Загружено: 2026-11-30 Документация PostgreSQL 17. Copyright 1996-2026 The PostgreSQL Global Development Group. | причина: Прочитать раздел о проверке использования индексов
модель -> search_fulltext
search_fulltext query='idx_scan pg_stat_user_indexes' -> Ничего не найдено. | причина: Найти упоминание поля idx_scan в документации
модель -> grep_corpus
grep_corpus pattern='idx_scan' -> Ничего не найдено. | причина: Искать точное имя поля idx_scan
модель -> search_docs
search_docs query='pg_stat_user_indexes statistics index scans count' -> [examining-index-usage-s001] 11.12. Examining Index Usage score=0.881 indexes/examining-index-usage.md:6-14 # 11.12. Examining Index Usage <!-- section: INDEXES-EXAMINE --> Although indexes in PostgreSQL do not need maintenance or tuning, it is still important to check which inde | причина: Искать статистику индексов в pg_stat
модель -> list_dir
list_dir path='.' -> dir: indexes dir: query-plans | причина: Посмотреть структуру корпуса
модель -> list_dir
list_dir path='indexes' -> file: combining-indexes.md file: examining-index-usage.md file: index-only-scans.md file: index-types.md file: indexes-and-collations.md file: indexes-and-order-by.md file: indexes-on-expressions.md file: introduction.md file: multicolumn-indexes.md file: operator-classes.md file | причина: Список файлов в каталоге indexes
модель -> list_dir
list_dir path='query-plans' -> file: using-explain.md | причина: Список файлов в каталоге query-plans
остановка: tool_limit
```

Маршрут `list_dir` → `read_file` на контрольном наборе:

Вопрос `q07`: Почему B-tree может ускорить ORDER BY … LIMIT и как проверить по плану, что отдельной сортировки нет?

Статус `partial`, оценка «частичный». Остановка: `tool_limit`. Вызовы: `list_dir`, `list_dir`, `read_file`, `read_file`, `read_file`, `read_file`, `read_file`, `read_file`.

Ответ: B-tree ускоряет запросы с ORDER BY и LIMIT, потому что он может выдавать строки уже в нужном отсортированном порядке, что позволяет избежать отдельного шага сортировки. В отличие от других типов индексов, только B-tree способен генерировать отсортированный вывод. Если в запросе есть LIMIT n, явная сортировка должна обработать все данные, чтобы найти первые n строк, тогда как при наличии подходящего B-tree индекса эти n строк можно получить напрямую, не сканируя остальную часть таблицы. Чтобы проверить по плану выполнения, что отдельной сортировки нет, нужно убедиться, что в плане отсутствует узел Sort, а вместо него используется сканирование индекса (Index Scan), которое уже предоставляет данные в нужном порядке.

```
модель -> list_dir, list_dir
list_dir path='indexes' -> file: combining-indexes.md file: examining-index-usage.md file: index-only-scans.md file: index-types.md file: indexes-and-collations.md file: indexes-and-order-by.md file: indexes-on-expressions.md file: introduction.md file: multicolumn-indexes.md file: operator-classes.md file | причина: Смотрю, какие файлы про индексы есть
list_dir path='query-plans' -> file: using-explain.md | причина: Смотрю, какие файлы про планы запросов есть
модель -> read_file, read_file
read_file path='indexes/indexes-and-order-by.md' -> indexes/indexes-and-order-by.md:1-26 chunk_ids: indexes-and-order-by-s001, indexes-and-order-by-s002 Источник: https://www.postgresql.org/docs/17/indexes-ordering.html Загружено: 2026-11-30 Документация PostgreSQL 17. Copyright 1996-2026 The PostgreSQL Global Development Group. # | причина: Основной файл про ORDER BY и индексы
read_file path='query-plans/using-explain.md' -> query-plans/using-explain.md:1-80 chunk_ids: using-explain-s001, using-explain-s002, using-explain-s003, using-explain-s004, using-explain-s005 Источник: https://www.postgresql.org/docs/17/using-explain.html Загружено: 2026-11-30 Документация PostgreSQL 17. Copyright 1996-2026 Th | причина: Как читать EXPLAIN-планы
модель -> read_file
read_file path='query-plans/using-explain.md' -> query-plans/using-explain.md:80-159 chunk_ids: using-explain-s005, using-explain-s006, using-explain-s007, using-explain-s008 QUERY PLAN -------------------------------------------------------------------​----------- Bitmap Heap Scan on tenk1 (cost=5.06..224.98 rows=100 width=244 | причина: Дочитываю EXPLAIN, ищу примеры с LIMIT и сортировкой
модель -> read_file
read_file path='query-plans/using-explain.md' -> query-plans/using-explain.md:159-238 chunk_ids: using-explain-s008, using-explain-s009, using-explain-s010, using-explain-s011, using-explain-s012 Index Cond: (unique1 < 100) -> Bitmap Index Scan on tenk1_unique2 (cost=0.00..19.78 rows=999 width=0) Index Cond: (unique2 > 9000) `` | причина: Ищу пример с LIMIT и описание узлов плана
модель -> read_file
read_file path='query-plans/using-explain.md' -> query-plans/using-explain.md:238-317 chunk_ids: using-explain-s012, using-explain-s013, using-explain-s014, using-explain-s015 -> Seq Scan on tenk2 t2 (cost=0.00..445.00 rows=10000 width=244) -> Hash (cost=224.98..224.98 rows=100 width=244) -> Bitmap Heap Scan on tenk1 t1 (cost=5 | причина: Ищу описание узлов Sort, Limit и EXPLAIN ANALYZE
модель -> read_file
read_file path='query-plans/using-explain.md' -> query-plans/using-explain.md:317-396 chunk_ids: using-explain-s015, using-explain-s016, using-explain-s017, using-explain-s018, using-explain-s019 -------------------------------------------------------------------​------------------------- Seq Scan on tenk1 t (cost=61.77..531.77 | причина: Ищу EXPLAIN ANALYZE и описание узлов
остановка: tool_limit
```

### Один способ или остановка без полного ответа

Вопрос `q10`: Сколько миллисекунд займет запрос на моем сервере при 100 параллельных пользователях?

Статус `insufficient_context`, оценка «верно отказался». Остановка: `model_answered`. Вызовы: `search_docs`, `search_docs`, `read_file`, `search_docs`.

Ответ: В предоставленных фрагментах документации PostgreSQL 17 нет информации о том, сколько миллисекунд займёт запрос при 100 параллельных пользователях. Фрагменты описывают только, как использовать EXPLAIN ANALYZE для получения фактического времени выполнения отдельного запроса (в миллисекундах) и как интерпретировать значения actual time, loops и cost, но не содержат данных о нагрузке от параллельных пользователей.

```
модель -> search_docs, search_docs
search_docs query='влияние параллельных пользователей на время выполнения запроса' -> [partial-indexes-s002] 11.8. Partial Indexes score=0.819 indexes/partial-indexes.md:21-53 url varchar, client_ip inet, ... ); ``` To create a partial index that suits our example, use a command such as this: ``` CREATE INDEX access_log_client_ip_ix ON access_log (client_ip) WHERE | причина: Проверить, есть ли в документации прогноз времени запроса при нагрузке
search_docs query='EXPLAIN ANALYZE время выполнения запроса миллисекунды' -> [using-explain-s017] 14.1.2. `EXPLAIN ANALYZE` score=0.875 query-plans/using-explain.md:345-366 ## 14.1.2. `EXPLAIN ANALYZE` <!-- section: USING-EXPLAIN-ANALYZE --> It is possible to check the accuracy of the planner's estimates by using `EXPLAIN`'s `ANALYZE` option. With this op | причина: Найти, что EXPLAIN ANALYZE сообщает о времени
модель -> read_file, search_docs
read_file path='query-plans/using-explain.md' -> query-plans/using-explain.md:345-380 chunk_ids: using-explain-s017, using-explain-s018 ## 14.1.2. `EXPLAIN ANALYZE` <!-- section: USING-EXPLAIN-ANALYZE --> It is possible to check the accuracy of the planner's estimates by using `EXPLAIN`'s `ANALYZE` option. With this option, `EX | причина: Прочитать, что именно показывает EXPLAIN ANALYZE и есть ли прогноз под нагрузкой
search_docs query='load testing concurrent users performance prediction' -> [using-explain-s023] 14.1.2. `EXPLAIN ANALYZE` score=0.827 query-plans/using-explain.md:485-499 Update on tenk1 (cost=5.06..225.23 rows=0 width=0) (actual time=1.634..1.635 rows=0 loops=1) -> Bitmap Heap Scan on tenk1 (cost=5.06..225.23 rows=100 width=10) (actual time=0.065..0.14 | причина: Проверить, есть ли в документации прогнозирование времени под нагрузкой
модель -> без вызова | Поиск закончен.  **Ответ:** В документации PostgreSQL 17 (разделы об индексах и EXPLAIN) нет способа предсказать, сколько миллисекунд займёт запрос на вашем сервере при 100 параллельных пользователях.  Что говорит документация:  - `EXPLAIN 
остановка: model_answered
```

## Выводы

Базовый режим делает один поиск и один вызов модели, поэтому его время короче и маршрут одинаковый для всех вопросов. Он зависит от того, попал ли нужный раздел в top-4 исходной формулировки. Агент может уточнить запрос, сменить поиск на точное совпадение или открыть файл по имени. За это он платит дополнительными вызовами и более длинным ответом. Общий бюджет контекста не дает агенту пересказать в итоговый ответ все, что он видел по дороге: лишние фрагменты остаются в журнале, но не в промпте финального ответа.

На вопросе про индекс по выражению базовый поиск вернул другие разделы, и ссылки ведут на них. Агент открыл `indexes/indexes-on-expressions.md` и ответил по этому файлу.

Имени счетчика сканирований в главе про индексы нет: страница 11.12 отсылает к общей статистике и к `EXPLAIN` для одного запроса. Агент открыл эту страницу и так и написал. Базовый поиск ее не вернул.



Проверка идентификатора ловит ссылку, которой не было в контексте. Она не доказывает, что фраза в ответе следует из текста фрагмента. Для этого нужен отдельный просмотр источника.

## Ответы на контрольные вопросы

1. Крупный фрагмент смешивает несколько тем, и нужный абзац может не попасть в top-k. Мелкий фрагмент чаще совпадает с формулировкой, но отрывает факт от условия, без которого ответ не собрать.
2. Если в журнале нужного идентификатора нет среди результатов поиска, это ошибка поиска. Если идентификатор был в выдаче, но не вошел в контекст из-за бюджета, сведения потерялись при сборке.
3. Полнотекстовый поиск ранжирует целые фрагменты по словам индекса и возвращает их идентификаторы. Grep ищет буквальную строку в файлах и возвращает путь и номер строки. Для запроса из нескольких терминов подходит BM25, для точного `EXPLAIN ANALYZE` — grep.
4. Папку стоит открыть, когда имя файла уже следует из темы, например раздел про уникальные индексы. С векторного поиска лучше начинать, когда вопрос перефразирован и не повторяет заголовок.
5. Проверка идентификатора смотрит, передавался ли фрагмент модели. Проверка факта смотрит, содержит ли текст этого фрагмента утверждение из ответа.
6. Малый лимит шагов уменьшает число вызовов и задержку. Агент может остановиться до того, как сменит неудачный способ поиска, и вернет частичный ответ или отказ.
