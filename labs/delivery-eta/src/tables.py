def number(value, decimals=3):
    return f"{value:.{decimals}f}".replace(".", ",") if value is not None else "—"


def table(columns, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in (columns, ["---"] * len(columns), *rows))


def render_tables(offline, performance, events, update):
    splits = [[name, row["total"], row["included"], row["excluded_immature"], row["excluded_late_labels"]]
              for name, row in offline["splits"].items()]
    ladder = [[name, number(mae), "да" if name == offline["chosen"] else "—"]
              for name, mae in offline["validation_mae"].items()]
    test = []
    for version, scopes in offline["test"].items():
        for scope, row in scopes.items():
            test.append([version, scope, row["n"], number(row["mae_hours"]),
                         number(row["underestimate_hours"]), row["underestimated"],
                         number(row["coverage"] * 100, 2), number(row["mean_width_hours"], 2)])
    load = []
    for name in ("scan", "indexed"):
        row = performance[name]
        http, memory = row["http"], row["memory"]
        load.append([
            name, http["n"], number(min(run["good_rps"] for run in http["runs"]), 2),
            number(http["median_ms"]), number(http["p95_ms"]), number(http["scheduled_p95_ms"]),
            number(row["lookup"]["p95_ms"], 5), number(row["model_only"]["p95_ms"], 5),
            memory["allocated_bytes"], memory["peak_build_bytes"], memory["cache_serialized_bytes"],
        ])
    incident = [
        [row["day"], row["from_mode"], row["action"], row["v1"]["n"], row["v2"]["n"],
         row["v2"]["errors"], number(row["rain_monitor"]["observed"] * 100, 1),
         "да" if row["rain_monitor"]["alert"] else "—"]
        for row in events if row["day"] <= events[0]["day"] + 7
    ]
    update_rows = []
    for name in ("current", "candidate"):
        row = update["quality"][name]["all"]
        update_rows.append([name, row["n"], number(row["mae_hours"]), number(row["underestimate_hours"]),
                            number(row["coverage"] * 100, 1), number(row["mean_width_hours"], 2)])

    return "\n\n".join([
        "# Таблицы результатов",
        "## Разбиение по времени",
        table(["Часть", "Всего", "Вошло", "Незрелые", "Поздние метки"], splits),
        "## Валидация",
        table(["Ступень", "MAE, ч", "Выбрана"], ladder),
        "## Тест и срезы",
        table(["Версия", "Срез", "Заказов", "MAE, ч", "Недооценка, ч", "Случаев недооценки",
               "Покрытие, %", "Ширина, ч"], test),
        "## HTTP и хранилище",
        table(["Режим", "Запросов", "Полезных запросов/с", "HTTP p50, мс", "HTTP p95, мс",
               "От расписания p95, мс", "Признак p95, мс", "Модель p95, мс",
               "Аллокации, байт", "Пик сборки, байт", "Кеш, байт"], load),
        "## Воспроизведение инцидента",
        table(["День", "Режим", "Решение", "v1", "v2", "Ошибок v2", "Дождь, %", "Сдвиг"], incident),
        "## Отложенный допуск обновления",
        table(["Версия", "Заказов", "MAE, ч", "Недооценка, ч", "Покрытие, %", "Ширина, ч"], update_rows),
        f"Решение — `{update['decision']}`. HTTP p95 кандидата — {number(update['service']['p95_ms'])} мс.",
    ]) + "\n"
