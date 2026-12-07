"""Графики и таблицы для анализа сессий Shanghai Telecom."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter, MaxNLocator

from telecom_baseline.incident_demo import CONTROL, INCIDENT

BLUE, RED, GREEN = "#2055BF", "#BE292D", "#23793B"
INK, MUTED, GRID = "#172B44", "#53657B", "#E4EBF3"
METHODS = {
    "global_median": ("Общая медиана", RED),
    "hierarchical": ("Медиана по группам", BLUE),
    "catboost": ("CatBoost", GREEN),
    "station_transition": ("По переходам", BLUE),
    "persistence": ("Та же станция", RED),
    "global_popularity": ("По популярности", MUTED),
    "catboost_change_ranker": ("Ранкер смен", GREEN),
    "catboost_two_stage": ("Два этапа", "#77509A"),
    "zero": ("Нулевой прогноз", RED),
    "previous_day": ("Сутки назад", BLUE),
    "seasonal_week": ("Неделю назад", "#5894DF"),
}
LABELS = {
    **{key: name for key, (name, _) in METHODS.items()},
    "train": "Обучение", "validation": "Проверка", "test": "Тест",
    "out_of_scope": "До июня", "august": "Август", "september": "Сентябрь",
    "october": "Октябрь", "november": "Ноябрь",
    "august__september": "Август и сентябрь",
    "september__october": "Сентябрь и октябрь",
    "all transitions": "Все переходы", "real changes": "Смена станции",
    "low": "Низкая", "medium": "Средняя", "high": "Высокая", "cold": "Без истории",
    "cold_users": "Новые", "warm_users": "С историей",
    "active_hours": "Есть сессии", "zero_hours": "Пустые часы",
    "top": "Самые быстрые", "borderline": "Вблизи порога", "random": "Случайные",
}


def configure_plots():
    sns.set_theme(style="whitegrid", font="DejaVu Sans", rc={
        "figure.dpi": 112, "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "grid.color": GRID, "axes.edgecolor": GRID, "grid.linewidth": 0.8,
        "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.titlelocation": "left", "axes.titlepad": 12,
        "axes.titleweight": "bold", "axes.titlesize": 12, "axes.axisbelow": True,
        "figure.constrained_layout.use": True,
    })


def number(value, digits=0):
    return f"{value:.{digits}f}".replace(".", ",")


def table(data, columns, digits=2):
    """Показываем числа в заданных единицах без служебного индекса."""
    def format_value(value, label):
        if pd.isna(value):
            return "н/д"
        if isinstance(value, str):
            return LABELS.get(value, value)
        if isinstance(value, (pd.Timestamp, np.datetime64)):
            return pd.Timestamp(value).strftime("%d.%m %H:%M:%S")
        if label.endswith(", %"):
            return number(value * 100, 2)
        if isinstance(value, (int, np.integer)):
            return str(value) if label in {"Станция", "Откуда", "Куда"} else number(value)
        return number(value, 4 if label in {"MRR@5", "ARI", "Силуэт"} else digits)

    formatted = pd.DataFrame({
        label: [format_value(value, label) for value in data[key]]
        for key, label in columns.items()
    })
    return formatted.style.hide(axis="index").set_properties(
        **{"text-align": "right", "white-space": "nowrap"}
    )


def bars(ax, labels, values, colors, title, xlabel, ylabel, digits=2):
    positions = np.arange(len(labels))
    series = ax.barh(positions, values, color=colors, height=0.62)
    ax.set_yticks(positions, labels, fontsize=9)
    ax.invert_yaxis()
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel, xlim=(0, max(values) * 1.36 or 1))
    ax.bar_label(series, [number(v, digits) for v in values], padding=4, fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))


def compare(data, panels, digits=2):
    """На каждой панели сравниваем методы по одной метрике."""
    labels, colors = zip(*(METHODS[name] for name in data["method"]), strict=True)
    _, axes = plt.subplots(1, len(panels), figsize=(11.5, 3.2))
    for ax, (metric, title, unit) in zip(axes, panels, strict=True):
        factor = 100 if unit.endswith("%") else 1
        bars(ax, labels, data[metric] * factor, colors, title, unit, "Метод", digits)
        if metric.startswith("top_"):
            ax.set_xlim(0, 100)


def monthly(data):
    labels = ["Июнь", "Июль", "Август", "Сентябрь", "Октябрь", "Ноябрь"]
    names = [labels[int(month) % 100 - 6] for month in data.index]
    _, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))
    bars(axes[0], names, data["sessions"] / 1e6, BLUE,
         "Сколько сессий записали по месяцам", "Число сессий, млн", "Месяц")
    bars(axes[1], names, data["missing"] * 100, RED,
         "Как часто нет координат", "Доля сессий, %", "Месяц")


def duration_distribution(sample):
    _, ax = plt.subplots(figsize=(10.5, 3.8))
    bins = np.linspace(0, np.log1p(sample["duration_seconds"].max()), 46)
    for column, label, color in [
        ("duration_seconds", "Фактическая длительность", INK),
        ("predicted_duration_seconds", "Медиана по группам", BLUE),
    ]:
        values = np.log1p(sample[column])
        ax.hist(values, bins=bins, weights=np.full(len(values), 100 / len(values)),
                histtype="step", linewidth=2, color=color, label=label)
    ticks = [0, 10, 60, 300, 900, 3600, 10800]
    ax.set_xticks(np.log1p(ticks), labels=[number(v) for v in ticks])
    ax.set(title="Как распределились длительности и прогнозы в октябре",
           xlabel="Длительность, с (шкала log1p)", ylabel="Доля сессий, %")
    ax.legend(loc="upper left", frameon=False)


def station_history(example, station):
    _, ax = plt.subplots(figsize=(11.5, 4.1))
    ax.plot(example.hour_start, example.session_count, color=INK,
            label="Фактическая нагрузка", lw=1.6)
    ax.plot(example.hour_start, example.predicted_session_count,
            color=METHODS["seasonal_week"][1], label="Неделю назад", lw=1.4, linestyle="--")
    ax.set(title=f"Как менялась нагрузка станции {station} в первые две недели октября",
           xlabel="Дата", ylabel="Начавшиеся сессии, шт./ч")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)


def _activity_color(group):
    if group == "Высокая":
        return GREEN
    if group == "Низкая":
        return BLUE
    rank = int(group.split()[-1])
    return plt.get_cmap("tab10")(rank - 1)


def clusters(selection, profiles):
    _, axes = plt.subplots(1, 2, figsize=(11.5, 3.5))
    axes[0].plot(selection.clusters, selection.silhouette, color=BLUE, marker="o")
    axes[0].set(title="Как выбираем число кластеров",
                xlabel="Число кластеров", ylabel="Средний силуэт", xticks=selection.clusters)
    bars(axes[1], profiles["group"], profiles.session_count, profiles["group"].map(_activity_color),
         "Сколько сессий приходится на пользователя",
         "Среднее число сессий, шт.", "Активность")


def stability(comparisons, profiles):
    _, axes = plt.subplots(1, 2, figsize=(11.5, 3.5))
    bars(axes[0], comparisons["comparison"].map(LABELS), comparisons.ari, BLUE,
         "Сходство групп в соседние месяцы", "ARI", "Период", 4)
    for group, part in profiles.groupby("group", sort=False):
        axes[1].plot(part.month.map(LABELS), part.unique_stations, marker="o",
                     color=_activity_color(group), label=group)
    axes[1].set(title="Сколько станций посещает пользователь",
                xlabel="Месяц", ylabel="Среднее число станций, шт.")
    axes[1].legend(title="Активность", loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)


def movements(examples):
    _, ax = plt.subplots(figsize=(10.5, 4.2))
    for group, color in [("top", RED), ("borderline", BLUE), ("random", GREEN)]:
        rows = examples.loc[examples.review_group == group]
        ax.scatter(rows.gap_seconds, rows.distance_km, label=LABELS[group],
                   color=color, s=45, alpha=0.75)
    ax.set(xscale="log", yscale="log", title="Переходы с расчётной скоростью выше 1000 км/ч",
           xlabel="Пауза между сессиями, с (лог. шкала)",
           ylabel="Расстояние, км (лог. шкала)")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)


def errors_by_month(metrics):
    _, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    for ax, task, baseline, title, unit in [
        (axes[0], "duration", "hierarchical", "Ошибка прогноза длительности", "MAE, с"),
        (axes[1], "station_load", "zero", "Ошибка прогноза нагрузки", "MAE, сессий/ч"),
    ]:
        rows = metrics.loc[metrics.task == task]
        for method in [baseline, "catboost"]:
            part = rows.loc[rows.method == method]
            label, color = METHODS[method]
            ax.plot(part.window.map(LABELS), part.mae, marker="o", color=color, label=label)
        ax.set(title=title, xlabel="Месяц проверки", ylabel=unit)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False)


def incident(timeline, start, end):
    """Сравниваем поток подключений и длительность паузы к концу часа."""
    original = timeline.loc[timeline.scenario == CONTROL]
    changed = timeline.loc[timeline.scenario == INCIDENT]
    times = pd.DatetimeIndex(changed.hour_start).append(
        pd.DatetimeIndex([changed.decision_time.iloc[-1]])
    )
    station = changed.station_id.iloc[0]
    _, (counts, pause) = plt.subplots(2, 1, figsize=(10.8, 6.5))
    for ax in (counts, pause):
        ax.axvspan(start, end, color=RED, alpha=0.07, label="Инцидент")
        ax.set(xlim=(times[0], times[-1]), xlabel="Время, ч:мин")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

    counts.stairs(original.observed, times, baseline=None, color=BLUE,
                  label=CONTROL, linewidth=3.3)
    counts.stairs(changed.observed, times, baseline=None, color=RED,
                  label=INCIDENT, linestyle="--", linewidth=2)
    counts.stairs(changed.expected, times, baseline=None, color=GREEN,
                  label="Среднее по истории", linewidth=1.8)
    counts.set(title=f"Подключения к станции {station} за {start:%d.%m.%Y}",
               ylabel="Новые сессии, шт./ч", ylim=(-0.7, None))
    counts.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    pause.plot(original.decision_time, original.elapsed_min, color=BLUE, marker="o",
               label=CONTROL)
    pause.plot(changed.decision_time, changed.elapsed_min, color=RED, marker="o",
               linestyle="--", label=INCIDENT)
    pause.axhline(changed.threshold_min.iloc[0], color=MUTED, linestyle=":", label="Порог")
    for signal in changed.loc[changed.alert].itertuples():
        pause.scatter(signal.decision_time, signal.elapsed_min, color=RED, s=85, zorder=4)
        pause.annotate(f"Сигнал в {signal.decision_time:%H:%M}",
                       (signal.decision_time, signal.elapsed_min), xytext=(-6, 25),
                       textcoords="offset points", ha="right", color=RED,
                       arrowprops={"arrowstyle": "->", "color": RED})
    pause.set(title="Сколько времени прошло с последнего подключения к концу часа",
              ylabel="Пауза, мин")
    for ax in (counts, pause):
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)


def episode_starts(daily):
    _, ax = plt.subplots(figsize=(10.5, 3.8))
    for month, rows in daily.groupby("month", sort=False):
        ax.plot(rows["day"].dt.day, rows["episodes"], label=month,
                color={"Октябрь": BLUE, "Ноябрь": GREEN}[month], marker=".", linewidth=1.6)
    ax.set(title="В какие дни начиналось больше эпизодов",
           xlabel="День месяца", ylabel="Новые эпизоды, шт.", ylim=(0, None))
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)

