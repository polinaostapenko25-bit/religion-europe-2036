from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyreadstat
from scipy.stats import t


COUNTRY_CODE = 276
DIMENSIONS = {
    "Віра: вважає себе релігійною людиною": "believing",
    "Належність: має релігійну конфесію": "belonging",
    "Практика: відвідує служби щонайменше щомісяця": "practice",
}
COLS = ["S003", "S020", "X003", "S017", "F034", "F025", "F028"]


def read_country(path: Path, source: str, encoding: str | None) -> pd.DataFrame:
    kwargs = {"encoding": encoding} if encoding else {}
    df, meta = pyreadstat.read_sav(path, usecols=COLS, apply_value_formats=False, **kwargs)
    if COUNTRY_CODE not in set(df["S003"].dropna().astype(int)):
        return pd.DataFrame()
    df = df.loc[df.S003.eq(COUNTRY_CODE)].copy()
    df["джерело"] = source
    df["рік"] = pd.to_numeric(df.S020, errors="coerce")
    df["вага"] = pd.to_numeric(df.S017, errors="coerce")
    # В обох файлах S017 має мітку «вага»; нульова вага означає виключення.
    df.loc[df["вага"].le(0) | df["вага"].isna(), "вага"] = np.nan
    df["вік"] = pd.to_numeric(df.X003, errors="coerce")
    df.loc[~df["вік"].between(15, 110), "вік"] = np.nan
    df["когорта"] = ((df["рік"] - df["вік"]) // 10 * 10).astype("Int64")
    df["believing"] = df.F034.eq(1).astype(float).where(df.F034.isin([1, 2, 3]))
    df["belonging"] = df.F025.gt(0).astype(float).where(df.F025.between(0, 9))
    df["practice"] = df.F028.le(3).astype(float).where(df.F028.between(1, 8))
    return df


def weighted_rate(group: pd.DataFrame, column: str) -> tuple[float, int, float]:
    subset = group.loc[group[column].notna() & group["вага"].notna(), [column, "вага"]]
    if subset.empty or subset["вага"].sum() <= 0:
        return math.nan, 0, math.nan
    return float(np.average(subset[column], weights=subset["вага"])), len(subset), float(subset[column].mean())


def summarize(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(group_cols, dropna=False, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        base = dict(zip(group_cols, keys))
        for label, col in DIMENSIONS.items():
            rate, n, unweighted = weighted_rate(g, col)
            rows.append({**base, "вимір": label, "код_виміру": col, "частка": rate, "частка_незважена": unweighted, "n": n})
    return pd.DataFrame(rows)


def forecast(wave: pd.DataFrame, dimension: str, target: int = 2036) -> dict:
    x = wave["рік"].to_numpy(dtype=float)
    y = wave[dimension].to_numpy(dtype=float)
    n = len(x)
    slope, intercept = np.polyfit(x, y, 1)
    fitted = intercept + slope * x
    residual = y - fitted
    mse = float(np.sum(residual**2) / (n - 2))
    x0 = float(target)
    estimate = float(intercept + slope * x0)
    sxx = float(np.sum((x - np.mean(x)) ** 2))
    margin = float(t.ppf(.95, n - 2) * math.sqrt(mse * (1 + 1 / n + (x0 - np.mean(x)) ** 2 / sxx)))
    return {"оцінка": np.clip(estimate, 0, 1), "нижня_межа": np.clip(estimate - margin, 0, 1),
            "верхня_межа": np.clip(estimate + margin, 0, 1), "нахил_за_рік": slope,
            "кількість_хвиль": n}


def heldout(wave: pd.DataFrame, dimension: str) -> dict:
    ordered = wave.sort_values("рік")
    train, actual = ordered.iloc[:-1], ordered.iloc[-1]
    slope, intercept = np.polyfit(train["рік"], train[dimension], 1)
    estimate = float(np.clip(intercept + slope * actual["рік"], 0, 1))
    return {"рік": int(actual["рік"]), "вимір": next(k for k, v in DIMENSIONS.items() if v == dimension),
            "фактично": float(actual[dimension]), "прогноз": estimate,
            "похибка_п.п.": (estimate - float(actual[dimension])) * 100,
            "джерело_перевірки": actual["джерело"]}


def main() -> None:
    ap = argparse.ArgumentParser(description="Розрахунок вимірів релігійності для Німеччини")
    ap.add_argument("--evs", type=Path, required=True, help="Шлях до файлу EVS Trend")
    ap.add_argument("--wvs", type=Path, required=True, help="Шлях до файлу WVS Trend")
    ap.add_argument("--out", type=Path, required=True, help="Каталог для результатів")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    evs = read_country(a.evs, "EVS", "latin1")
    wvs = read_country(a.wvs, "WVS", None)
    df = pd.concat([evs, wvs], ignore_index=True)
    if df.empty:
        raise SystemExit("У файлах не знайдено Німеччину (код 276).")
    wave = summarize(df, ["джерело", "рік"])
    wave.to_csv(a.out / "оцінки_за_хвилями.csv", index=False, encoding="utf-8-sig")
    cohort = summarize(df.loc[df["когорта"].notna()], ["джерело", "рік", "когорта"])
    cohort.to_csv(a.out / "оцінки_за_когортами.csv", index=False, encoding="utf-8-sig")

    estimates, backcasts, source_estimates = [], [], []
    for label, dim in DIMENSIONS.items():
        series = wave.loc[wave["вимір"].eq(label)].sort_values("рік").copy()
        series[dim] = series["частка"]
        # Дані мають окремі річні опитування; хвилі різних програм лишаються окремими.
        estimates.append({"вимір": label, **forecast(series, dim)})
        backcasts.append(heldout(series, dim))
        for source, subset in series.groupby("джерело"):
            if len(subset) >= 3:
                source_estimates.append({"джерело": source, "вимір": label, **forecast(subset, dim)})
    # Основний діапазон охоплює окремі 90% прогнозні інтервали обох програм,
    # щоб розбіжності EVS/WVS не зникали під час об'єднання точок.
    for row in estimates:
        source_rows = [x for x in source_estimates if x["вимір"] == row["вимір"]]
        row["нижня_межа"] = min(x["нижня_межа"] for x in source_rows)
        row["верхня_межа"] = max(x["верхня_межа"] for x in source_rows)
        row["пояснення_діапазону"] = "охоплює 90% інтервали EVS і WVS окремо; не є єдиним 90% інтервалом"
    fcast = pd.DataFrame(estimates)
    fcast.to_csv(a.out / "прогноз_2036.csv", index=False, encoding="utf-8-sig")
    back = pd.DataFrame(backcasts)
    back.to_csv(a.out / "перевірка_на_минулій_хвилі.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(source_estimates).to_csv(a.out / "перевірка_чутливості_за_джерелом.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(10, 5.7))
    colors = ["#3f6fa5", "#d07b36", "#4d9479"]
    for (label, dim), color in zip(DIMENSIONS.items(), colors):
        series = wave.loc[wave["вимір"].eq(label)].sort_values("рік").copy()
        series[dim] = series["частка"]
        ax.scatter(series["рік"], series[dim] * 100, color=color, s=34, label=label)
        result = fcast.loc[fcast["вимір"].eq(label)].iloc[0].to_dict()
        ax.errorbar([2036], [result["оцінка"] * 100],
                    yerr=[[max(0, result["оцінка"] - result["нижня_межа"]) * 100],
                          [max(0, result["верхня_межа"] - result["оцінка"]) * 100]],
                    fmt="o", color=color, capsize=4)
        ax.plot([series["рік"].max(), 2036], [series[dim].iloc[-1] * 100, result["оцінка"] * 100],
                color=color, alpha=.55, linestyle="--")
    ax.set(title="Релігійність у Німеччині: опитування та оцінки на 2036 рік",
           xlabel="Рік опитування (EVS і WVS показані окремо)", ylabel="Частка респондентів, %")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(a.out / "релігійність_німеччина_2036.png", dpi=180)
    plt.close(fig)

    def pct(v: float) -> str: return f"{v*100:.1f}%"
    latest = wave.sort_values("рік").groupby("вимір", as_index=False).tail(1).set_index("вимір")
    rows = fcast.set_index("вимір")
    max_error = back["похибка_п.п."].abs().max()
    scenario = f"""# Релігія в Німеччині у 2036 році: віра, належність і практика

## Сценарій для широкої аудиторії

Опитування EVS і WVS показують різні сторони релігійності в Німеччині: самоопис віруючої людини, формальну конфесійну належність і щомісячну або частішу участь у богослужіннях. Це не тотожні речі. Людина може називати себе релігійною, не належати до конфесії або відвідувати служби лише зрідка. За найновішою доступною хвилею в цьому наборі оцінки становлять відповідно **{pct(latest.loc['Віра: вважає себе релігійною людиною','частка'])}**, **{pct(latest.loc['Належність: має релігійну конфесію','частка'])}** і **{pct(latest.loc['Практика: відвідує служби щонайменше щомісяця','частка'])}**. Це зважені частки відповідей, а не підрахунок членства за церковними реєстрами.

Проста лінійна екстраполяція дев'яти окремих хвиль до 2036 року дає центральні оцінки: віра — **{pct(rows.loc['Віра: вважає себе релігійною людиною','оцінка'])}** (сценарний діапазон {pct(rows.loc['Віра: вважає себе релігійною людиною','нижня_межа'])}–{pct(rows.loc['Віра: вважає себе релігійною людиною','верхня_межа'])}); належність — **{pct(rows.loc['Належність: має релігійну конфесію','оцінка'])}** ({pct(rows.loc['Належність: має релігійну конфесію','нижня_межа'])}–{pct(rows.loc['Належність: має релігійну конфесію','верхня_межа'])}); щомісячна практика — **{pct(rows.loc['Практика: відвідує служби щонайменше щомісяця','оцінка'])}** ({pct(rows.loc['Практика: відвідує служби щонайменше щомісяця','нижня_межа'])}–{pct(rows.loc['Практика: відвідує служби щонайменше щомісяця','верхня_межа'])}). Діапазон для кожного показника — об'єднання нижньої та верхньої меж окремих 90% прогнозних інтервалів EVS і WVS, обрізаних до 0–100%; це не один спільний інтервал із 90% імовірністю. Ширина діапазонів відображає невизначеність і відмінності джерел.

Когортні таблиці дають змогу порівняти покоління, опитані в різні роки. Якщо молодші когорти рідше називають себе релігійними або відвідують служби, це може вказувати на поколіннєву зміну. Але кожна хвиля є повторним поперечним опитуванням, а не спостереженням за тими самими людьми. Вік, історичний момент, міграція та склад вибірки можуть пояснювати частину відмінностей. Тому десятирічні когорти тут описують зрізи опитаних, а не доведений життєвий шлях покоління.

Єдиного напряму змін ці дані не підтверджують: у хвилях EVS усі три показники загалом знижуються, тоді як тренди WVS дають дещо вищі оцінки на майбутнє. Тому обережний сценарій на 2036 рік — не раптове зникнення релігії, а різнорідна картина: регулярна практика лишається менш поширеною за самоопис віри й конфесійну належність, а масштаб останніх двох показників залежить від того, якому джерелу довіряти. Формальна належність і регулярне відвідування не дають підстав автоматично виснувати про силу приватної віри. Окрема межа порівняння: хвиля EVS 1981 року представляє лише Західну Німеччину. Отже, довгий тренд і когортні різниці частково змішують зміну територіального охоплення з історичною зміною. У ретроспективній перевірці, де останню хвилю відкладено, найбільша абсолютна розбіжність між оцінкою та фактичним значенням склала **{max_error:.1f} відсоткового пункта**. Одна така перевірка не вимірює точність для всіх майбутніх сценаріїв. Результат залежить від продовження лінійного тренду, відмінностей між EVS і WVS, формулювань запитань і того, чи не з'являться нові суспільні потрясіння.

**Метод:** зважені частки у кожній країно-хвилі; три індикатори аналізувалися окремо; для EVS та WVS побудовано окремі лінійні тренди з 90% прогнозними інтервалами, а основний сценарний діапазон охоплює межі обох джерел; ретропрогноз — прогноз для останньої хвилі, побудований на попередніх хвилях. Хвилі EVS і WVS не об'єднувалися в одну точку, якщо вони проведені в різні роки.
"""
    (a.out / "Сценарій_2036.md").write_text(scenario, encoding="utf-8")

    audit = {
        "країна": "Німеччина", "код_ISO": COUNTRY_CODE,
        "файлів": {"EVS": a.evs.name, "WVS": a.wvs.name},
        "респондентів_загалом": int(len(df)), "кількість_країнохвиль": int(df.groupby(["джерело", "рік"]).ngroups),
        "хвилі": wave[["джерело", "рік"]].drop_duplicates().sort_values(["рік", "джерело"]).to_dict("records"),
        "коди": {"F034": "1=релігійна людина; 2=нерелігійна; 3=переконаний атеїст", "F025": "0=без конфесії; 1–9=конфесійна належність", "F028": "1–3=щонайменше раз на місяць", "X003": "вік; значення 82+ у хвилі EVS 2017 топ-кодоване", "S017": "вага; нульові/відсутні ваги виключено"},
        "обмеження": ["Вибірки поперечні, а не панельні.", "Когорту наближено як рік опитування мінус вік; день народження невідомий.", "Хвиля EVS 1981 охоплює лише Західну Німеччину.", "90% прогнозний інтервал лінійної регресії не враховує повний дизайн вибірки та зміни формулювань.", "Останні доступні хвилі файлів не є синхронними; джерело кожної хвилі збережено."],
    }
    import json
    (a.out / "аудит_даних.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
