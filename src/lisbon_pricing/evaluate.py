"""Final evaluation on the test set: `uv run python -m lisbon_pricing.evaluate`.

Writes the tables in reports/teste_*.csv and the figures. No choice depends on this script.
"""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from lisbon_pricing.config import REPORTS_DIR, SEED
from lisbon_pricing.data import load_development, load_listings
from lisbon_pricing.features import MODEL_FEATURES, build_features
from lisbon_pricing.metrics import interval_metrics, price_metrics
from lisbon_pricing.models import MedianBaseline, finish_interval, make_ridge
from lisbon_pricing.plotting import BLUE, INK, MUTED, ORANGE, save, set_style
from lisbon_pricing.reasons import AMENITY_LABELS, ROOM_LABELS, group_shap, shap_values, top_reasons
from lisbon_pricing.splits import split_test
from lisbon_pricing.train import MODEL_FILE

PRICE_BANDS = [0, 60, 100, 150, 250, 400, np.inf]
BAND_LABELS = ["até 60 €", "60–100 €", "100–150 €", "150–250 €", "250–400 €", "mais de 400 €"]


def host_bootstrap(test: pd.DataFrame, errors: pd.DataFrame, repeats: int = 2000) -> pd.DataFrame:
    """95% confidence intervals for column means.

    Resamples hosts, not listings: listings of one host are similar, so treating them as
    independent would make the intervals too narrow.
    """
    sums = errors.groupby(test["host_group"].to_numpy()).sum().to_numpy()
    counts = test.groupby("host_group").size().to_numpy()
    draws = np.random.default_rng(SEED).integers(0, len(counts), (repeats, len(counts)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
    low, high = np.percentile(means, [2.5, 97.5], axis=0)
    return pd.DataFrame({"low": low, "high": high}, index=errors.columns)


def by_segment(test: pd.DataFrame, predicted: pd.DataFrame, segment: pd.Series) -> pd.DataFrame:
    """Error, bias and interval coverage for each group of listings."""
    price = test["price_night"]
    estimate = np.exp(predicted["mid"])
    frame = pd.DataFrame(
        {
            "error": (estimate - price).abs(),
            "ape": (estimate / price - 1).abs(),
            "bias": estimate / price - 1,
            "inside": price.between(np.exp(predicted["low"]), np.exp(predicted["high"])),
            "price": price,
        }
    )
    groups = frame.groupby(segment, observed=True)
    return pd.DataFrame(
        {
            "n": groups.size(),
            "preco_mediano": groups["price"].median(),
            "mae_eur": groups["error"].mean(),
            "erro_mediano": groups["ape"].median(),
            "desvio_mediano": groups["bias"].median(),
            "cobertura": groups["inside"].mean(),
        }
    )


def plot_errors(parishes: pd.DataFrame, bands: pd.DataFrame) -> None:
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 5.6), gridspec_kw={"width_ratios": [1.1, 1]}
    )
    shown = parishes[parishes["n"] >= 20].sort_values("erro_mediano")
    left.barh(shown.index, shown["erro_mediano"], color=BLUE, height=0.65)
    for i, row in enumerate(shown.itertuples()):
        text = f"{row.erro_mediano:.0%}  (n={row.n})"
        left.annotate(
            text, (row.erro_mediano, i), xytext=(4, 0), textcoords="offset points",
            va="center", fontsize=8, color=MUTED,
        )  # fmt: skip
    left.margins(x=0.2)
    left.xaxis.set_visible(False)
    left.grid(visible=False)
    left.set_title("Erro mediano por freguesia (20 ou mais anúncios)")

    right.bar(bands.index.astype(str), bands["desvio_mediano"], color=BLUE, width=0.65)
    right.axhline(0, color=MUTED, linewidth=0.8)
    for i, value in enumerate(bands["desvio_mediano"]):
        offset = 4 if value >= 0 else -13
        right.annotate(
            f"{value:+.0%}", (i, value), xytext=(0, offset), textcoords="offset points", ha="center"
        )
    right.margins(y=0.15)
    right.yaxis.set_major_formatter(lambda value, _: f"{value:+.0%}")
    right.grid(axis="x", visible=False)
    right.tick_params(axis="x", labelsize=8)
    right.set_title("Desvio mediano da estimativa, por preço real")
    fig.tight_layout()
    save(fig, "10_erros")


def plot_intervals(test: pd.DataFrame, predicted: pd.DataFrame) -> None:
    """Real prices against the interval, with listings sorted by estimate."""
    sample = predicted.sample(150, random_state=SEED).sort_values("mid")
    price = test.loc[sample.index, "price_night"]
    inside = price.between(np.exp(sample["low"]), np.exp(sample["high"])).to_numpy()
    x = np.arange(len(sample))
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.fill_between(
        x, np.exp(sample["low"]), np.exp(sample["high"]), color="#cce3fd", label="Intervalo 10–90"
    )
    ax.plot(x, np.exp(sample["mid"]), color=BLUE, linewidth=2, label="Estimativa")
    ax.scatter(x[inside], price[inside], s=14, color=INK, label="Preço real, dentro")
    ax.scatter(x[~inside], price[~inside], s=28, color=ORANGE, marker="D", label="Preço real, fora")
    ax.set_yscale("log")
    ax.set_yticks([50, 100, 200, 400, 800], ["50 €", "100 €", "200 €", "400 €", "800 €"])
    ax.minorticks_off()
    ax.set_xticks([])
    ax.set_xlabel("150 anúncios de teste escolhidos ao acaso, por ordem da estimativa")
    ax.set_title("Intervalos de preço no conjunto de teste")
    ax.legend(ncols=2, loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "11_intervalos")


def plot_shap(values: pd.DataFrame, X: pd.DataFrame) -> pd.Series:
    """Global importance by group, and how each value moves the price."""
    groups = group_shap(values)
    names = {name: label.capitalize() for name, label in AMENITY_LABELS.items()}
    importance = np.exp(groups.abs().mean()).sub(1).rename(names).sort_values(ascending=False)

    shown = importance[:12][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.barh(shown.index, shown, color=BLUE, height=0.65)
    for i, value in enumerate(shown):
        ax.annotate(
            f"{value:.1%}", (value, i), xytext=(4, 0), textcoords="offset points", va="center"
        )
    ax.margins(x=0.12)
    ax.xaxis.set_visible(False)
    ax.grid(visible=False)
    ax.set_title("Quanto cada fator muda o preço, em média")
    save(fig, "12_shap_global")

    labels = {
        "accommodates": "Capacidade",
        "bedrooms": "Quartos",
        "bathrooms": "Casas de banho",
        "distance_centre_km": "Distância ao centro",
        "latitude": "Latitude",
        "longitude": "Longitude",
        "number_of_reviews": "Número de reviews",
        "number_of_reviews_ltm": "Reviews no último ano",
        "review_scores_rating": "Avaliação geral",
        "review_scores_cleanliness": "Avaliação da limpeza",
        "review_scores_location": "Avaliação da localização",
        "quote_lead_days": "Antecedência (dias)",
        "quote_nights": "Noites",
        "amenity_count": "Número de comodidades",
    } | names
    numeric = [feature for feature in X if feature in labels]
    numeric = values[numeric].abs().mean().nlargest(13).index.tolist()
    explanation = shap.Explanation(
        values[numeric].to_numpy(),
        data=X[numeric].to_numpy(dtype=float),
        feature_names=[labels[feature] for feature in numeric],
    )
    plt.figure()
    np.random.seed(SEED)  # shap spreads the dots at random
    shap.plots.beeswarm(explanation, max_display=13, show=False, plot_size=(9, 6))
    ax = plt.gca()
    ax.set_xlabel("Efeito no logaritmo do preço (0,1 ≈ +10 %)")
    colorbar = plt.gcf().axes[-1]
    colorbar.set_yticklabels(["Baixo", "Alto"])
    colorbar.set_ylabel("Valor da característica")
    save(plt.gcf(), "13_shap_detalhe")
    return importance


def local_examples(
    model: object, test: pd.DataFrame, X: pd.DataFrame, predicted: pd.DataFrame
) -> str:
    """Explain three listings chosen by rule, not by hand, so they are not cherry-picked."""
    error = (np.exp(predicted["mid"]) / test["price_night"] - 1).abs()
    price = test["price_night"]
    whole, room = test["room_type"] == "Entire home/apt", test["room_type"] == "Private room"
    chosen = {
        "Casa inteira com preço mediano": (price - price[whole].median()).abs()[whole].idxmin(),
        "Quarto privado com preço mediano": (price - price[room].median()).abs()[room].idxmin(),
        "O maior erro relativo do teste": error.idxmax(),
    }
    lines = []
    for title, row in chosen.items():
        low, mid, high = np.exp(predicted.loc[row, ["low", "mid", "high"]])
        kind = ROOM_LABELS[test.loc[row, "room_type"]]
        lines += [
            f"**{title}** ({kind}, {test.loc[row, 'freguesia']}). "
            f"Preço real: {price[row]:.0f} €. Estimativa: {mid:.0f} € "
            f"(intervalo {low:.0f}–{high:.0f} €).",
            "",
        ]
        for reason, effect in top_reasons(model, X.loc[[row]]).itertuples(index=False):
            lines.append(f"- {reason}: {effect:+.0%}".replace("%", " %"))
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    set_style()
    development, y_dev = load_development()
    listings = load_listings()
    test = listings.iloc[split_test(listings)[1]].reset_index(drop=True)
    y = np.log(test["price_night"])
    X_dev, X = build_features(development), build_features(test)

    model = joblib.load(MODEL_FILE)
    predicted = model.predict(X[MODEL_FEATURES])
    estimates = {
        "Mediana por freguesia e tipo": MedianBaseline().fit(X_dev, y_dev).predict(X),
        "Ridge": make_ridge().fit(X_dev[MODEL_FEATURES], y_dev).predict(X[MODEL_FEATURES]),
        "LightGBM": predicted["mid"].to_numpy(),
    }
    scores = pd.DataFrame({name: price_metrics(y, p) for name, p in estimates.items()}).T
    errors = pd.DataFrame(
        {name: (np.exp(p) - test["price_night"]).abs() for name, p in estimates.items()}
    )
    inside = (y >= predicted["low"]) & (y <= predicted["high"])
    limits = host_bootstrap(test, errors.assign(cobertura=inside.astype(float)))
    scores = scores.join(limits.add_prefix("mae_ic_"))

    raw = pd.DataFrame({k: m.predict(X[MODEL_FEATURES]) for k, m in model.models_.items()})
    coverage = pd.DataFrame(
        {
            "Sem calibração": interval_metrics(y, finish_interval(raw, 0)),
            "Com calibração": interval_metrics(y, predicted),
        }
    ).T

    tables = {
        "modelos": scores,
        "intervalos": coverage,
        "tipo": by_segment(test, predicted, test["room_type"].map(ROOM_LABELS)),
        "freguesia": by_segment(test, predicted, test["freguesia"]),
        "preco": by_segment(
            test, predicted, pd.cut(test["price_night"], PRICE_BANDS, labels=BAND_LABELS)
        ),
        "capacidade": by_segment(
            test, predicted, pd.cut(test["accommodates"], [0, 2, 4, 6, 16]).astype(str)
        ),
    }
    values, _ = shap_values(model.models_["mid"], X[MODEL_FEATURES])
    tables["shap"] = plot_shap(values, X[MODEL_FEATURES]).to_frame("efeito_medio")
    for name, table in tables.items():
        table.round(4).to_csv(REPORTS_DIR / f"teste_{name}.csv")
        print(f"\n{name}\n{table.round(3).to_string()}")
    print("\nCoverage 95% CI:", limits.loc["cobertura"].round(3).to_dict())
    gain = (errors["Ridge"] - errors["LightGBM"]).to_frame("gain")
    print("Ridge minus LightGBM, 95% CI:", host_bootstrap(test, gain).round(1).to_dict("records"))

    plot_errors(tables["freguesia"], tables["preco"])
    plot_intervals(test, predicted)
    examples = local_examples(model.models_["mid"], test, X, predicted)
    (REPORTS_DIR / "teste_exemplos.md").write_text(examples, encoding="utf-8", newline="\n")
    print(f"\n{examples}")


if __name__ == "__main__":
    main()
