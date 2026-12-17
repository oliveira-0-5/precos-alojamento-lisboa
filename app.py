"""Streamlit app: price map of Lisbon and nightly price calculator."""

import html

import folium
import pandas as pd
import streamlit as st
from branca.colormap import LinearColormap
from streamlit_folium import st_folium

from lisbon_pricing.config import CITY_CENTRE
from lisbon_pricing.estimate import Estimate, Estimator, Home
from lisbon_pricing.reasons import AMENITY_LABELS

DISCLAIMER = (
    "Estimativa baseada em preços anunciados no Inside Airbnb. Não é aconselhamento comercial."
)
BLUES = ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"]
CALCULATOR, PRICE_MAP, ABOUT = "Calculadora", "Mapa de preços", "Sobre o modelo"

ROOM_TYPES = {
    "Casa inteira": "Entire home/apt",
    "Quarto privado": "Private room",
    "Quarto partilhado": "Shared room",
}
PROPERTY_GROUPS = {
    "Apartamento": "apartment",
    "Moradia": "house",
    "Apartamento com serviços": "serviced",
    "Hostel ou guesthouse": "guesthouse",
    "Hotel": "hotel",
}
WEEKEND = {"Nenhuma": 0.0, "Parte delas": 0.5, "Todas": 1.0}

STYLE = """
<style>
.block-container {max-width: 1180px; padding-top: 2.5rem;}
.price {font-size: 3.2rem; font-weight: 700; line-height: 1.1; margin: 0;}
.price small {font-size: 1.1rem; font-weight: 400; color: #666;}
.range {position: relative; height: 10px; border-radius: 5px; background: #cce3fd;
        margin: 1.2rem 0 .4rem;}
.range span {position: absolute; top: -4px; width: 4px; height: 18px; border-radius: 2px;
             background: #0e3d7e;}
.scale {height: 10px; border-radius: 5px; margin-bottom: .3rem;}
.ends {display: flex; justify-content: space-between; color: #444; font-size: .95rem;}
.reason {display: grid; grid-template-columns: 1fr 92px 52px; gap: .6rem; align-items: center;
         padding: .45rem 0; border-bottom: 1px solid #eee; font-size: .95rem;}
.track {position: relative; height: 10px;}
.track::before {content: ""; position: absolute; left: 50%; top: -3px; bottom: -3px;
                width: 1px; background: #bbb;}
.track i {position: absolute; height: 10px; border-radius: 2px;}
.reason b {text-align: right; font-variant-numeric: tabular-nums;}
</style>
"""


@st.cache_resource
def load_estimator() -> Estimator:
    return Estimator()


def euros(value: float) -> str:
    return f"{value:,.0f} €".replace(",", " ")


def decimal(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def base_map(zoom: int = 12) -> folium.Map:
    centre = (CITY_CENTRE[0] + 0.035, CITY_CENTRE[1] - 0.015)
    return folium.Map(location=centre, zoom_start=zoom, tiles="OpenStreetMap")


def price_map(estimator: Estimator) -> folium.Map:
    """Median price of each parish, with the number of listings in the tooltip."""
    parishes = estimator.meta["parishes"]
    prices = [parish["median_price"] for parish in parishes.values()]
    scale = LinearColormap(BLUES, vmin=min(prices), vmax=max(prices))

    features = []
    for area in estimator.geojson["features"]:
        name = area["properties"]["freguesia"]
        parish = parishes[name]
        properties = {
            "freguesia": name,
            "colour": scale(parish["median_price"]),
            "price": euros(parish["median_price"]),
            "listings": euros(parish["listings"]).removesuffix(" €"),
        }
        features.append({**area, "properties": properties})

    city = base_map()
    folium.GeoJson(
        {"type": "FeatureCollection", "features": features},
        style_function=lambda area: {
            "fillColor": area["properties"]["colour"],
            "fillOpacity": 0.9,
            "color": "white",
            "weight": 1.5,
        },
        highlight_function=lambda _: {"weight": 3, "color": "#191919"},
        tooltip=folium.GeoJsonTooltip(
            fields=["freguesia", "price", "listings"],
            aliases=["Freguesia", "Preço mediano", "Anúncios"],
        ),
    ).add_to(city)
    return city


def pick_location(estimator: Estimator) -> tuple[float, float, str]:
    """Location chosen by parish or by clicking on the map."""
    parishes = estimator.meta["parishes"]
    mode = st.radio("Localização", ["Escolher a freguesia", "Clicar no mapa"], horizontal=True)
    if mode == "Escolher a freguesia":
        names = sorted(parishes, key=lambda name: name.replace("Á", "A"))
        name = st.selectbox("Freguesia", names, index=names.index("Arroios"))
        return parishes[name]["latitude"], parishes[name]["longitude"], name

    default = parishes["Arroios"]
    point = st.session_state.get("point", (default["latitude"], default["longitude"]))
    city = base_map(zoom=11)
    folium.GeoJson(
        estimator.geojson,
        style_function=lambda _: {"fillOpacity": 0.05, "color": "#257de0", "weight": 1},
        interactive=False,
    ).add_to(city)
    # The marker goes in a separate layer, so a click does not reload the whole map.
    marker = folium.FeatureGroup(name="point")
    marker.add_child(
        folium.CircleMarker(
            point, radius=8, color="white", weight=2, fill_color="#f47230", fill_opacity=1
        )
    )
    result = st_folium(
        city,
        feature_group_to_add=marker,
        height=320,
        use_container_width=True,
        returned_objects=["last_clicked"],
        key="picker",
    )
    clicked = result.get("last_clicked")
    if clicked and (clicked["lat"], clicked["lng"]) != st.session_state.get("last_click"):
        st.session_state["last_click"] = (clicked["lat"], clicked["lng"])
        if estimator.find_parish(clicked["lat"], clicked["lng"]):
            st.session_state["point"] = st.session_state["last_click"]
            st.rerun()
        st.warning("Esse ponto fica fora do concelho de Lisboa. Mantive o anterior.")
    name = estimator.find_parish(*point)
    st.caption(f"Ponto escolhido em **{name}**. Clica noutro sítio para o mudar.")
    return *point, name


def ask_home(estimator: Estimator) -> Home:
    """Show the form and return the answers."""
    latitude, longitude, parish = pick_location(estimator)

    left, right = st.columns(2)
    room = left.selectbox("Tipo de alojamento", list(ROOM_TYPES))
    group = right.selectbox("Tipo de propriedade", list(PROPERTY_GROUPS))
    whole = room == "Casa inteira"

    left, right = st.columns(2)
    guests = left.number_input("Hóspedes (capacidade)", 1, 16, 4 if whole else 2, key=f"g{whole}")
    beds = right.number_input("Camas", 1, 20, 2 if whole else 1, key=f"b{whole}")
    rooms = 1
    if whole:
        rooms = left.number_input("Quartos (0 = estúdio)", 0, 12, 1)
        baths = right.number_input("Casas de banho", 0.5, 10.0, 1.0, step=0.5)
        shared = False
    else:
        baths = left.number_input("Casas de banho", 0.5, 10.0, 1.0, step=0.5)
        shared = right.selectbox("A casa de banho é", ["Privativa", "Partilhada"]) == "Partilhada"

    labels = {label.capitalize(): name for name, label in AMENITY_LABELS.items()}
    amenities = st.multiselect(
        "Comodidades",
        list(labels),
        default=["Ar condicionado", "Televisão", "Máquina de lavar roupa"],
        placeholder="Escolhe as comodidades",
    )

    typical = estimator.meta["typical"]
    with st.expander("Estadia e reputação"):
        left, right = st.columns(2)
        nights = left.number_input("Noites", 1, 27, 2)
        lead = right.number_input("Dias até ao check-in", 0, 180, 14)
        weekend = left.selectbox("Noites de sexta ou sábado", list(WEEKEND))
        rating = right.slider(
            "Avaliação geral", 3.0, 5.0, typical["review_scores_rating"], step=0.05
        )
        st.caption(
            "O número de reviews, as restantes avaliações e o total de comodidades ficam "
            "nos valores típicos de Lisboa."
        )

    return Home(
        latitude=latitude,
        longitude=longitude,
        room_type=ROOM_TYPES[room],
        property_group=PROPERTY_GROUPS[group],
        accommodates=guests,
        bedrooms=rooms,
        beds=beds,
        bathrooms=baths,
        shared_bathroom=shared,
        amenities=[labels[label] for label in amenities],
        nights=nights,
        weekend_share=WEEKEND[weekend],
        lead_days=lead,
        typical={
            "review_scores_rating": rating,
            "review_scores_location": estimator.meta["parishes"][parish]["location_score"],
        },
    )


def reasons_html(reasons: pd.DataFrame) -> str:
    """Bars growing left (cheaper) or right (more expensive) from a centre line."""
    widest = max(reasons["effect"].abs().max(), 0.10)
    rows = []
    for reason, effect in reasons.itertuples(index=False):
        width = abs(effect) / widest * 50
        start = 50 if effect >= 0 else 50 - width
        colour = "#257de0" if effect >= 0 else "#f47230"
        sign = "+" if effect >= 0 else "−"
        rows.append(
            f'<div class="reason"><span>{html.escape(reason)}</span>'
            f'<span class="track"><i style="left:{start:.1f}%;width:{width:.1f}%;'
            f'background:{colour}"></i></span><b>{sign}{abs(effect) * 100:.0f} %</b></div>'
        )
    return "".join(rows)


def show_estimate(result: Estimate, nights: int, coverage: float) -> None:
    position = (result.mid - result.low) / (result.high - result.low) * 100
    st.markdown("##### Preço estimado")
    st.html(
        f'<p class="price">{euros(result.mid)} <small>por noite</small></p>'
        f'<div class="range"><span style="left:{position:.0f}%"></span></div>'
        f'<div class="ends"><span>{euros(result.low)}</span><span>{euros(result.high)}</span></div>'
    )
    total = (
        f" São cerca de {euros(round(result.mid) * nights)} por {nights} noites."
        if nights > 1
        else ""
    )
    st.caption(
        f"Intervalo provável: no teste, {coverage:.0%} dos preços reais ficaram dentro dele. "
        f"Não inclui a taxa turística.{total}".replace("%", " %")
    )
    st.markdown("##### O que mais pesa neste preço")
    st.html(reasons_html(result.reasons))
    st.caption(
        "Efeito de cada fator face ao valor de base do modelo. São associações nos dados, "
        "não garantias: acrescentar uma comodidade pode não ter este efeito."
    )


def show_calculator(estimator: Estimator) -> None:
    form, output = st.columns([1.1, 1], gap="large")
    with form:
        home = ask_home(estimator)
    with output, st.container(border=True):
        show_estimate(estimator.estimate(home), home.nights, estimator.meta["test_coverage"])


def show_map(estimator: Estimator) -> None:
    left, right = st.columns([1.7, 1], gap="large")
    with left:
        st.markdown("##### Preço mediano por noite em cada freguesia")
        st_folium(
            price_map(estimator),
            height=560,
            use_container_width=True,
            returned_objects=[],
            key="prices",
        )
        prices = [parish["median_price"] for parish in estimator.meta["parishes"].values()]
        st.html(
            f'<div class="scale" style="background:linear-gradient(90deg,{",".join(BLUES)})">'
            f'</div><div class="ends"><span>{euros(min(prices))}</span>'
            f"<span>{euros(max(prices))}</span></div>"
        )
    with right:
        st.markdown("##### Todas as freguesias")
        table = pd.DataFrame(estimator.meta["parishes"]).T
        table = table[["median_price", "listings"]].astype(int)
        table = table.sort_values("median_price", ascending=False).reset_index()
        st.dataframe(
            table,
            hide_index=True,
            height=530,
            column_config={
                "index": "Freguesia",
                "median_price": st.column_config.NumberColumn("Mediana", format="%d €"),
                "listings": "Anúncios",
            },
        )
    st.caption(
        "O mapa mostra os preços tal como são anunciados, sem descontar as diferenças de "
        "tamanho e tipo. Nas freguesias com poucos anúncios, a mediana é pouco fiável."
    )


def show_about(estimator: Estimator) -> None:
    meta = estimator.meta
    for column, (label, value) in zip(
        st.columns(3),
        {
            "Erro mediano no teste": f"{decimal(meta['test_median_ape'] * 100)} %",
            "Erro médio no teste": euros(meta["test_mae"]),
            "Preços dentro do intervalo": f"{meta['test_coverage'] * 100:.0f} %",
        }.items(),
        strict=True,
    ):
        column.metric(label, value, border=True)
    count = euros(meta["listings"]).removesuffix(" €")
    year, month = meta["snapshot"].split("-")
    st.markdown(
        f"""
**Como funciona.** O modelo (LightGBM) aprendeu com {count} anúncios ativos no concelho de
Lisboa. Três versões estimam o preço baixo, mediano e alto. O intervalo foi depois calibrado
com anúncios que o modelo não tinha visto.

**Como foi testado.** Em zonas e com anfitriões diferentes dos do treino, o que é mais
exigente do que uma divisão ao acaso.

**Limitações**
- O preço é o **anunciado**, não o efetivamente pago.
- Os dados são de um só momento ({month}/{year}), por isso não captam a época alta e a baixa.
- As cotações parecem ser para 1 hóspede: podem faltar suplementos por hóspede extra.
- Acima de 400 € por noite o modelo tende a subestimar e o intervalo falha mais.
- Fotografias, decoração e estado do imóvel não entram na estimativa.

**Dados.** [Inside Airbnb](https://insideairbnb.com/), licença
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). A aplicação não contém dados de
anúncios individuais nem de anfitriões.
"""
    )


def main() -> None:
    st.set_page_config(
        page_title="Preços de alojamento local em Lisboa", page_icon="🏠", layout="wide"
    )
    st.html(STYLE)
    st.title("Quanto custa uma noite em Lisboa?")
    st.markdown("Estima o preço de um alojamento local a partir da localização e características.")
    estimator = load_estimator()
    pages = [CALCULATOR, PRICE_MAP, ABOUT]
    page = st.segmented_control(
        "Página", pages, default=CALCULATOR, required=True, label_visibility="collapsed"
    )
    if page == PRICE_MAP:
        show_map(estimator)
    elif page == ABOUT:
        show_about(estimator)
    else:
        show_calculator(estimator)
    st.divider()
    st.caption(DISCLAIMER)


main()
