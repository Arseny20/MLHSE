import pickle
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

HERE = Path(__file__).parent
st.set_page_config(page_title="Стоимость автомобиля", layout="wide")

@st.cache_resource
def load_artifact():
    with open(HERE / "model.pickle", "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_train():
    return pd.read_csv(HERE / "train_clean.csv")

art = load_artifact()
FILL = list(art["medians"])

def parse_torque(s):
    if pd.isna(s):
        return np.nan, np.nan
    s = str(s).lower().replace(",", "")
    parts = re.split(r"@|\bat\b", s, maxsplit=1)
    nums = re.findall(r"\d+\.?\d*", parts[0])
    if not nums:
        return np.nan, np.nan
    torque = float(nums[0])
    if "kgm" in s and torque <= 100:
        torque *= 9.80665
    rpm_part = re.sub(r"\+/-\s*\d+", "", parts[1] if len(parts) > 1 else "")
    rpm = [float(x) for x in re.findall(r"\d+\.?\d*", rpm_part)]
    return torque, (max(rpm) if rpm else np.nan)

def clean(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.copy()
    for col in ["mileage", "engine", "max_power"]:
        if d[col].dtype == object:
            d[col] = pd.to_numeric(d[col].astype(str).str.extract(r"(\d+\.?\d*)")[0], errors="coerce")
        d[col] = d[col].astype(float)
    d[["mileage", "max_power"]] = d[["mileage", "max_power"]].replace(0, np.nan)
    if "max_torque_rpm" not in d:
        tq = d["torque"].apply(parse_torque) if d["torque"].dtype == object else None
        if tq is not None:
            d["torque"], d["max_torque_rpm"] = tq.str[0].astype(float), tq.str[1].astype(float)
        else:
            d["max_torque_rpm"] = np.nan
    na_power = d["max_power"].isna()
    d[FILL] = d[FILL].fillna(pd.Series(art["medians"]))
    d["seats"] = d["seats"].astype(int)
    d["engine"] = d["engine"].astype(int)
    return d, na_power

def engineer(d, na_power):
    cap, year = art["km_cap"], art["cur_year"]
    f = pd.DataFrame(index=d.index)
    f["name"] = d["name"].astype(str).str.split().str[0]
    for c in ["fuel", "seller_type", "transmission", "owner", "seats"]:
        f[c] = d[c].astype(str)
    age = year - d["year"]
    f["age"], f["age_sq"] = age, age ** 2
    f["log_km"] = np.log1p(d["km_driven"].clip(upper=cap))
    f["mileage"] = d["mileage"]
    f["log_engine"] = np.log(d["engine"])
    f["log_power"] = np.log(d["max_power"])
    f["power_per_liter"] = d["max_power"] / d["engine"] * 1000
    f["torque"], f["max_torque_rpm"] = d["torque"], d["max_torque_rpm"]
    f["km_per_year"] = np.log1p(d["km_driven"].clip(upper=cap) / age.clip(lower=1))
    f["owner_3plus"] = d["owner"].isin(["Third Owner", "Fourth & Above Owner", "Test Drive Car"]).astype(int)
    f["dealer_few_owners"] = (d["seller_type"].ne("Individual") & d["owner"].isin(["First Owner", "Second Owner"])).astype(int)
    f["power_was_na"] = na_power.astype(int).values
    return f

def predict(raw: pd.DataFrame) -> np.ndarray:
    d, na_power = clean(raw)
    X = art["preprocessor"].transform(engineer(d, na_power))
    return np.exp(art["model"].predict(X))

st.title("Оценка стоимости подержанного автомобиля")
tab_eda, tab_pred, tab_w = st.tabs(["EDA", "Предсказание", "Веса модели"])

with tab_eda:
    df = load_train()
    st.caption(f"Обучающая выборка после очистки: {df.shape[0]} объектов.")
    c1, c2 = st.columns(2)
    with c1:
        log = st.checkbox("Логарифмическая шкала цены", value=True)
        fig, ax = plt.subplots()
        sns.histplot(np.log(df["selling_price"]) if log else df["selling_price"], bins=50, ax=ax)
        ax.set_xlabel("log(цена)" if log else "цена")
        st.pyplot(fig)
    with c2:
        cat = st.selectbox("Цена по категории", ["fuel", "seller_type", "transmission", "owner"])
        fig, ax = plt.subplots()
        sns.boxplot(data=df, x=cat, y=np.log(df["selling_price"]), ax=ax)
        ax.set_ylabel("log(цена)")
        ax.tick_params(axis="x", rotation=20)
        st.pyplot(fig)
    c3, c4 = st.columns(2)
    num = df.select_dtypes("number").columns
    with c3:
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(df[num].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax, annot_kws={"size": 7})
        ax.set_title("Корреляции (Пирсон)")
        st.pyplot(fig)
    with c4:
        x = st.selectbox("Признак по оси X", [c for c in num if c != "selling_price"], index=4)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.scatterplot(data=df.sample(min(2000, len(df)), random_state=0), x=x, y="selling_price", hue="fuel", s=14, ax=ax)
        st.pyplot(fig)

with tab_pred:
    mode = st.radio("Способ ввода", ["Ввести признаки вручную", "Загрузить CSV"], horizontal=True)
    if mode == "Ввести признаки вручную":
        with st.form("car"):
            a, b, c = st.columns(3)
            name = a.text_input("Марка и модель", "Maruti Swift Dzire VDI")
            year = a.number_input("Год выпуска", 1980, 2021, 2015)
            km = a.number_input("Пробег, км", 0, 1_000_000, 70_000, step=1000)
            fuel = b.selectbox("Топливо", ["Diesel", "Petrol", "CNG", "LPG"])
            seller = b.selectbox("Продавец", ["Individual", "Dealer", "Trustmark Dealer"])
            trans = b.selectbox("Коробка", ["Manual", "Automatic"])
            owner = b.selectbox("Владелец", ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"])
            mileage = c.number_input("Расход (mileage), kmpl", 5.0, 45.0, float(art["medians"]["mileage"]))
            engine = c.number_input("Объём двигателя, CC", 500, 5000, int(art["medians"]["engine"]), step=50)
            power = c.number_input("Мощность, bhp", 30.0, 500.0, float(art["medians"]["max_power"]))
            torque = c.number_input("Крутящий момент, Nm", 40.0, 800.0, float(art["medians"]["torque"]))
            rpm = c.number_input("Обороты макс. момента, rpm", 1000, 6000, int(art["medians"]["max_torque_rpm"]), step=100)
            seats = c.number_input("Число мест", 2, 14, int(art["medians"]["seats"]))
            go = st.form_submit_button("Оценить")
        if go:
            row = pd.DataFrame([dict(name=name, year=year, km_driven=km, fuel=fuel, seller_type=seller, transmission=trans,
                                     owner=owner, mileage=mileage, engine=engine, max_power=power, torque=torque,
                                     max_torque_rpm=rpm, seats=seats)])
            st.metric("Ожидаемая цена", f"{predict(row)[0]:,.0f}")
    else:
        st.write("CSV с колонками как в исходных данных: `name, year, km_driven, fuel, seller_type, transmission, owner, "
                 "mileage, engine, max_power, torque, seats` (единицы измерения в строках допустимы).")
        up = st.file_uploader("CSV-файл", type="csv")
        if up is not None:
            raw = pd.read_csv(up)
            try:
                raw = raw.drop(columns=["selling_price"], errors="ignore")
                out = raw.copy()
                out["predicted_price"] = predict(raw).round(0)
                st.dataframe(out)
                st.download_button("Скачать результат", out.to_csv(index=False).encode(), "predictions.csv")
            except Exception as e:
                st.error(f"Не удалось обработать файл: {e}")

with tab_w:
    coef = pd.Series(art["model"].coef_, index=art["feature_names"])
    coef.index = [i.split("__", 1)[-1] for i in coef.index]
    n = st.slider("Сколько признаков показать (по модулю веса)", 5, len(coef), 20)
    top = coef.reindex(coef.abs().sort_values(ascending=False).index)[:n][::-1]
    fig, ax = plt.subplots(figsize=(7, 0.3 * n + 1))
    ax.barh(top.index, top.values, color=np.where(top.values > 0, "tab:blue", "tab:red"))
    ax.set_xlabel("вес (в логарифме цены; числовые признаки стандартизованы)")
    st.pyplot(fig)
    st.caption("Веса OHE-признаков — разница относительно базовой категории (первой по алфавиту). "
               "Из-за мультиколлинеарности (engine/max_power/torque, age/age²) отдельные веса стоит читать осторожно.")
