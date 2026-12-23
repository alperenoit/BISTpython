# -*- coding: utf-8 -*-
"""
BIST Quant Analiz Aracı

Hisse başına 10 iş günlük getiriyi walk-forward (TimeSeriesSplit + gap) yöntemiyle
XGBoost ve Optuna kullanarak tahmin eder, örtüşmeyen pencerelerle backtest yapar
ve 4 aşamalı Quant elek sistemiyle sonuçları raporlar.

Kullanım:
  python bist_python.py            -> masaüstü arayüz
  python bist_python.py --cli      -> konsol modu
  python bist_python.py --cli --hisseler THYAO,ASELS,TUPRS

Not: Yatırım tavsiyesi değildir; araştırma ve öğrenme amaçlıdır.
"""

import argparse
import calendar
import json
import logging
import os
import queue
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import feedparser
import numpy as np
import optuna
import pandas as pd
import scipy.stats as stats
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

optuna.logging.set_verbosity(optuna.logging.WARNING)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ---------------------------------------------------------------------
# Ayarlar
# ---------------------------------------------------------------------
KLASOR = os.path.dirname(os.path.abspath(__file__))
ONBELLEK_KLASORU = os.path.join(KLASOR, "veri_onbellek")
HISSE_DOSYASI = os.path.join(KLASOR, "hisseler.txt")
KURALLAR_DOSYASI = os.path.join(KLASOR, "kurallar.txt")
RAPOR_DOSYASI = os.path.join(KLASOR, "BIST_Quant_Raporu.xlsx")
LOG_DOSYASI = os.path.join(KLASOR, "bist_quant.log")

VERI_PERIYODU = "4y"
UFUK = 10                      # tahmin ufku (iş günü)
N_SPLIT = 4                    # walk-forward dilim sayısı
MIN_EGITIM_SATIRI = 350
MIN_OOS_SATIRI = 100
MIN_TL_HACIM = 50_000_000      # son 21 günün ortalama günlük TL hacmi

KOMISYON_ORANI = 0.002         # tek yön komisyon + kayma
STOP_ATR_CARPANI = 1.5
STOP_EK_KAYMA = 0.003
YILLIK_FAIZ = 0.37
BOLUNME_ESIGI = 0.35           # düzeltilmemiş bölünme / veri hatası eşiği
ONBELLEK_SURESI_SAAT = 6
FINANSAL_ONBELLEK_SAAT = 24
SEANS_ICI_SON_BARI_AT = True

# TCMB politika faizi tarihsel takvimi (tarih, yıllık oran)
TCMB_FAIZ_TAKVIMI = [
    ("2020-01-01", 0.140),
    ("2022-08-18", 0.130),
    ("2022-09-22", 0.120),
    ("2022-10-20", 0.105),
    ("2022-11-24", 0.090),
    ("2023-02-23", 0.085),
    ("2023-06-22", 0.150),
    ("2023-07-20", 0.175),
    ("2023-08-24", 0.250),
    ("2023-09-21", 0.300),
    ("2023-10-26", 0.350),
    ("2023-11-23", 0.400),
    ("2023-12-21", 0.425),
    ("2024-01-25", 0.450),
    ("2024-03-21", 0.500),
    ("2024-12-26", 0.475),
    ("2025-01-23", 0.450),
    ("2025-03-06", 0.425),
    ("2025-04-17", 0.460),
    ("2025-07-24", 0.430),
    ("2025-10-23", 0.400),
    ("2026-01-01", YILLIK_FAIZ),
]

PERM_SAYISI = 300
ANLAMLILIK = 0.05
RASTGELE_TEKRAR = 15

OPTUNA_DENEME_WF = 8
OPTUNA_DENEME_CANLI = 12
MAX_IS_PARCACIGI = min(6, os.cpu_count() or 4)

HABER_GUN = 7
HABER_SAYISI = 5
HABER_ONBELLEK_SN = 3600
HABER_TIMEOUT_SN = 6
NLP_MODELI = "savasy/bert-base-turkish-sentiment-cased"
NLP_GUVEN_ESIGI = 0.75

TR_SAATI = timezone(timedelta(hours=3))

VARSAYILAN_HISSELER = {
    "AKBNK": "Akbank", "ALARK": "Alarko Holding", "ASELS": "Aselsan", "ASTOR": "Astor Enerji",
    "BIMAS": "BİM Mağazalar", "BRSAN": "Borusan Mannesmann", "CWENE": "CW Enerji",
    "ENKAI": "Enka İnşaat", "EREGL": "Ereğli Demir Çelik", "FROTO": "Ford Otosan",
    "GARAN": "Garanti BBVA", "GUBRF": "Gübre Fabrikaları", "HEKTS": "Hektaş",
    "ISCTR": "İş Bankası", "KCHOL": "Koç Holding", "KONTR": "Kontrolmatik",
    "KRDMD": "Kardemir", "MIATK": "Mia Teknoloji", "ODAS": "Odaş Elektrik",
    "PETKM": "Petkim", "PGSUS": "Pegasus", "SAHOL": "Sabancı Holding", "SASA": "Sasa Polyester",
    "SISE": "Şişecam", "TCELL": "Turkcell", "THYAO": "Türk Hava Yolları", "TOASO": "Tofaş",
    "TUPRS": "Tüpraş", "YKBNK": "Yapı Kredi", "ENERY": "Enerya Enerji",
}

FEATURE_COLS = [
    "Getiri_1g", "Getiri_5g", "Getiri_20g",
    "Rolu_XU100_1g", "Rolu_XU100_5g", "Rolu_XU100_20g",
    "XU100_Trend_20g", "XU100_Uzaklik_EMA50",
    "Fiyat_Uzaklik_SMA20", "Fiyat_Uzaklik_EMA50",
    "Hacim_Goreceli", "OBV_Goreceli",
    "Volatilite_20g", "ATR_Goreceli", "RSI_14", "MACD_Hist_Norm", "BB_Konum",
]

# Tüm hisselerde aynı kaydırma oranları kullanılarak piyasa korelasyonu korunur.
PERM_ORANLARI = np.random.default_rng(42).random(PERM_SAYISI)

_YF_LOCK = threading.Lock()
NLP = {"pipe": None, "durum": "bekliyor", "lock": threading.Lock()}
_HABER_ONBELLEK = {}


def loglamayi_kur():
    kayitcilar = [logging.StreamHandler(sys.stdout)]
    try:
        kayitcilar.append(logging.FileHandler(LOG_DOSYASI, encoding="utf-8"))
    except OSError:
        pass
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=kayitcilar,
        force=True,
    )
    for ad in ("httpx", "httpcore", "urllib3", "yfinance", "filelock"):
        logging.getLogger(ad).setLevel(logging.WARNING)


# ---------------------------------------------------------------------
# 1. Hisse Listesi ve Kurallar
# ---------------------------------------------------------------------
def hisse_listesi_yukle():
    if not os.path.exists(HISSE_DOSYASI):
        hisse_listesi_kaydet(VARSAYILAN_HISSELER)
        return dict(VARSAYILAN_HISSELER)
    liste = {}
    try:
        with open(HISSE_DOSYASI, "r", encoding="utf-8") as f:
            for satir in f:
                satir = satir.strip()
                if not satir or satir.startswith("#"):
                    continue
                parca = satir.split(",", 1)
                kod = parca[0].strip().upper().replace(".IS", "")
                if kod:
                    liste[kod] = parca[1].strip() if len(parca) > 1 else VARSAYILAN_HISSELER.get(kod, "")
    except OSError as e:
        logging.warning("hisseler.txt okunamadı (%s); varsayılan liste kullanılıyor.", e)
    return liste or dict(VARSAYILAN_HISSELER)


def hisse_listesi_kaydet(hisseler_dict):
    try:
        with open(HISSE_DOSYASI, "w", encoding="utf-8") as f:
            f.write("# Her satır: KOD,Şirket Adı\n")
            for k, a in hisseler_dict.items():
                f.write(f"{k.strip().upper()},{a.strip()}\n")
        return True
    except OSError as e:
        logging.warning("hisseler.txt kaydedilemedi: %s", e)
        return False


def kurallari_oku():
    if os.path.exists(KURALLAR_DOSYASI):
        try:
            with open(KURALLAR_DOSYASI, "r", encoding="utf-8") as f:
                return f.read().strip()
        except OSError:
            pass
    return (
        "4 Aşamalı Quant Elek Sistemi:\n\n"
        "1. Matematiksel Kanıt: IC >= 0.05 ve Spread > %0\n"
        "2. Ticari Başarı: Model getirisi B&H (%90+) ve faizin üzerinde, maruziyet %20-%85\n"
        "3. Fırsat Büyüklüğü: Sinyal pozitif ve ortalamadan fark >= +%1.5\n"
        "4. Haber Güvenliği: Son haber algısı Negatif olmamalı"
    )


# ---------------------------------------------------------------------
# 2. Veri Katmanı (İndirme, Atomik Önbellek, Temizlik)
# ---------------------------------------------------------------------
def _simdi():
    return datetime.now(TR_SAATI)


def _duzelt_df(df):
    """yfinance çıktısını standart OHLCV DataFrame biçimine dönüştürür."""
    if df is None or len(df) == 0:
        return None
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()]

    gerekli = ["Close", "High", "Low", "Volume"]
    if any(c not in df.columns for c in gerekli):
        return None
    secilen = ["Open"] + gerekli if "Open" in df.columns else gerekli

    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()

    df = df[secilen].apply(pd.to_numeric, errors="coerce").astype(float)
    df = df.dropna(subset=["Close", "High", "Low"])
    df = df[(df["Close"] > 0) & (df["High"] > 0) & (df["Low"] > 0)]
    df["Volume"] = df["Volume"].fillna(0.0).clip(lower=0.0)
    if "Open" in df.columns:
        df["Open"] = df["Open"].fillna(df["Close"])

    df["High"] = df[["High", "Close"]].max(axis=1)
    df["Low"] = df[["Low", "Close"]].min(axis=1)

    # Geçmişteki iptal edilmiş seans / hayalet barları temizle
    is_index = (df["Volume"] == 0).all()
    if not is_index and len(df) > 50 and df["Volume"].median() > 1000:
        hayalet = (df["Volume"] < 100) & ((df["High"] - df["Low"]).abs() < 1e-6)
        if len(hayalet) > 1:
            hayalet.iloc[-1] = False
        df = df[~hayalet]

    return df if len(df) > 0 else None


def _son_bar_seans_ici_mi(df):
    if df is None or len(df) == 0:
        return False
    s = _simdi()
    return df.index[-1].date() == s.date() and s.weekday() < 5 and (s.hour, s.minute) < (18, 15)


def _indir(sembol, tekrar=3):
    for deneme in range(tekrar):
        try:
            with _YF_LOCK:
                ham = yf.Ticker(sembol).history(period=VERI_PERIYODU, auto_adjust=True)
            if ham is None or len(ham) == 0:
                with _YF_LOCK:
                    ham = yf.download(
                        sembol, period=VERI_PERIYODU, progress=False,
                        auto_adjust=True, threads=False,
                    )
            df = _duzelt_df(ham)
            if df is not None and len(df) > 30:
                return df
        except Exception as e:
            logging.warning("%s indirme hatası (%d/%d): %s", sembol, deneme + 1, tekrar, e)
        time.sleep(1.0 * (deneme + 1))
    return None


def _onbellek_yolu(sembol):
    return os.path.join(ONBELLEK_KLASORU, sembol.replace("^", "").replace(".", "_") + ".csv")


def _onbellekten_oku(yol):
    try:
        return _duzelt_df(pd.read_csv(yol, index_col=0, parse_dates=True))
    except Exception as e:
        logging.warning("Önbellek okunamadı (%s): %s", yol, e)
        return None


def _onbellege_yaz(df, yol):
    try:
        os.makedirs(ONBELLEK_KLASORU, exist_ok=True)
        gecici = f"{yol}.{os.getpid()}.{threading.get_ident()}.tmp"
        df.to_csv(gecici)
        os.replace(gecici, yol)
    except OSError as e:
        logging.warning("Önbelleğe yazılamadı (%s): %s", yol, e)


def veri_getir(sembol, zorla_indir=False):
    yol = _onbellek_yolu(sembol)
    if not zorla_indir and os.path.exists(yol):
        if (time.time() - os.path.getmtime(yol)) < ONBELLEK_SURESI_SAAT * 3600:
            df = _onbellekten_oku(yol)
            if df is not None and len(df) > 100:
                return df

    df = _indir(sembol)
    if df is not None:
        if not _son_bar_seans_ici_mi(df):
            _onbellege_yaz(df, yol)
        return df

    if os.path.exists(yol):
        eski = _onbellekten_oku(yol)
        if eski is not None:
            logging.warning("%s: indirme başarısız, eski önbellek kullanılıyor.", sembol)
            return eski
    return None


def seans_ici_bari_at(df):
    if SEANS_ICI_SON_BARI_AT and _son_bar_seans_ici_mi(df):
        return df.iloc[:-1].copy(), True
    return df, False


def sicrama_kontrol(df):
    """Düzeltilmemiş bölünme/bedelsiz veya tek günlük fiyat anomalilerini onarır."""
    if df is None or len(df) < 10:
        return df, 0

    df = df.copy()
    anomaliler = np.where(df["Close"].pct_change().abs() > BOLUNME_ESIGI)[0]
    if len(anomaliler) == 0:
        return df, 0

    duzeltilen = 0
    fiyat_sutunlari = [c for c in ("Open", "High", "Low", "Close") if c in df.columns]

    for idx in anomaliler:
        if idx <= 0 or idx >= len(df):
            continue
        onceki_c = float(df["Close"].iloc[idx - 1])
        simdiki_c = float(df["Close"].iloc[idx])
        if onceki_c <= 0 or simdiki_c <= 0:
            continue

        if idx + 1 < len(df):
            sonraki_c = float(df["Close"].iloc[idx + 1])
            if abs(sonraki_c / onceki_c - 1.0) < 0.15:
                oran = ((onceki_c + sonraki_c) * 0.5) / simdiki_c
                for col in fiyat_sutunlari:
                    df.iloc[idx, df.columns.get_loc(col)] *= oran
                duzeltilen += 1
                continue

        oran = simdiki_c / onceki_c
        for col in fiyat_sutunlari:
            df.iloc[:idx, df.columns.get_loc(col)] *= oran
        if "Volume" in df.columns and oran > 0:
            df.iloc[:idx, df.columns.get_loc("Volume")] /= oran
        duzeltilen += 1

    return df, duzeltilen


def tl_hacim(df, gun=21):
    return float((df["Close"] * df["Volume"]).tail(gun).mean())


def tarihler_icin_faiz_serisi(tarihler):
    """Her işlem günü için o tarihte geçerli TCMB yıllık politika faizi dizisini döndürür."""
    takvim = [(pd.Timestamp(t), float(r)) for t, r in TCMB_FAIZ_TAKVIMI]
    idx = pd.to_datetime(tarihler)
    oranlar = np.full(len(idx), YILLIK_FAIZ, dtype=float)
    for t_bas, r in takvim:
        oranlar[idx >= t_bas] = r
    return oranlar


def kar_marji_getir(kod, zorla_indir=False):
    """yfinance çeyreklik gelir tablosundan Net ve Faaliyet kâr marjlarını döndürür (24s önbellekli)."""
    bos = {"net_marj": np.nan, "faaliyet_marj": np.nan, "marj_trend": np.nan, "donem": "-"}
    os.makedirs(ONBELLEK_KLASORU, exist_ok=True)
    yol = os.path.join(ONBELLEK_KLASORU, f"{kod}_finansal.json")

    if not zorla_indir and os.path.exists(yol):
        if (time.time() - os.path.getmtime(yol)) < FINANSAL_ONBELLEK_SAAT * 3600:
            try:
                with open(yol, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass

    try:
        with _YF_LOCK:
            q = yf.Ticker(f"{kod}.IS").quarterly_income_stmt
        if q is None or q.empty:
            return bos

        def _satir_bul(adaylar):
            for a in adaylar:
                if a in q.index:
                    return pd.to_numeric(q.loc[a], errors="coerce")
            return None

        gelir = _satir_bul(["Total Revenue", "Operating Revenue"])
        net_kar = _satir_bul(["Net Income", "Net Income Common Stockholders", "Net Income From Continuing Operation Net Minority Interest"])
        faal_kar = _satir_bul(["Total Operating Income As Reported", "Operating Income", "EBIT"])

        if gelir is None or net_kar is None:
            return bos

        marj_serisi = (net_kar / gelir.replace(0.0, np.nan)).dropna() * 100.0
        if len(marj_serisi) == 0:
            return bos

        net_marj = float(marj_serisi.iloc[0])
        donem = str(marj_serisi.index[0])[:10]
        marj_trend = float(net_marj - marj_serisi.iloc[1:4].mean()) if len(marj_serisi) > 1 else 0.0

        faaliyet_marj = np.nan
        if faal_kar is not None:
            f_serisi = (faal_kar / gelir.replace(0.0, np.nan)).dropna() * 100.0
            if len(f_serisi) > 0:
                faaliyet_marj = float(f_serisi.iloc[0])

        sonuc = {
            "net_marj": round(net_marj, 2) if np.isfinite(net_marj) else np.nan,
            "faaliyet_marj": round(faaliyet_marj, 2) if np.isfinite(faaliyet_marj) else np.nan,
            "marj_trend": round(marj_trend, 2) if np.isfinite(marj_trend) else np.nan,
            "donem": donem,
        }
        try:
            gecici = f"{yol}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(gecici, "w", encoding="utf-8") as f:
                json.dump(sonuc, f)
            os.replace(gecici, yol)
        except OSError:
            pass
        return sonuc
    except Exception as e:
        logging.warning("%s finansal veri alınamadı: %s", kod, e)
        return bos


# ---------------------------------------------------------------------
# 3. Özellik Mühendisliği
# ---------------------------------------------------------------------
def ozellikleri_hesapla(df, xu100_close):
    """Ölçekten bağımsız teknik özellikler ve ileri ufuk etiketleri hesaplar."""
    veri = df.copy()
    c, h, l, v = veri["Close"], veri["High"], veri["Low"], veri["Volume"]

    veri["XU100_Close"] = xu100_close.reindex(veri.index).ffill(limit=5).bfill(limit=2)
    veri["Hedef_Getiri"] = c.shift(-UFUK) / c - 1.0
    veri["Gelecek_Min"] = l.rolling(UFUK).min().shift(-UFUK)

    onceki = c.shift(1)
    tr = pd.concat([h - l, (h - onceki).abs(), (l - onceki).abs()], axis=1).max(axis=1)
    veri["ATR_14"] = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    veri["ATR_Goreceli"] = veri["ATR_14"] / c

    veri["Getiri_1g"] = c.pct_change(1)
    veri["Getiri_5g"] = c.pct_change(5)
    veri["Getiri_20g"] = c.pct_change(20)
    xu = veri["XU100_Close"]
    veri["Rolu_XU100_1g"] = veri["Getiri_1g"] - xu.pct_change(1)
    veri["Rolu_XU100_5g"] = veri["Getiri_5g"] - xu.pct_change(5)
    veri["Rolu_XU100_20g"] = veri["Getiri_20g"] - xu.pct_change(20)
    veri["XU100_Trend_20g"] = xu.pct_change(20)
    xu_ema50 = xu.ewm(span=50, adjust=False, min_periods=35).mean()
    veri["XU100_Uzaklik_EMA50"] = xu / xu_ema50 - 1.0

    sma20 = c.rolling(20).mean()
    ema50 = c.ewm(span=50, adjust=False, min_periods=35).mean()
    veri["Fiyat_Uzaklik_SMA20"] = c / sma20 - 1.0
    veri["Fiyat_Uzaklik_EMA50"] = c / ema50 - 1.0

    vol20 = v.rolling(20).mean().replace(0, np.nan)
    veri["Hacim_Goreceli"] = (v / vol20).clip(upper=10.0)
    isaretli_hacim = np.sign(c.diff()).fillna(0.0) * v
    veri["OBV_Goreceli"] = (isaretli_hacim.rolling(5).sum() / (vol20 * 5.0)).clip(-5.0, 5.0)
    veri["Volatilite_20g"] = veri["Getiri_1g"].rolling(20).std() * np.sqrt(252.0)

    delta = c.diff()
    kazanc = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    kayip = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = kazanc / kayip.replace(0.0, np.nan)
    veri["RSI_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0).clip(0.0, 100.0)

    ema12 = c.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = c.ewm(span=26, adjust=False, min_periods=26).mean()
    macd_line = (ema12 - ema26) / c
    veri["MACD_Hist_Norm"] = macd_line - macd_line.ewm(span=9, adjust=False, min_periods=9).mean()

    std20 = c.rolling(20).std()
    bb_genislik = (4.0 * std20).replace(0.0, np.nan)
    veri["BB_Konum"] = ((c - (sma20 - 2.0 * std20)) / bb_genislik).clip(-0.5, 1.5)

    veri = veri.replace([np.inf, -np.inf], np.nan)
    return veri.dropna(subset=FEATURE_COLS + ["ATR_14", "Close"])


# ---------------------------------------------------------------------
# 4. Model Eğitimi ve Walk-Forward Doğrulama
# ---------------------------------------------------------------------
_VARSAYILAN_XGB = {
    "n_estimators": 80,
    "max_depth": 3,
    "learning_rate": 0.04,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 10,
    "reg_alpha": 0.1,
    "reg_lambda": 1.5,
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": 1,
    "verbosity": 0,
}


def _tahmin_skoru_hesapla(y_v, preds, y_std):
    """Düşük hata ve yüksek sıralama korelasyonunu ödüllendiren, sabit tahmini cezalandıran skor."""
    rmse_norm = np.sqrt(np.mean((y_v - preds) ** 2)) / y_std
    if float(np.std(preds)) < 1e-4 or np.ptp(preds) < 1e-4:
        return float(rmse_norm + 0.25)
    r, _ = stats.spearmanr(preds, y_v)
    ic_ceza = -0.15 * (0.0 if np.isnan(r) else float(r))
    return float(rmse_norm + ic_ceza)


def optimum_parametre_bul(X, y, valid_splits, n_trials=OPTUNA_DENEME_WF):
    """Sabit tahmin tuzağını önleyen hibrit kayıp fonksiyonuyla XGBoost parametrelerini seçer."""
    y_std = max(float(np.std(y)), 1e-4)

    def objective(trial):
        param = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 140, step=15),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 0.95),
            "min_child_weight": trial.suggest_int("min_child_weight", 5, 25),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 1.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0, log=True),
            "tree_method": "hist",
            "random_state": 42,
            "n_jobs": 1,
            "verbosity": 0,
        }
        skorlar = []
        for tr_idx, val_idx in valid_splits:
            m = XGBRegressor(**param)
            m.fit(X[tr_idx], y[tr_idx])
            skorlar.append(_tahmin_skoru_hesapla(y[val_idx], m.predict(X[val_idx]), y_std))
        return float(np.mean(skorlar))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=5),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    en_iyi = dict(study.best_params)
    en_iyi.update({"tree_method": "hist", "random_state": 42, "n_jobs": 1, "verbosity": 0})
    return en_iyi, float(study.best_value)


def _winsorize_y(y_arr, alt=2.0, ust=98.0):
    """Yalnızca eğitim verisindeki uç sıçramaları kırparak model gürültüsünü azaltır."""
    if len(y_arr) < 30:
        return y_arr
    lo, hi = np.percentile(y_arr, [alt, ust])
    return np.clip(y_arr, lo, hi)


def en_iyi_modeli_sec(X, y, n_trials_xgb=OPTUNA_DENEME_WF):
    """Yalnızca verilen eğitim verisinin iç doğrulamasında XGBoost, RandomForest, Ridge
    ve En İyi-2 Ensemble modellerini yarıştırır; kazanan modeli ve adını döndürür."""
    n = len(X)
    if n < 120:
        return "XGBoost", XGBRegressor(**_VARSAYILAN_XGB)

    ic_split = 3 if n >= 240 else 2
    valid_splits = [
        (tr, val)
        for tr, val in TimeSeriesSplit(n_splits=ic_split, gap=UFUK).split(X)
        if len(tr) >= 50 and len(val) >= 20
    ]
    if not valid_splits:
        return "XGBoost", XGBRegressor(**_VARSAYILAN_XGB)

    y_std = max(float(np.std(y)), 1e-4)

    # 1. XGBoost (Optuna ile)
    xgb_param, _ = optimum_parametre_bul(X, _winsorize_y(y), valid_splits, n_trials=n_trials_xgb)

    # 2. Tüm adayların iç doğrulama tahminlerini toplayıp Ensemble dahil kıyasla
    rf_param = {"n_estimators": 100, "max_depth": 5, "min_samples_leaf": 10, "random_state": 42, "n_jobs": 1}
    tahminler = {"XGBoost": [], "RandomForest": [], "Ridge": []}
    gercekler = []

    for tr_idx, val_idx in valid_splits:
        y_tr_w = _winsorize_y(y[tr_idx])
        y_v = y[val_idx]
        gercekler.append(y_v)

        m_xgb = XGBRegressor(**xgb_param)
        m_xgb.fit(X[tr_idx], y_tr_w)
        tahminler["XGBoost"].append(m_xgb.predict(X[val_idx]))

        m_rf = RandomForestRegressor(**rf_param)
        m_rf.fit(X[tr_idx], y_tr_w)
        tahminler["RandomForest"].append(m_rf.predict(X[val_idx]))

        m_rg = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=15.0))])
        m_rg.fit(X[tr_idx], y_tr_w)
        tahminler["Ridge"].append(m_rg.predict(X[val_idx]))

    tekli_skorlar = []
    for ad in ("XGBoost", "RandomForest", "Ridge"):
        sk = float(np.mean([_tahmin_skoru_hesapla(gv, pv, y_std) for gv, pv in zip(gercekler, tahminler[ad])]))
        tekli_skorlar.append((sk, ad))
    tekli_skorlar.sort(key=lambda item: item[0])

    top1_ad, top2_ad = tekli_skorlar[0][1], tekli_skorlar[1][1]
    ens_skor = float(np.mean([
        _tahmin_skoru_hesapla(gv, 0.5 * (p1 + p2), y_std)
        for gv, p1, p2 in zip(gercekler, tahminler[top1_ad], tahminler[top2_ad])
    ]))

    kurucular = {
        "XGBoost": lambda: XGBRegressor(**xgb_param),
        "RandomForest": lambda: RandomForestRegressor(**rf_param),
        "Ridge": lambda: Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=15.0))]),
    }

    if ens_skor < tekli_skorlar[0][0]:
        ens_ad = f"Ensemble ({top1_ad[:3]}+{top2_ad[:3]})"
        return ens_ad, VotingRegressor([(top1_ad, kurucular[top1_ad]()), (top2_ad, kurucular[top2_ad]())])

    return top1_ad, kurucular[top1_ad]()


def _dinamik_esik_hesapla(y_tr):
    temel = 0.6 * float(np.mean(y_tr)) + 0.4 * float(np.median(y_tr))
    return max(temel, 2.0 * KOMISYON_ORANI)


def walk_forward_tahmin(X, y):
    n = len(X)
    tahmin = np.full(n, np.nan)
    esik = np.full(n, np.nan)
    for tr, te in TimeSeriesSplit(n_splits=N_SPLIT, gap=UFUK).split(X):
        _, m = en_iyi_modeli_sec(X[tr], y[tr], n_trials_xgb=OPTUNA_DENEME_WF)
        m.fit(X[tr], _winsorize_y(y[tr]))
        tahmin[te] = m.predict(X[te])
        esik[te] = _dinamik_esik_hesapla(y[tr])
    return tahmin, esik, ~np.isnan(tahmin)


# ---------------------------------------------------------------------
# 5. Backtest ve İstatistiksel Testler
# ---------------------------------------------------------------------
def simule_et(sinyal, getiri, giris, atr, gelecek_min, ofset, faiz_yillik=None):
    """Örtüşmeyen UFUK günlük pencerelerle dinamik faizli komisyon/stop simülasyonu."""
    sig_l = sinyal.tolist()
    get_l = getiri.tolist()
    gir_l = giris.tolist()
    atr_l = atr.tolist()
    min_l = gelecek_min.tolist()
    n = len(get_l)
    faiz_l = faiz_yillik.tolist() if faiz_yillik is not None else [YILLIK_FAIZ] * n

    model = bh = faiz = 1.0
    zirve_m = zirve_b = 1.0
    dd_m = dd_b = 0.0
    islem = pencere = kazanan = 0
    pozisyonda = False

    for k in range(ofset, n, UFUK):
        g = get_l[k]
        r_yil = faiz_l[k]
        r_ufuk = (1.0 + r_yil) ** (UFUK / 252.0) - 1.0
        r_kalan = (1.0 + r_yil) ** ((UFUK * 0.5) / 252.0) - 1.0

        pencere += 1
        bh *= max(1.0 + g, 0.01)
        faiz *= 1.0 + r_ufuk

        if sig_l[k]:
            giris_k = max(gir_l[k], 1e-6)
            stop = max(giris_k - STOP_ATR_CARPANI * max(atr_l[k], 0.0), giris_k * 0.50)
            giris_kom = 0.0 if pozisyonda else KOMISYON_ORANI

            if min_l[k] <= stop:
                net = (stop / giris_k) - 1.0 - STOP_EK_KAYMA - giris_kom - KOMISYON_ORANI
                model *= max(1.0 + net, 0.05) * (1.0 + r_kalan)
                if not pozisyonda:
                    islem += 1
                pozisyonda = False
            else:
                sonraki = k + UFUK
                devam = sonraki < n and sig_l[sonraki]
                cikis_kom = 0.0 if devam else KOMISYON_ORANI
                net = g - giris_kom - cikis_kom
                model *= max(1.0 + net, 0.05)
                if not pozisyonda:
                    islem += 1
                if net > 0.0:
                    kazanan += 1
                pozisyonda = devam
        else:
            pozisyonda = False
            model *= 1.0 + r_ufuk

        if model > zirve_m:
            zirve_m = model
        if bh > zirve_b:
            zirve_b = bh
        dd_m = min(dd_m, model / zirve_m - 1.0)
        dd_b = min(dd_b, bh / zirve_b - 1.0)

    return {
        "model": model - 1.0,
        "bh": bh - 1.0,
        "faiz": faiz - 1.0,
        "islem": islem,
        "pencere": pencere,
        "dd_model": dd_m,
        "dd_bh": dd_b,
        "basari_orani": (kazanan / islem) if islem > 0 else 0.0,
    }


def ofset_ortalamali(sinyal, getiri, giris, atr, gelecek_min, faiz_yillik=None):
    sonuclar = [simule_et(sinyal, getiri, giris, atr, gelecek_min, o, faiz_yillik) for o in range(UFUK)]
    return {k: float(np.mean([s[k] for s in sonuclar])) for k in sonuclar[0]}


def oos_egri_hesapla(tarihler, sinyal, getiri, giris, atr, gelecek_min, faiz_yillik=None):
    """Grafik çizimi için 0 ofsetli kümülatif Model vs B&H getiri eğrisi (%) döndürür."""
    sig_l = sinyal.tolist()
    get_l = getiri.tolist()
    gir_l = giris.tolist()
    atr_l = atr.tolist()
    min_l = gelecek_min.tolist()
    n = len(get_l)
    faiz_l = faiz_yillik.tolist() if faiz_yillik is not None else [YILLIK_FAIZ] * n

    model = bh = 1.0
    pozisyonda = False
    t_list, m_list, b_list = [], [], []

    for k in range(0, n, UFUK):
        g = get_l[k]
        r_yil = faiz_l[k]
        r_ufuk = (1.0 + r_yil) ** (UFUK / 252.0) - 1.0
        r_kalan = (1.0 + r_yil) ** ((UFUK * 0.5) / 252.0) - 1.0

        bh *= max(1.0 + g, 0.01)
        if sig_l[k]:
            giris_k = max(gir_l[k], 1e-6)
            stop = max(giris_k - STOP_ATR_CARPANI * max(atr_l[k], 0.0), giris_k * 0.50)
            giris_kom = 0.0 if pozisyonda else KOMISYON_ORANI
            if min_l[k] <= stop:
                net = (stop / giris_k) - 1.0 - STOP_EK_KAYMA - giris_kom - KOMISYON_ORANI
                model *= max(1.0 + net, 0.05) * (1.0 + r_kalan)
                pozisyonda = False
            else:
                sonraki = k + UFUK
                devam = sonraki < n and sig_l[sonraki]
                cikis_kom = 0.0 if devam else KOMISYON_ORANI
                model *= max(1.0 + g - giris_kom - cikis_kom, 0.05)
                pozisyonda = devam
        else:
            pozisyonda = False
            model *= 1.0 + r_ufuk

        t_list.append(tarihler[k])
        m_list.append((model - 1.0) * 100.0)
        b_list.append((bh - 1.0) * 100.0)

    return t_list, m_list, b_list


def al_alma_farki(sinyal, getiri):
    n_al = int(np.sum(sinyal))
    if n_al == 0 or n_al == len(sinyal):
        return np.nan
    return float(np.mean(getiri[sinyal]) - np.mean(getiri[~sinyal]))


def permutasyon_nullari(sinyal, getiri):
    """Dairesel indeks kaydırması ile hızlı permütasyon dağılımı."""
    n = len(sinyal)
    n_al = int(np.sum(sinyal))
    n_alma = n - n_al
    if n < 3 * UFUK or n_al == 0 or n_alma == 0:
        return np.full(PERM_SAYISI, np.nan)

    al_idx = np.flatnonzero(sinyal)
    toplam_g = float(np.sum(getiri))
    nuller = np.empty(PERM_SAYISI)

    for b, oran in enumerate(PERM_ORANLARI):
        kayma = UFUK + int(oran * (n - 2 * UFUK))
        sum_al = float(np.sum(getiri[(al_idx + kayma) % n]))
        nuller[b] = (sum_al / n_al) - ((toplam_g - sum_al) / n_alma)
    return nuller


# ---------------------------------------------------------------------
# 6. Haber Analizi (Paralel RSS + Toplu NLP)
# ---------------------------------------------------------------------
def nlp_yukle():
    if NLP["durum"] == "hazir" and NLP["pipe"] is not None:
        return "hazir"
    NLP["durum"] = "yukleniyor"
    try:
        from transformers import pipeline
        NLP["pipe"] = pipeline("sentiment-analysis", model=NLP_MODELI)
        NLP["durum"] = "hazir"
    except Exception as e:
        NLP["pipe"] = None
        NLP["durum"] = "hata"
        logging.warning("NLP modeli yüklenemedi, haber analizi devre dışı: %s", e)
    return NLP["durum"]


def _rss_tek_sorgu(sorgu, max_adet):
    url = (
        "https://news.google.com/rss/search?q="
        + urllib.parse.quote_plus(sorgu)
        + "&hl=tr&gl=TR&ceid=TR:tr"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 BISTQuant"})
    with urllib.request.urlopen(req, timeout=HABER_TIMEOUT_SN) as resp:
        akis = feedparser.parse(resp.read())

    sinir = time.time() - HABER_GUN * 86400
    sonuc = []
    for e in akis.entries:
        if len(sonuc) >= max_adet:
            break
        yayin = getattr(e, "published_parsed", None)
        if yayin and calendar.timegm(yayin) < sinir:
            continue
        b = getattr(e, "title", "").rsplit(" - ", 1)[0].strip()
        if b:
            sonuc.append(b)
    return sonuc


def _rss_basliklari_cek(kod, sirket):
    """Genel haberler ile KAP bildirimi odaklı haberleri birleştirip tekilleştirir."""
    genel_sorgu = f"{kod} {sirket} hisse when:{HABER_GUN}d".replace("  ", " ").strip()
    kap_sorgu = f"{kod} KAP bildirimi when:{HABER_GUN}d"

    ham_liste = []
    try:
        for b in _rss_tek_sorgu(kap_sorgu, 3):
            ham_liste.append(f"[KAP] {b}")
    except Exception:
        pass
    try:
        for b in _rss_tek_sorgu(genel_sorgu, HABER_SAYISI):
            ham_liste.append(b)
    except Exception:
        pass

    basliklar, goruldu = [], set()
    for b in ham_liste:
        anahtar = b.replace("[KAP] ", "").lower()
        if anahtar not in goruldu:
            goruldu.add(anahtar)
            basliklar.append(b)
        if len(basliklar) >= HABER_SAYISI + 2:
            break
    return basliklar


def _duygu_skorla(basliklar, ciktilar):
    """Ham model çıktılarını yön, skor, haber ve KAP sayısı içeren özet etikete çevirir."""
    toplam = 0.0
    detaylar = []
    kap_sayisi = 0
    pos_say = neg_say = 0

    for b, s in zip(basliklar, ciktilar):
        if b.startswith("[KAP]"):
            kap_sayisi += 1
        puan = float(s.get("score", 0.0))
        lbl = str(s.get("label", "")).lower()
        yon = 0.0
        durum = "Nötr"
        if puan >= NLP_GUVEN_ESIGI:
            if lbl.startswith("pos") or lbl == "label_1":
                yon, durum = puan, "Pozitif"
                pos_say += 1
            elif lbl.startswith("neg") or lbl == "label_0":
                yon, durum = -puan, "Negatif"
                neg_say += 1
        toplam += yon
        detaylar.append(f"[{durum} {yon:+.2f}] {b}")

    n_h = len(basliklar)
    skor = toplam / n_h
    if skor > 0.25:
        yon_str = "Pozitif"
    elif skor < -0.25:
        yon_str = "Negatif"
    else:
        yon_str = "Nötr"

    ek_parcalar = [f"{n_h}h"]
    if kap_sayisi > 0:
        ek_parcalar.append(f"{kap_sayisi} KAP")
    if pos_say or neg_say:
        ek_parcalar.append(f"+{pos_say}/-{neg_say}")
    etiket = f"{yon_str} ({skor:+.2f}) | {' '.join(ek_parcalar)}"
    return skor, etiket, detaylar


def haber_analizi(kod, sirket):
    if NLP["pipe"] is None:
        return 0.0, "Devre dışı", []
    onbellek = _HABER_ONBELLEK.get(kod)
    if onbellek and (time.time() - onbellek[3]) < HABER_ONBELLEK_SN:
        return onbellek[0], onbellek[1], onbellek[2]
    try:
        basliklar = _rss_basliklari_cek(kod, sirket)
        if not basliklar:
            sonuc = (0.0, "Nötr (haber yok)", [])
        else:
            with NLP["lock"]:
                cikti = NLP["pipe"](basliklar, truncation=True, max_length=512)
            sonuc = _duygu_skorla(basliklar, cikti)
        _HABER_ONBELLEK[kod] = (*sonuc, time.time())
        return sonuc
    except Exception as e:
        logging.warning("%s haber hatası: %s", kod, e)
        return 0.0, "Alınamadı", []


def _toplu_haber_on_yukle(hisseler):
    if NLP["pipe"] is None:
        return
    eksikler = [
        (k, s) for k, s in hisseler.items()
        if k not in _HABER_ONBELLEK or (time.time() - _HABER_ONBELLEK[k][3]) >= HABER_ONBELLEK_SN
    ]
    if not eksikler:
        return

    rss_sonuclari = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        fut_map = {ex.submit(_rss_basliklari_cek, k, s): k for k, s in eksikler}
        for fut in as_completed(fut_map):
            kod = fut_map[fut]
            try:
                rss_sonuclari[kod] = fut.result()
            except Exception as e:
                logging.warning("%s RSS çekilemedi: %s", kod, e)

    tum_basliklar, dilimler = [], {}
    for kod, basliklar in rss_sonuclari.items():
        if not basliklar:
            _HABER_ONBELLEK[kod] = (0.0, "Nötr (haber yok)", [], time.time())
        else:
            bas = len(tum_basliklar)
            tum_basliklar.extend(basliklar)
            dilimler[kod] = (bas, len(tum_basliklar), basliklar)

    if tum_basliklar:
        try:
            with NLP["lock"]:
                ciktilar = NLP["pipe"](tum_basliklar, truncation=True, max_length=512, batch_size=16)
            ts = time.time()
            for kod, (bas, bit, basliklar) in dilimler.items():
                _HABER_ONBELLEK[kod] = (*_duygu_skorla(basliklar, ciktilar[bas:bit]), ts)
        except Exception as e:
            logging.warning("Toplu NLP hatası: %s", e)


# ---------------------------------------------------------------------
# 7. Quant Elek Sistemi ve Tek Hisse Analizi
# ---------------------------------------------------------------------
def quant_elek_degerlendir(ic, spread_pct, model_pct, bh_pct, faiz_pct, maruziyet_pct, fark_pct, sinyal_ust, haber_etiket, net_marj=np.nan):
    adimlar = []
    puan = 0

    ic_ok = np.isfinite(ic) and ic >= 0.05
    sp_ok = np.isfinite(spread_pct) and spread_pct > 0.0
    if ic_ok and sp_ok:
        puan += 1
        adimlar.append(("1. Matematiksel Kanıt", True, f"IC {ic:+.3f} (>= 0.05) ve Spread {spread_pct:+.2f}% (> 0)"))
    else:
        ic_s = f"{ic:+.3f}" if np.isfinite(ic) else "NaN"
        sp_s = f"{spread_pct:+.2f}%" if np.isfinite(spread_pct) else "NaN"
        adimlar.append(("1. Matematiksel Kanıt", False, f"IC {ic_s} [>= 0.05], Spread {sp_s} [> 0%]"))

    getiri_ok = (model_pct >= bh_pct * 0.90) and (model_pct > faiz_pct)
    marz_ok = 20.0 <= maruziyet_pct <= 85.0
    kar_ok = True if not np.isfinite(net_marj) else (net_marj > 0.0)
    marj_not = f", Net Marj %{net_marj:.1f}" if np.isfinite(net_marj) else ""
    if getiri_ok and marz_ok and kar_ok:
        puan += 1
        adimlar.append(("2. Ticari Başarı", True, f"Model {model_pct:+.1f}% vs B&H {bh_pct:+.1f}%, Maruziyet %{maruziyet_pct:.0f}{marj_not}"))
    else:
        adimlar.append(("2. Ticari Başarı", False, f"Model {model_pct:+.1f}%, B&H {bh_pct:+.1f}%, Faiz {faiz_pct:+.1f}%, Maruziyet %{maruziyet_pct:.0f}{marj_not}"))

    if bool(sinyal_ust) and fark_pct >= 1.5:
        puan += 1
        adimlar.append(("3. Fırsat Büyüklüğü", True, f"Pozitif sinyal ve Fark {fark_pct:+.2f}% (>= +1.50%)"))
    else:
        adimlar.append(("3. Fırsat Büyüklüğü", False, f"Fark {fark_pct:+.2f}% [hedef >= +1.50% ve pozitif sinyal]"))

    haber_negatif = str(haber_etiket).startswith("Negatif")
    if not haber_negatif:
        puan += 1
        adimlar.append(("4. Haber Güvenliği", True, f"Haber: {haber_etiket}"))
    else:
        adimlar.append(("4. Haber Güvenliği", False, f"Haber Negatif ({haber_etiket})"))

    if puan == 4:
        etiket = "4/4 Tam Onay"
    elif puan == 3 and sinyal_ust and not haber_negatif:
        etiket = "3/4 Güçlü"
    elif puan >= 2:
        etiket = f"{puan}/4 İzle"
    else:
        etiket = f"{puan}/4 Zayıf"

    return puan, etiket, adimlar


def hisse_analiz_et(kod, sirket, xu100_close, haber_kullan=True, zorla_indir=False):
    df = veri_getir(f"{kod}.IS", zorla_indir=zorla_indir)
    if df is None:
        return None, "veri alınamadı"

    notlar = []
    df, atildi = seans_ici_bari_at(df)
    if atildi:
        notlar.append("seans içi bar atıldı")
    df, n_sic = sicrama_kontrol(df)
    if n_sic:
        notlar.append(f"{n_sic} anomali onarıldı")

    hacim = tl_hacim(df)
    if not (hacim >= MIN_TL_HACIM):
        return None, f"likidite düşük ({hacim / 1e6:.1f} M TL/gün)"

    veri = ozellikleri_hesapla(df, xu100_close)
    egitim = veri.dropna(subset=["Hedef_Getiri", "Gelecek_Min"])
    if len(egitim) < MIN_EGITIM_SATIRI:
        return None, f"yetersiz veri ({len(egitim)} satır)"

    X = egitim[FEATURE_COLS].values
    y = egitim["Hedef_Getiri"].values

    tahmin, esik, oos = walk_forward_tahmin(X, y)
    if oos.sum() < MIN_OOS_SATIRI:
        return None, f"yetersiz OOS ({int(oos.sum())} satır)"

    t_oos, e_oos, g_oos = tahmin[oos], esik[oos], y[oos]
    oos_tarihler = egitim.index[oos]
    faiz_oos = tarihler_icin_faiz_serisi(oos_tarihler)
    giris = egitim["Close"].values[oos]
    atr = egitim["ATR_14"].values[oos]
    gmin = egitim["Gelecek_Min"].values[oos]
    sinyal = t_oos > e_oos
    n_oos = len(g_oos)

    rf = ofset_ortalamali(sinyal, g_oos, giris, atr, gmin, faiz_oos)
    mom = ofset_ortalamali(egitim["Getiri_20g"].values[oos] > 0, g_oos, giris, atr, gmin, faiz_oos)
    p_maruziyet = float(sinyal.mean())
    rng = np.random.default_rng(123)
    rast_getiri = float(np.mean([
        ofset_ortalamali(rng.random(n_oos) < p_maruziyet, g_oos, giris, atr, gmin, faiz_oos)["model"]
        for _ in range(RASTGELE_TEKRAR)
    ]))
    oos_t, oos_m_egri, oos_b_egri = oos_egri_hesapla(oos_tarihler, sinyal, g_oos, giris, atr, gmin, faiz_oos)

    ic = np.nan
    if np.ptp(t_oos) > 1e-6:
        ic_val, _ = stats.spearmanr(t_oos, g_oos)
        if np.isfinite(ic_val):
            ic = float(ic_val)

    spread = al_alma_farki(sinyal, g_oos)
    nuller = permutasyon_nullari(sinyal, g_oos)
    gecerli_null = nuller[np.isfinite(nuller)]
    p_hisse = (
        float((np.sum(gecerli_null >= spread) + 1) / (len(gecerli_null) + 1))
        if np.isfinite(spread) and len(gecerli_null) > 0 else np.nan
    )

    algoritma_adi, canli_model = en_iyi_modeli_sec(X, y, n_trials_xgb=OPTUNA_DENEME_CANLI)
    canli_model.fit(X, _winsorize_y(y))
    son = veri.iloc[-1]
    beklenen = float(canli_model.predict(son[FEATURE_COLS].values.reshape(1, -1).astype(float))[0])
    canli_esik = _dinamik_esik_hesapla(y)
    ort = float(y.mean())
    fiyat = float(son["Close"])
    atr_son = float(son["ATR_14"])
    hedef_fiyat = fiyat * (1.0 + beklenen)
    stop = max(fiyat - STOP_ATR_CARPANI * atr_son, fiyat * 0.50)

    alinan_risk = max(fiyat - stop, 1e-6)
    beklenen_kar = hedef_fiyat - fiyat
    rr_orani = (beklenen_kar / alinan_risk) if beklenen_kar > 0 else 0.0

    if (_simdi().date() - veri.index[-1].date()).days > 5:
        notlar.append("veri eski")

    if haber_kullan and NLP["pipe"] is not None:
        _, haber_etiket, haber_basliklar = haber_analizi(kod, sirket)
    else:
        haber_etiket = "Devre dışı" if NLP["pipe"] is None else "-"
        haber_basliklar = []

    sinyal_ust = bool(beklenen > canli_esik)
    fark_pct = (beklenen - ort) * 100.0
    spread_pct = spread * 100.0 if np.isfinite(spread) else np.nan
    finansal = kar_marji_getir(kod, zorla_indir=zorla_indir)
    net_marj = finansal.get("net_marj", np.nan)

    elek_puan, elek_etiket, elek_adimlar = quant_elek_degerlendir(
        ic, spread_pct, rf["model"] * 100.0, rf["bh"] * 100.0,
        rf["faiz"] * 100.0, p_maruziyet * 100.0, fark_pct, sinyal_ust, haber_etiket,
        net_marj=net_marj,
    )

    son_120 = veri.tail(120)
    basari_pct = rf["basari_orani"] * 100.0
    stop_risk_pct = (stop / fiyat - 1.0) * 100.0
    return {
        "Hisse": kod,
        "Fiyat": fiyat,
        "Beklenen (%)": beklenen * 100.0,
        "Hedef": hedef_fiyat,
        "Stop": stop,
        "R/R": rr_orani,
        "Başarı (%)": basari_pct,
        "Strateji (%)": rf["model"] * 100.0,
        "Al-Tut (%)": rf["bh"] * 100.0,
        "Net Marj (%)": net_marj,
        "Haber": haber_etiket,
        "Algoritma": algoritma_adi,
        "Sinyal": "Al" if sinyal_ust else "Bekle",
        "Güven": elek_etiket,
        "Not": "; ".join(notlar),
        "_son_veri": veri.index[-1].strftime("%Y-%m-%d"),
        "_fark_pct": fark_pct,
        "_ic": ic,
        "_spread_pct": spread_pct,
        "_perm_p": p_hisse,
        "_sirket": sirket,
        "_spread": spread,
        "_null": nuller,
        "_model": rf["model"],
        "_bh": rf["bh"],
        "_faiz": rf["faiz"],
        "_mom": mom["model"],
        "_rast": rast_getiri,
        "_marz": p_maruziyet,
        "_islem": rf["islem"],
        "_basari": rf["basari_orani"],
        "_dd_model": rf["dd_model"],
        "_dd_bh": rf["dd_bh"],
        "_n_oos": n_oos,
        "_atr": atr_son,
        "_stop_risk_pct": stop_risk_pct,
        "_hacim_m": hacim / 1e6,
        "_elek_puan": elek_puan,
        "_elek_adimlar": elek_adimlar,
        "_haber_basliklar": haber_basliklar,
        "_son_rsi": float(son["RSI_14"]),
        "_son_vol": float(son["Volatilite_20g"]) * 100.0,
        "_finansal": finansal,
        "_grafik_tarih": son_120.index.to_pydatetime().tolist(),
        "_grafik_fiyat": son_120["Close"].astype(float).tolist(),
        "_oos_tarih": [pd.Timestamp(t).to_pydatetime() for t in oos_t],
        "_oos_model_egri": oos_m_egri,
        "_oos_bh_egri": oos_b_egri,
    }, None


# ---------------------------------------------------------------------
# 8. Havuz Özeti ve Ana Akış
# ---------------------------------------------------------------------
def havuz_ozeti_hesapla(sonuclar):
    if not sonuclar:
        return None
    ic = np.array([s["_ic"] for s in sonuclar], float)
    ic_gecerli = ic[np.isfinite(ic)]
    spread_olan = [s for s in sonuclar if np.isfinite(s["_spread"]) and np.any(np.isfinite(s["_null"]))]

    gozlenen, p_havuz = np.nan, np.nan
    if spread_olan:
        gozlenen = float(np.mean([s["_spread"] for s in spread_olan]))
        null_havuz = np.nanmean(np.vstack([s["_null"] for s in spread_olan]), axis=0)
        null_havuz = null_havuz[np.isfinite(null_havuz)]
        if len(null_havuz) > 0:
            p_havuz = float((np.sum(null_havuz >= gozlenen) + 1) / (len(null_havuz) + 1))

    ort = lambda k: float(np.mean([s[k] for s in sonuclar]))
    ozet = {
        "n_hisse": len(sonuclar),
        "ic_ort": float(ic_gecerli.mean()) if len(ic_gecerli) else np.nan,
        "ic_pozitif_oran": float((ic_gecerli > 0).mean()) if len(ic_gecerli) else np.nan,
        "n_oos_ort": ort("_n_oos"),
        "spread_ort": gozlenen,
        "p_havuz": p_havuz,
        "model": ort("_model"),
        "bh": ort("_bh"),
        "faiz": ort("_faiz"),
        "mom": ort("_mom"),
        "rast": ort("_rast"),
        "marz": ort("_marz"),
        "dd_model": ort("_dd_model"),
        "dd_bh": ort("_dd_bh"),
        "islem_ort": ort("_islem"),
        "basari_ort": ort("_basari"),
        "model_gecen_bh": float(np.mean([s["_model"] > s["_bh"] for s in sonuclar])),
        "model_gecen_faiz": float(np.mean([s["_model"] > s["_faiz"] for s in sonuclar])),
        "tam_onay_sayisi": int(sum(1 for s in sonuclar if s.get("_elek_puan", 0) == 4)),
        "guclu_aday_sayisi": int(sum(1 for s in sonuclar if s.get("_elek_puan", 0) >= 3)),
    }
    kosullar = {
        f"permütasyon p < {ANLAMLILIK}": bool(np.isfinite(p_havuz) and p_havuz < ANLAMLILIK),
        "al-alma farkı > 0": bool(np.isfinite(gozlenen) and gozlenen > 0),
        "model > nakit faizi": ozet["model"] > ozet["faiz"],
        "model > rastgele": ozet["model"] > ozet["rast"],
    }
    ozet["kosullar"] = kosullar
    ozet["gecilen_kosul_sayisi"] = int(sum(1 for v in kosullar.values() if v))
    ozet["dogrulandi"] = all(kosullar.values())
    return ozet


def atlama_metni(atlananlar):
    if not atlananlar:
        return ""
    return "Atlanan hisseler: " + "; ".join(f"{k} ({n})" for k, n in atlananlar)


def ozet_metni(ozet, atlananlar):
    if ozet is None:
        return "Analiz edilebilen hisse yok.\n" + atlama_metni(atlananlar)
    p = lambda x: f"{x * 100:+.1f}%"
    satirlar = []
    if ozet["dogrulandi"]:
        satirlar.append("Hüküm: Model bu havuzda tüm kontrolleri geçti (4/4). Yatırım tavsiyesi değildir.")
    else:
        basarisiz = [k for k, v in ozet["kosullar"].items() if not v]
        satirlar.append(f"Hüküm: Model {ozet['gecilen_kosul_sayisi']}/4 kontrolü geçti.")
        satirlar.append("Geçemediği kontroller: " + ", ".join(basarisiz))

    satirlar += [
        "",
        f"Hisse sayısı: {ozet['n_hisse']} | Ortalama OOS satır: {ozet['n_oos_ort']:.0f} "
        f"(~{ozet['n_oos_ort'] / UFUK:.0f} pencere) | 4/4 Onay: {ozet['tam_onay_sayisi']} hisse",
        f"Ortalama IC: {ozet['ic_ort']:+.3f} | IC > 0 oranı: %{ozet['ic_pozitif_oran'] * 100:.0f}",
        f"Al-alma farkı (10g): {ozet['spread_ort'] * 100:+.2f}% | Permütasyon p: {ozet['p_havuz']:.3f}",
        "",
        f"Getiri (hisse ort.): Model {p(ozet['model'])} | B&H {p(ozet['bh'])} | "
        f"Faiz {p(ozet['faiz'])} | Momentum {p(ozet['mom'])} | Rastgele {p(ozet['rast'])}",
        f"Maruziyet: %{ozet['marz'] * 100:.0f} | İşlem: ~{ozet['islem_ort']:.0f} "
        f"(Kazanma: %{ozet['basari_ort'] * 100:.0f}) | Max DD: Model {p(ozet['dd_model'])} / B&H {p(ozet['dd_bh'])}",
        f"B&H'yi geçen: %{ozet['model_gecen_bh'] * 100:.0f} | Faizi geçen: %{ozet['model_gecen_faiz'] * 100:.0f}",
        "",
        "Not: Nakit faizi olarak TCMB tarihsel politika faizi takvimi kullanılmıştır. Havuz bugünün hisselerinden oluşur.",
    ]
    a = atlama_metni(atlananlar)
    if a:
        satirlar += ["", a]
    return "\n".join(satirlar)


def analiz_calistir(hisseler, ilerleme=None, haber_kullan=True, zorla_indir=False):
    ilerleme = ilerleme or (lambda i, n, mesaj: None)
    toplam = max(len(hisseler), 1)
    t0 = time.time()

    ilerleme(0, toplam, "XU100 endeks verisi kontrol ediliyor...")
    xu = veri_getir("XU100.IS", zorla_indir=zorla_indir)
    if xu is None:
        raise RuntimeError("XU100 endeks verisi alınamadı. İnternet bağlantısını kontrol edin.")
    xu_close = xu["Close"]

    if haber_kullan and NLP["pipe"] is not None:
        ilerleme(0, toplam, "Haber başlıkları analiz ediliyor...")
        _toplu_haber_on_yukle(hisseler)

    ilerleme(0, toplam, "Fiyat ve bilanço verileri hazırlanıyor...")
    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(lambda k: (veri_getir(f"{k}.IS", zorla_indir=zorla_indir), kar_marji_getir(k, zorla_indir=zorla_indir)), hisseler.keys()))

    sonuclar, atlananlar = [], []
    tamamlanan = 0
    kilit = threading.Lock()

    def _gorev(item):
        kod, sirket = item
        try:
            return kod, hisse_analiz_et(kod, sirket, xu_close, haber_kullan=haber_kullan, zorla_indir=False)
        except Exception as e:
            logging.exception("%s analiz hatası", kod)
            return kod, (None, f"hata: {type(e).__name__}: {e}")

    with ThreadPoolExecutor(max_workers=MAX_IS_PARCACIGI) as ex:
        gelecekler = {ex.submit(_gorev, item): item[0] for item in hisseler.items()}
        for fut in as_completed(gelecekler):
            kod, (sonuc, neden) = fut.result()
            with kilit:
                tamamlanan += 1
                if sonuc is None:
                    logging.info("%s atlandı: %s", kod, neden)
                    atlananlar.append((kod, neden))
                else:
                    sonuclar.append(sonuc)
                ilerleme(tamamlanan, toplam, f"{tamamlanan}/{toplam} - {kod}")

    sonuclar.sort(key=lambda s: (s.get("_elek_puan", 0), s.get("Beklenen (%)", -999)), reverse=True)
    atlananlar.sort(key=lambda x: x[0])

    ozet = havuz_ozeti_hesapla(sonuclar)
    sure = time.time() - t0
    if ozet is not None:
        ozet["sure_sn"] = sure

    return {
        "sonuclar": sonuclar,
        "atlananlar": atlananlar,
        "ozet": ozet,
        "metin": ozet_metni(ozet, atlananlar),
        "sure_sn": sure,
    }


def sonuclari_tabloya_cevir(sonuclar):
    if not sonuclar:
        return pd.DataFrame()
    df = pd.DataFrame([{k: v for k, v in s.items() if not k.startswith("_")} for s in sonuclar])
    return df.sort_values("Beklenen (%)", ascending=False).reset_index(drop=True)


def raporu_kaydet(sonuc, yol=RAPOR_DOSYASI):
    df = sonuclari_tabloya_cevir(sonuc["sonuclar"])
    if df.empty:
        raise ValueError("Kaydedilecek sonuç yok.")
    df = df.round(4)
    try:
        with pd.ExcelWriter(yol, engine="openpyxl") as yazici:
            df.to_excel(yazici, sheet_name="Hisseler", index=False)
            pd.DataFrame({"Özet": sonuc["metin"].split("\n")}).to_excel(
                yazici, sheet_name="Ozet", index=False,
            )
            if sonuc.get("atlananlar"):
                pd.DataFrame(sonuc["atlananlar"], columns=["Hisse", "Atlanma Nedeni"]).to_excel(
                    yazici, sheet_name="Atlananlar", index=False,
                )
        return yol
    except ImportError:
        csv_yol = os.path.splitext(yol)[0] + ".csv"
        df.to_csv(csv_yol, index=False, encoding="utf-8-sig")
        return csv_yol


# ---------------------------------------------------------------------
# 9. Masaüstü Arayüzü (Minimalist, Borderless, Açık/Koyu Mod)
# ---------------------------------------------------------------------
def arayuzu_baslat():
    import customtkinter as ctk
    from tkinter import messagebox, ttk
    import matplotlib.dates as mdates
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    TEMALAR = {
        "Light": {
            "bg": "#FFFFFF",
            "surface": "#F5F5F7",
            "surface_alt": "#EBEBEF",
            "text": "#1D1D1F",
            "muted": "#6E6E73",
            "accent": "#007AFF",
            "accent_hover": "#0062CC",
            "btn_sec": "#E5E5EA",
            "btn_sec_hover": "#D1D1D6",
            "btn_sec_text": "#1D1D1F",
            "pos": "#16A34A",
            "neg": "#DC2626",
            "warn": "#B45309",
            "sel_bg": "#E8F0FE",
            "sel_fg": "#1D1D1F",
        },
        "Dark": {
            "bg": "#1C1C1E",
            "surface": "#2C2C2E",
            "surface_alt": "#3A3A3C",
            "text": "#F5F5F7",
            "muted": "#98989D",
            "accent": "#0A84FF",
            "accent_hover": "#0070E0",
            "btn_sec": "#2C2C2E",
            "btn_sec_hover": "#3A3A3C",
            "btn_sec_text": "#F5F5F7",
            "pos": "#30D158",
            "neg": "#FF453A",
            "warn": "#FF9F0A",
            "sel_bg": "#0A84FF",
            "sel_fg": "#FFFFFF",
        },
    }

    SUTUNLAR = [
        ("Hisse", 74),
        ("Fiyat", 80),
        ("Beklenen (%)", 102),
        ("Hedef", 80),
        ("Stop", 80),
        ("R/R", 62),
        ("Başarı (%)", 86),
        ("Strateji (%)", 94),
        ("Al-Tut (%)", 86),
        ("Net Marj (%)", 90),
        ("Haber", 168),
        ("Algoritma", 128),
        ("Sinyal", 68),
        ("Güven", 110),
        ("Not", 165),
    ]

    ctk.set_default_color_theme("blue")

    class QuantApp(ctk.CTk):
        def __init__(self):
            super().__init__()
            self.title("BIST Quant")
            self.geometry("1460x880")
            self.minsize(1160, 720)

            self.tema_modu = "Light"
            ctk.set_appearance_mode(self.tema_modu)

            self.kuyruk = queue.Queue()
            self.son_sonuc = None
            self.hisse_haritasi = {}
            self.secili_kod = None
            self.calisiyor = False
            self.siralama_sutun = "Güven"
            self.siralama_azalan = True
            self.aktif_filtre = "Tümü"

            self._arayuz_olustur()
            self._tema_uygula()
            threading.Thread(target=self._nlp_thread, daemon=True).start()
            self.after(80, self._kuyrugu_isle)

        def _arayuz_olustur(self):
            self.ust_bar = ctk.CTkFrame(self, corner_radius=0, border_width=0)
            self.ust_bar.pack(fill="x", padx=24, pady=(18, 10))

            sol_baslik = ctk.CTkFrame(self.ust_bar, fg_color="transparent")
            sol_baslik.pack(side="left")

            self.lbl_baslik = ctk.CTkLabel(sol_baslik, text="BIST Quant", font=("Segoe UI", 24, "bold"))
            self.lbl_baslik.pack(anchor="w")

            self.lbl_alt_baslik = ctk.CTkLabel(
                sol_baslik,
                text="Walk-forward doğrulamalı analiz aracı. Yatırım tavsiyesi değildir.",
                font=("Segoe UI", 11),
            )
            self.lbl_alt_baslik.pack(anchor="w", pady=(1, 0))

            sag_kontroller = ctk.CTkFrame(self.ust_bar, fg_color="transparent")
            sag_kontroller.pack(side="right")

            self.seg_tema = ctk.CTkSegmentedButton(
                sag_kontroller,
                values=["Açık", "Koyu"],
                font=("Segoe UI", 12),
                height=32,
                border_width=0,
                command=self._tema_degisti,
            )
            self.seg_tema.set("Açık")
            self.seg_tema.pack(side="left", padx=(0, 14))

            self.sw_haber = ctk.CTkSwitch(sag_kontroller, text="Haber", font=("Segoe UI", 12), border_width=0)
            self.sw_haber.select()
            self.sw_haber.pack(side="left", padx=(0, 12))

            self.sw_zorla = ctk.CTkSwitch(sag_kontroller, text="Yenile", font=("Segoe UI", 12), border_width=0)
            self.sw_zorla.pack(side="left", padx=(0, 14))

            self.btn_baslat = ctk.CTkButton(
                sag_kontroller,
                text="Analizi Başlat",
                font=("Segoe UI", 12, "bold"),
                width=128,
                height=34,
                corner_radius=8,
                border_width=0,
                command=self.baslat,
            )
            self.btn_baslat.pack(side="left", padx=(0, 8))

            self.btn_excel = ctk.CTkButton(
                sag_kontroller,
                text="Dışa Aktar",
                font=("Segoe UI", 12),
                width=106,
                height=34,
                corner_radius=8,
                border_width=0,
                state="disabled",
                command=self.aktar,
            )
            self.btn_excel.pack(side="left")

            # Özet metrik kartları
            self.kpi_cerceve = ctk.CTkFrame(self, fg_color="transparent")
            self.kpi_cerceve.pack(fill="x", padx=24, pady=(0, 10))
            for i in range(4):
                self.kpi_cerceve.grid_columnconfigure(i, weight=1, uniform="kpi")

            self.kpi_hukum = self._kpi_karti_olustur(self.kpi_cerceve, 0, "MODEL GÜVENİ", "Bekleniyor", "Analiz başlatılmadı")
            self.kpi_ic = self._kpi_karti_olustur(self.kpi_cerceve, 1, "İŞLEM BAŞARISI", "-", "Ortalama kazanma oranı")
            self.kpi_getiri = self._kpi_karti_olustur(self.kpi_cerceve, 2, "STRATEJİ vs AL-TUT", "-", "Geçmiş test getirisi")
            self.kpi_elek = self._kpi_karti_olustur(self.kpi_cerceve, 3, "ÖNE ÇIKANLAR", "-", "Tam onay ve güçlü adaylar")

            # Filtre ve durum satırı
            self.filtre_bar = ctk.CTkFrame(self, corner_radius=10, border_width=0)
            self.filtre_bar.pack(fill="x", padx=24, pady=(0, 10))

            sol_filtre = ctk.CTkFrame(self.filtre_bar, fg_color="transparent")
            sol_filtre.pack(side="left", padx=12, pady=8)

            self.seg_filtre = ctk.CTkSegmentedButton(
                sol_filtre,
                values=["Tümü", "Al", "Güçlü (3+)", "Tam Onay"],
                font=("Segoe UI", 12),
                height=30,
                border_width=0,
                command=self._filtre_degisti,
            )
            self.seg_filtre.set("Tümü")
            self.seg_filtre.pack(side="left", padx=(0, 12))

            self.ent_ara = ctk.CTkEntry(
                sol_filtre,
                placeholder_text="Hisse ara...",
                width=200,
                height=30,
                corner_radius=8,
                border_width=0,
                font=("Segoe UI", 12),
            )
            self.ent_ara.pack(side="left")
            self.ent_ara.bind("<KeyRelease>", lambda _e: self._tabloyu_yenile())

            sag_durum = ctk.CTkFrame(self.filtre_bar, fg_color="transparent")
            sag_durum.pack(side="right", padx=14, pady=8)

            self.lbl_durum = ctk.CTkLabel(sag_durum, text="Hazır (NLP modeli yükleniyor)", font=("Segoe UI", 12))
            self.lbl_durum.pack(side="left", padx=(0, 12))

            self.ilerleme = ctk.CTkProgressBar(sag_durum, width=180, height=6, border_width=0, corner_radius=3)
            self.ilerleme.pack(side="left")
            self.ilerleme.set(0)

            # Ana tablo
            self.tablo_cerceve = ctk.CTkFrame(self, corner_radius=10, border_width=0)
            self.tablo_cerceve.pack(fill="both", expand=True, padx=24, pady=(0, 10))

            self.stil = ttk.Style()
            self.stil.theme_use("clam")

            self.tablo = ttk.Treeview(
                self.tablo_cerceve,
                columns=[s[0] for s in SUTUNLAR],
                show="headings",
                height=11,
                style="Apple.Treeview",
            )
            for ad, genislik in SUTUNLAR:
                self.tablo.heading(ad, text=ad, command=lambda c=ad: self._sutun_sirala(c))
                hiza = "w" if ad in ("Not", "Haber") else "center"
                self.tablo.column(ad, width=genislik, anchor=hiza, stretch=(ad == "Not"))

            dikey = ttk.Scrollbar(self.tablo_cerceve, orient="vertical", command=self.tablo.yview)
            yatay = ttk.Scrollbar(self.tablo_cerceve, orient="horizontal", command=self.tablo.xview)
            self.tablo.configure(yscrollcommand=dikey.set, xscrollcommand=yatay.set)
            dikey.pack(side="right", fill="y", padx=(0, 4), pady=4)
            yatay.pack(side="bottom", fill="x", padx=4, pady=(0, 4))
            self.tablo.pack(fill="both", expand=True, padx=6, pady=6)
            self.tablo.bind("<<TreeviewSelect>>", self._satir_secildi)

            # Alt sekme paneli
            self.alt_sekmeler = ctk.CTkTabview(
                self,
                height=225,
                corner_radius=10,
                border_width=0,
            )
            self.alt_sekmeler.pack(fill="x", padx=24, pady=(0, 18))

            s_detay = self.alt_sekmeler.add("Hisse Detayı")
            s_grafik = self.alt_sekmeler.add("Grafikler")
            s_ozet = self.alt_sekmeler.add("Havuz Özeti")
            s_kurallar = self.alt_sekmeler.add("Quant Kuralları")
            s_hisseler = self.alt_sekmeler.add("Hisse Havuzu")

            self.txt_detay = ctk.CTkTextbox(s_detay, height=160, wrap="word", font=("Consolas", 12), border_width=0)
            self.txt_detay.pack(fill="both", expand=True, padx=4, pady=4)
            self._metin_yaz(self.txt_detay, "Tablodan bir hisse seçtiğinizde işlem planı, Quant elek karnesi ve haberler burada görüntülenir.")

            self.grafik_fig = Figure(figsize=(10, 2.35), dpi=100)
            self.grafik_canvas = FigureCanvasTkAgg(self.grafik_fig, master=s_grafik)
            self.grafik_canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)

            self.ozet_kutusu = ctk.CTkTextbox(s_ozet, height=160, wrap="word", font=("Consolas", 12), border_width=0)
            self.ozet_kutusu.pack(fill="both", expand=True, padx=4, pady=4)
            self._metin_yaz(self.ozet_kutusu, "Analiz tamamlandığında havuz doğrulama raporu burada görüntülenir.")

            self.txt_kurallar = ctk.CTkTextbox(s_kurallar, height=160, wrap="word", font=("Segoe UI", 12), border_width=0)
            self.txt_kurallar.pack(fill="both", expand=True, padx=4, pady=4)
            self._metin_yaz(self.txt_kurallar, kurallari_oku())

            havuz_sol = ctk.CTkFrame(s_hisseler, fg_color="transparent")
            havuz_sol.pack(side="left", fill="both", expand=True, padx=4, pady=4)
            self.txt_hisseler_duzenle = ctk.CTkTextbox(havuz_sol, height=155, font=("Consolas", 12), border_width=0)
            self.txt_hisseler_duzenle.pack(fill="both", expand=True)
            self._hisse_editorunu_doldur()

            havuz_sag = ctk.CTkFrame(s_hisseler, fg_color="transparent", width=210)
            havuz_sag.pack(side="right", fill="y", padx=12, pady=4)
            self.lbl_havuz_bilgi = ctk.CTkLabel(
                havuz_sag,
                text="hisseler.txt\nHer satır: KOD,Şirket Adı",
                font=("Segoe UI", 11),
                justify="left",
            )
            self.lbl_havuz_bilgi.pack(anchor="w", pady=(2, 10))
            self.btn_liste_kaydet = ctk.CTkButton(
                havuz_sag, text="Listeyi Kaydet", height=32, corner_radius=8,
                border_width=0, font=("Segoe UI", 12, "bold"), command=self._hisse_editorunu_kaydet,
            )
            self.btn_liste_kaydet.pack(fill="x", pady=4)
            self.btn_liste_sifirla = ctk.CTkButton(
                havuz_sag, text="Varsayılana Dön", height=32, corner_radius=8,
                border_width=0, font=("Segoe UI", 12), command=self._varsayilan_hisselere_don,
            )
            self.btn_liste_sifirla.pack(fill="x", pady=4)

        def _kpi_karti_olustur(self, ebeveyn, sutun, baslik, deger, alt_metin):
            kart = ctk.CTkFrame(ebeveyn, corner_radius=10, border_width=0)
            kart.grid(row=0, column=sutun, padx=(0 if sutun == 0 else 6, 0 if sutun == 3 else 6), sticky="nsew")
            lbl_b = ctk.CTkLabel(kart, text=baslik, font=("Segoe UI", 10, "bold"))
            lbl_b.pack(anchor="w", padx=14, pady=(10, 0))
            lbl_d = ctk.CTkLabel(kart, text=deger, font=("Segoe UI", 17, "bold"))
            lbl_d.pack(anchor="w", padx=14, pady=(2, 0))
            lbl_a = ctk.CTkLabel(kart, text=alt_metin, font=("Segoe UI", 11))
            lbl_a.pack(anchor="w", padx=14, pady=(0, 10))
            return {"kart": kart, "baslik": lbl_b, "deger": lbl_d, "alt": lbl_a}

        def _tema_degisti(self, secim):
            self.tema_modu = "Dark" if secim == "Koyu" else "Light"
            ctk.set_appearance_mode(self.tema_modu)
            self._tema_uygula()

        def _tema_uygula(self):
            t = TEMALAR[self.tema_modu]
            self.configure(fg_color=t["bg"])
            self.ust_bar.configure(fg_color=t["bg"])
            self.lbl_baslik.configure(text_color=t["text"])
            self.lbl_alt_baslik.configure(text_color=t["muted"])

            self.seg_tema.configure(
                fg_color=t["surface"],
                selected_color=t["bg"],
                selected_hover_color=t["surface_alt"],
                unselected_color=t["surface"],
                unselected_hover_color=t["surface_alt"],
                text_color=t["text"],
            )
            self.sw_haber.configure(text_color=t["text"], progress_color=t["accent"], fg_color=t["surface_alt"])
            self.sw_zorla.configure(text_color=t["text"], progress_color=t["accent"], fg_color=t["surface_alt"])

            self.btn_baslat.configure(fg_color=t["accent"], hover_color=t["accent_hover"], text_color="#FFFFFF")
            self.btn_excel.configure(fg_color=t["btn_sec"], hover_color=t["btn_sec_hover"], text_color=t["btn_sec_text"])

            for kpi in (self.kpi_hukum, self.kpi_ic, self.kpi_getiri, self.kpi_elek):
                kpi["kart"].configure(fg_color=t["surface"])
                kpi["baslik"].configure(text_color=t["muted"])
                kpi["deger"].configure(text_color=t["text"])
                kpi["alt"].configure(text_color=t["muted"])

            self.filtre_bar.configure(fg_color=t["surface"])
            self.seg_filtre.configure(
                fg_color=t["surface_alt"],
                selected_color=t["bg"],
                selected_hover_color=t["bg"],
                unselected_color=t["surface_alt"],
                unselected_hover_color=t["surface"],
                text_color=t["text"],
            )
            self.ent_ara.configure(fg_color=t["bg"], text_color=t["text"], placeholder_text_color=t["muted"])
            self.lbl_durum.configure(text_color=t["muted"])
            self.ilerleme.configure(fg_color=t["surface_alt"], progress_color=t["accent"])

            self.tablo_cerceve.configure(fg_color=t["surface"])
            self.stil.configure(
                "Apple.Treeview",
                background=t["bg"],
                foreground=t["text"],
                fieldbackground=t["bg"],
                rowheight=34,
                borderwidth=0,
                relief="flat",
                font=("Segoe UI", 10),
            )
            self.stil.map(
                "Apple.Treeview",
                background=[("selected", t["sel_bg"])],
                foreground=[("selected", t["sel_fg"])],
            )
            self.stil.configure(
                "Apple.Treeview.Heading",
                background=t["surface"],
                foreground=t["muted"],
                font=("Segoe UI", 10, "bold"),
                relief="flat",
                borderwidth=0,
                padding=(4, 7),
            )
            self.stil.map("Apple.Treeview.Heading", background=[("active", t["surface_alt"])])
            self.stil.layout("Apple.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])

            self.tablo.tag_configure("pozitif", foreground=t["pos"])
            self.tablo.tag_configure("negatif", foreground=t["neg"])
            self.tablo.tag_configure("uyari", foreground=t["warn"])
            self.tablo.tag_configure("notr", foreground=t["muted"])
            self.tablo.tag_configure("zebra", background=t["surface"])

            self.alt_sekmeler.configure(
                fg_color=t["surface"],
                segmented_button_fg_color=t["surface_alt"],
                segmented_button_selected_color=t["bg"],
                segmented_button_selected_hover_color=t["bg"],
                segmented_button_unselected_color=t["surface_alt"],
                segmented_button_unselected_hover_color=t["surface"],
                text_color=t["text"],
            )
            for kutu in (self.txt_detay, self.ozet_kutusu, self.txt_kurallar, self.txt_hisseler_duzenle):
                kutu.configure(fg_color=t["bg"], text_color=t["text"])

            self.lbl_havuz_bilgi.configure(text_color=t["muted"])
            self.btn_liste_kaydet.configure(fg_color=t["accent"], hover_color=t["accent_hover"], text_color="#FFFFFF")
            self.btn_liste_sifirla.configure(fg_color=t["btn_sec"], hover_color=t["btn_sec_hover"], text_color=t["btn_sec_text"])

            if self.son_sonuc and self.son_sonuc.get("ozet"):
                self._kpi_guncelle(self.son_sonuc["ozet"], self.son_sonuc.get("sure_sn", 0.0))
            self._grafik_guncelle(self.hisse_haritasi.get(self.secili_kod) if self.secili_kod else None)

        def _metin_yaz(self, kutu, metin):
            kutu.configure(state="normal")
            kutu.delete("1.0", "end")
            kutu.insert("1.0", metin)
            kutu.configure(state="disabled")

        def _hisse_editorunu_doldur(self):
            mevcut = hisse_listesi_yukle()
            self.txt_hisseler_duzenle.delete("1.0", "end")
            self.txt_hisseler_duzenle.insert("1.0", "\n".join(f"{k},{a}" for k, a in mevcut.items()))

        def _hisse_editorunu_kaydet(self):
            icerik = self.txt_hisseler_duzenle.get("1.0", "end").strip().splitlines()
            yeni_liste = {}
            for s in icerik:
                s = s.strip()
                if not s or s.startswith("#"):
                    continue
                parca = s.split(",", 1)
                kod = parca[0].strip().upper().replace(".IS", "")
                if kod:
                    yeni_liste[kod] = parca[1].strip() if len(parca) > 1 else ""
            if not yeni_liste:
                messagebox.showwarning("Uyarı", "En az bir hisse kodu girmelisiniz.")
                return
            if hisse_listesi_kaydet(yeni_liste):
                messagebox.showinfo("Kaydedildi", f"{len(yeni_liste)} hisse kaydedildi.")

        def _varsayilan_hisselere_don(self):
            hisse_listesi_kaydet(VARSAYILAN_HISSELER)
            self._hisse_editorunu_doldur()
            messagebox.showinfo("Bilgi", "Varsayılan hisse listesi yüklendi.")

        def _nlp_thread(self):
            self.kuyruk.put(("nlp", nlp_yukle()))

        def _analiz_thread(self, haber_kullan, zorla_indir):
            try:
                sonuc = analiz_calistir(
                    hisse_listesi_yukle(),
                    ilerleme=lambda i, n, m: self.kuyruk.put(("ilerleme", i / max(n, 1), m)),
                    haber_kullan=haber_kullan,
                    zorla_indir=zorla_indir,
                )
                self.kuyruk.put(("bitti", sonuc))
            except Exception as e:
                logging.exception("Analiz hatası")
                self.kuyruk.put(("hata", f"{type(e).__name__}: {e}"))

        def _kuyrugu_isle(self):
            t = TEMALAR[self.tema_modu]
            try:
                while True:
                    mesaj = self.kuyruk.get_nowait()
                    tur = mesaj[0]
                    if tur == "ilerleme":
                        self.ilerleme.set(mesaj[1])
                        self.lbl_durum.configure(text=mesaj[2], text_color=t["text"])
                    elif tur == "nlp":
                        metin = {
                            "hazir": "NLP modeli hazır",
                            "hata": "NLP modeli yüklenemedi (haber devre dışı)",
                        }.get(mesaj[1], mesaj[1])
                        if not self.calisiyor:
                            self.lbl_durum.configure(text=f"Hazır • {metin}", text_color=t["muted"])
                    elif tur == "bitti":
                        self._sonucu_goster(mesaj[1])
                    elif tur == "hata":
                        self.calisiyor = False
                        self.btn_baslat.configure(state="normal", text="Analizi Başlat")
                        self.lbl_durum.configure(text=f"Hata: {mesaj[1]}", text_color=t["neg"])
                        messagebox.showerror("Hata", mesaj[1])
            except queue.Empty:
                pass
            self.after(80, self._kuyrugu_isle)

        def baslat(self):
            if self.calisiyor:
                return
            self.calisiyor = True
            self.btn_baslat.configure(state="disabled", text="Çalışıyor...")
            self.btn_excel.configure(state="disabled")
            self.tablo.delete(*self.tablo.get_children())
            self.ilerleme.set(0.02)
            self._metin_yaz(self.ozet_kutusu, "Analiz çalışıyor...")
            threading.Thread(
                target=self._analiz_thread,
                args=(bool(self.sw_haber.get()), bool(self.sw_zorla.get())),
                daemon=True,
            ).start()

        def _filtre_degisti(self, secim):
            self.aktif_filtre = secim
            self._tabloyu_yenile()

        def _sutun_sirala(self, sutun):
            if self.siralama_sutun == sutun:
                self.siralama_azalan = not self.siralama_azalan
            else:
                self.siralama_sutun = sutun
                self.siralama_azalan = True
            self._tabloyu_yenile()

        def _kpi_guncelle(self, ozet, sure_sn):
            if not ozet:
                return
            t = TEMALAR[self.tema_modu]
            gecilen = ozet["gecilen_kosul_sayisi"]
            if ozet["dogrulandi"]:
                self.kpi_hukum["deger"].configure(text="Doğrulandı (4/4)", text_color=t["pos"])
            else:
                renk = t["warn"] if gecilen >= 2 else t["neg"]
                self.kpi_hukum["deger"].configure(text=f"Sınırlı ({gecilen}/4)", text_color=renk)
            self.kpi_hukum["alt"].configure(text=f"Perm. p={ozet['p_havuz']:.3f} • {sure_sn:.1f} sn")

            ic_s = f"{ozet['ic_ort']:+.3f}" if np.isfinite(ozet["ic_ort"]) else "-"
            sp_s = f"{ozet['spread_ort'] * 100:+.2f}%" if np.isfinite(ozet["spread_ort"]) else "-"
            self.kpi_ic["deger"].configure(
                text=f"%{ozet['basari_ort'] * 100:.0f} Kazanma",
                text_color=t["pos"] if ozet["basari_ort"] >= 0.55 else t["text"],
            )
            self.kpi_ic["alt"].configure(text=f"Ortalama IC: {ic_s} • {ozet['n_hisse']} hisse")

            m_pct, bh_pct, fz_pct = ozet["model"] * 100, ozet["bh"] * 100, ozet["faiz"] * 100
            self.kpi_getiri["deger"].configure(
                text=f"{m_pct:+.1f}%  (Al-Tut {bh_pct:+.1f}%)",
                text_color=t["pos"] if m_pct > bh_pct else t["text"],
            )
            self.kpi_getiri["alt"].configure(text=f"Nakit Faizi: {fz_pct:+.1f}% • Geçen: %{ozet['model_gecen_bh'] * 100:.0f}")

            tam, guclu = ozet["tam_onay_sayisi"], ozet["guclu_aday_sayisi"]
            self.kpi_elek["deger"].configure(
                text=f"{tam} Tam Onay • {guclu} Güçlü",
                text_color=t["pos"] if tam > 0 else (t["warn"] if guclu > 0 else t["muted"]),
            )
            self.kpi_elek["alt"].configure(text=f"Piyasada Kalma: %{ozet['marz'] * 100:.0f} • Ort. İşlem: {ozet['islem_ort']:.0f}")

        def _sonucu_goster(self, sonuc):
            t = TEMALAR[self.tema_modu]
            self.calisiyor = False
            self.btn_baslat.configure(state="normal", text="Analizi Başlat")
            self.son_sonuc = sonuc
            self.hisse_haritasi = {s["Hisse"]: s for s in sonuc["sonuclar"]}
            self._metin_yaz(self.ozet_kutusu, sonuc["metin"])

            if not sonuc["sonuclar"]:
                self.lbl_durum.configure(text="Analiz edilebilen hisse yok.", text_color=t["neg"])
                self.alt_sekmeler.set("Havuz Özeti")
                return

            self._kpi_guncelle(sonuc["ozet"], sonuc.get("sure_sn", 0.0))
            self._tabloyu_yenile()
            self.btn_excel.configure(state="normal")
            self.ilerleme.set(1.0)
            dogrulandi = bool(sonuc["ozet"] and sonuc["ozet"]["dogrulandi"])
            sure_sn = sonuc.get("sure_sn", 0.0)
            self.lbl_durum.configure(
                text=f"Tamamlandı ({sure_sn:.1f} sn)",
                text_color=t["pos"] if dogrulandi else t["muted"],
            )

        def _tabloyu_yenile(self):
            if not self.son_sonuc or not self.son_sonuc["sonuclar"]:
                return
            self.tablo.delete(*self.tablo.get_children())

            arama = self.ent_ara.get().strip().upper()
            liste = list(self.son_sonuc["sonuclar"])

            if self.aktif_filtre == "Al":
                liste = [s for s in liste if s["Sinyal"] == "Al"]
            elif self.aktif_filtre == "Güçlü (3+)":
                liste = [s for s in liste if s.get("_elek_puan", 0) >= 3]
            elif self.aktif_filtre == "Tam Onay":
                liste = [s for s in liste if s.get("_elek_puan", 0) == 4]

            if arama:
                liste = [
                    s for s in liste
                    if arama in s["Hisse"].upper() or arama in s.get("_sirket", "").upper()
                ]

            sutun = self.siralama_sutun
            def _anahtar(s):
                if sutun == "Güven":
                    return (s.get("_elek_puan", 0), s.get("Beklenen (%)", -999))
                val = s.get(sutun, "")
                if isinstance(val, (int, float, np.floating)):
                    if np.isnan(val):
                        return -1e18 if self.siralama_azalan else 1e18
                    return float(val)
                return str(val)

            liste.sort(key=_anahtar, reverse=self.siralama_azalan)

            for ad, _ in SUTUNLAR:
                ok = (" ▼" if self.siralama_azalan else " ▲") if ad == sutun else ""
                self.tablo.heading(ad, text=ad + ok)

            dogrulandi = bool(self.son_sonuc["ozet"] and self.son_sonuc["ozet"]["dogrulandi"])
            nan = lambda x, f: "-" if pd.isna(x) else f.format(x)

            for idx, s in enumerate(liste):
                puan = s.get("_elek_puan", 0)
                al_mi = s["Sinyal"] == "Al"
                if al_mi and (dogrulandi or puan >= 3):
                    etiket = "pozitif"
                elif al_mi and puan == 2:
                    etiket = "uyari"
                elif not dogrulandi and puan < 2:
                    etiket = "notr"
                else:
                    etiket = "negatif" if not al_mi else "uyari"

                satir_taglar = (etiket, "zebra") if idx % 2 == 1 else (etiket,)
                self.tablo.insert(
                    "",
                    "end",
                    iid=s["Hisse"],
                    tags=satir_taglar,
                    values=(
                        s["Hisse"],
                        f"{s['Fiyat']:.2f}",
                        f"{s['Beklenen (%)']:+.2f}%",
                        f"{s['Hedef']:.2f}",
                        f"{s['Stop']:.2f}",
                        f"{s['R/R']:.2f}x",
                        f"%{s['Başarı (%)']:.0f}",
                        f"{s['Strateji (%)']:+.1f}%",
                        f"{s['Al-Tut (%)']:+.1f}%",
                        nan(s.get("Net Marj (%)"), "{:+.1f}%"),
                        s["Haber"],
                        s["Algoritma"],
                        s["Sinyal"],
                        s["Güven"],
                        s["Not"],
                    ),
                )

            cocuklar = self.tablo.get_children()
            if cocuklar:
                self.tablo.selection_set(cocuklar[0])
                self._hisse_detayini_goster(cocuklar[0])

        def _satir_secildi(self, _event=None):
            secim = self.tablo.selection()
            if secim:
                self._hisse_detayini_goster(secim[0])

        def _hisse_detayini_goster(self, kod):
            s = self.hisse_haritasi.get(kod)
            if not s:
                return
            self.secili_kod = kod
            sirket = s.get("_sirket", "")
            fin = s.get("_finansal", {})
            nm = fin.get("net_marj", np.nan)
            fm = fin.get("faaliyet_marj", np.nan)
            tr = fin.get("marj_trend", np.nan)
            fin_ozet = (
                f"Net Marj %{nm:.1f} | Faaliyet Marjı %{fm:.1f} | Trend {tr:+.1f}p ({fin.get('donem', '-')})"
                if np.isfinite(nm) and np.isfinite(fm)
                else (f"Net Marj %{nm:.1f} ({fin.get('donem', '-')})" if np.isfinite(nm) else "Finansal veri yok")
            )
            ic_s = f"{s['_ic']:+.3f}" if np.isfinite(s.get("_ic", np.nan)) else "-"
            sp_s = f"{s['_spread_pct']:+.2f}%" if np.isfinite(s.get("_spread_pct", np.nan)) else "-"
            pp_s = f"{s['_perm_p']:.3f}" if np.isfinite(s.get("_perm_p", np.nan)) else "-"

            neden_metni = (
                f"{kod} için son veriye ({s['_son_veri']}) göre 10 iş gününde {s['Beklenen (%)']:+.2f}% getiri bekleniyor "
                f"(Hedef: {s['Hedef']:.2f} TL, Stop: {s['Stop']:.2f} TL / %{s['_stop_risk_pct']:.1f} risk). "
                f"Bu hissede iç doğrulamada en başarılı olan {s['Algoritma']} algoritması seçildi; "
                f"geçmiş testlerde işlemlerin %{s['Başarı (%)']:.0f}'ında kâr elde edildi ve güncel haber algısı {s['Haber']}."
            )

            satirlar = [
                f"{kod} ({sirket}) - Özet ve İşlem Planı",
                "-" * 65,
                neden_metni,
                "",
                f"Son Fiyat   : {s['Fiyat']:.2f} TL ({s['_son_veri']}) | Ort. Hacim: {s['_hacim_m']:.1f} M TL/gün",
                f"Hedef / Stop: {s['Hedef']:.2f} TL / {s['Stop']:.2f} TL (Risk %{s['_stop_risk_pct']:.1f}) | R/R: {s['R/R']:.2f}x",
                f"Teknik      : RSI(14) {s['_son_rsi']:.1f} | ATR(14) {s['_atr']:.2f} TL | Volatilite %{s['_son_vol']:.1f}",
                f"Temel       : {fin_ozet}",
                f"OOS Test    : Strateji {s['Strateji (%)']:+.1f}% | Al-Tut {s['Al-Tut (%)']:+.1f}% | Faiz {s['_faiz']*100:+.1f}% | Maruziyet %{s['_marz']*100:.0f}",
                f"İstatistik  : IC {ic_s} | Al-Alma Farkı {sp_s} | Şans Testi (p) {pp_s}",
                "",
                f"4 Aşamalı Güven Karnesi ({s['Güven']}):",
            ]
            for adim_ad, gecti, aciklama in s.get("_elek_adimlar", []):
                durum = "GEÇTİ" if gecti else "KALDI"
                satirlar.append(f"  [{durum}] {adim_ad}: {aciklama}")

            satirlar += ["", f"Haberler / KAP ({s['Haber']}):"]
            haberler = s.get("_haber_basliklar", [])
            if haberler:
                satirlar.extend(f"  - {b}" for b in haberler)
            else:
                satirlar.append("  - Eşleşen güncel haber başlığı yok veya NLP devre dışı.")

            self._metin_yaz(self.txt_detay, "\n".join(satirlar))
            self._grafik_guncelle(s)

        def _grafik_guncelle(self, s):
            t = TEMALAR[self.tema_modu]
            self.grafik_fig.clear()
            self.grafik_fig.patch.set_facecolor(t["bg"])

            if not s:
                ax = self.grafik_fig.add_subplot(111)
                ax.set_facecolor(t["bg"])
                ax.text(0.5, 0.5, "Grafik için tablodan bir hisse seçin", color=t["muted"], ha="center", va="center", fontsize=11)
                ax.axis("off")
                self.grafik_canvas.draw_idle()
                return

            ax1 = self.grafik_fig.add_subplot(121)
            ax2 = self.grafik_fig.add_subplot(122)

            for ax in (ax1, ax2):
                ax.set_facecolor(t["bg"])
                ax.tick_params(colors=t["muted"], labelsize=8)
                for kenar in ax.spines.values():
                    kenar.set_visible(False)
                ax.grid(True, linestyle=":", linewidth=0.6, color=t["surface_alt"], alpha=0.8)

            # Sol grafik: Fiyat + Hedef / Stop
            g_t = s.get("_grafik_tarih", [])
            g_f = s.get("_grafik_fiyat", [])
            if g_t and g_f:
                ax1.plot(g_t, g_f, color=t["accent"], linewidth=1.6, label="Kapanış")
                ax1.axhline(s["Hedef"], color=t["pos"], linestyle="--", linewidth=1.1, label=f"Hedef {s['Hedef']:.2f}")
                ax1.axhline(s["Stop"], color=t["neg"], linestyle="--", linewidth=1.1, label=f"Stop {s['Stop']:.2f}")
                ax1.set_title(f"{s['Hisse']} Son 120 Gün ve Hedef/Stop", color=t["text"], fontsize=10, fontweight="bold", pad=6)
                ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%y"))
                ax1.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=t["text"])

            # Sağ grafik: OOS Model vs B&H kümülatif getiri eğrisi
            o_t = s.get("_oos_tarih", [])
            o_m = s.get("_oos_model_egri", [])
            o_b = s.get("_oos_bh_egri", [])
            if o_t and o_m:
                ax2.plot(o_t, o_m, color=t["pos"], linewidth=1.6, label=f"{s['Algoritma']} ({s['Strateji (%)']:+.1f}%)")
                ax2.plot(o_t, o_b, color=t["muted"], linewidth=1.3, linestyle="-", label=f"Al-Tut ({s['Al-Tut (%)']:+.1f}%)")
                ax2.axhline(0.0, color=t["surface_alt"], linewidth=0.8)
                ax2.set_title(f"{s['Hisse']} Out-of-Sample Getiri (%)", color=t["text"], fontsize=10, fontweight="bold", pad=6)
                ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%y"))
                ax2.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=t["text"])

            self.grafik_fig.tight_layout(pad=1.2)
            self.grafik_canvas.draw_idle()

        def aktar(self):
            if not self.son_sonuc:
                return
            try:
                yol = raporu_kaydet(self.son_sonuc)
                messagebox.showinfo("Başarılı", f"Rapor kaydedildi:\n{yol}")
            except Exception as e:
                messagebox.showerror("Hata", f"Rapor kaydedilemedi: {e}")

    QuantApp().mainloop()


# ---------------------------------------------------------------------
# 10. Konsol Modu ve Giriş Noktası
# ---------------------------------------------------------------------
def konsol_modu(hisse_kodlari=None, zorla_indir=False):
    hisseler = hisse_listesi_yukle()
    if hisse_kodlari:
        hisseler = {k: hisseler.get(k, VARSAYILAN_HISSELER.get(k, "")) for k in hisse_kodlari}
    print("Haber modeli yükleniyor...")
    nlp_yukle()
    sonuc = analiz_calistir(hisseler, ilerleme=lambda i, n, m: print(m), zorla_indir=zorla_indir)
    df = sonuclari_tabloya_cevir(sonuc["sonuclar"])
    if not df.empty:
        goster = [c for c in df.columns if c != "Not"]
        with pd.option_context("display.width", 260, "display.max_columns", None):
            print("\n" + df[goster].round(3).to_string(index=False))
    print("\n" + sonuc["metin"])
    print(f"\nSüre: {sonuc.get('sure_sn', 0.0):.1f} saniye.")


if __name__ == "__main__":
    loglamayi_kur()
    ap = argparse.ArgumentParser(description="BIST Quant Analiz Aracı")
    ap.add_argument("--cli", action="store_true", help="konsol modu")
    ap.add_argument("--hisseler", type=str, default="", help="virgülle ayrılmış hisse kodları")
    ap.add_argument("--yenile", action="store_true", help="önbelleği yoksay ve verileri yeniden indir")
    args = ap.parse_args()
    if args.cli:
        secilenler = [h.strip().upper() for h in args.hisseler.split(",") if h.strip()] or None
        konsol_modu(secilenler, zorla_indir=args.yenile)
    else:
        arayuzu_baslat()
