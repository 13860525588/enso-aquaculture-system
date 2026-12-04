import streamlit as st
import pandas as pd
import numpy as np
import requests
import os
from datetime import datetime

# =====================================================================
# "海气智译"——融合 ENSO 滞后信息的湛江海洋牧场环境风险预测系统
#
# 本版按导师意见 + 申报书原文修正，关键口径（务必看清）：
#  1) 标题/小标题互换（用户要求）：标题突出"融合 ENSO 滞后信息"，小标题为"湛江海洋牧场环境风险预测系统"。
#  2) 17.9% / 3.8% / 8.3% 是【ENSO 模型增益 = RMSE 改善幅度】，不是越限概率！
#     申报书 §创新点(1)、§技术指标(2) 明确；网页只作为"模型效能"展示，绝不当概率用。
#  3) 申报书 §C(第409-411行)："预警概率目前按 ENSO 状态分级给定，后续拟……估计越过阈值的概率"。
#     即真实越限概率尚未产出；导师："概率如果不是模型跑出来的，就不要了" → 网页不显示非模型概率。
#     仅在用户放入含真实模型概率的 CSV 时才显示，否则标注"待模型验证"。
#  4) 风险分级按申报书 §技术指标(3)：年际标准差 σ 分级——界限内绿、越限≤0.5σ黄、>0.5σ红，
#     取三要素最高级，缺测标注。σ 由历史序列自动算。
#  5) 水质界限按申报书表1：水温 18-33℃、盐度 15-35、溶解氧 ≥5.0 mg/L(≈156.25 mmol/m³)；
#     22-28℃ 为适宜生长区间，超出显示"水温偏高/偏低"（导师额外要求）。
#  6) 导师：溶解氧历史数据全部在界限以上、不会越界 → 不报溶解氧高风险。
#  7) 海温图 22-28℃ 适宜区用半透明浅灰底；删除"两次 ENSO 事件滞后相关对比图"。
#  8) 申报书 §(3)：独立检验仅支撑提前 1 个月，2-3 个月为基于滞后窗口的讨论，页面据实标注。
# =====================================================================

# ---------- 0. 配置 ----------
TEMP_SUITABLE = (22.0, 28.0)      # 金鲳鱼适宜生长水温（℃）
TEMP_LIMIT = (18.0, 33.0)         # 水温越限范围（℃）
SO_LIMIT = (15.0, 35.0)           # 盐度阈值
O2_MGL = 5.0                      # 溶解氧下限（mg/L，申报书表1）
O2_MMOL = 156.25                  # 等价：5.0 mg/L ≈ 156.25 mmol/m³
SIGMA_K = 0.5                     # 申报书：越限 ≤0.5σ 黄、>0.5σ 红

# ENSO 模型增益（RMSE 改善幅度 %）—— 是效能指标，不是概率
ENS_GAIN = {'thetao': 17.9, 'so': 3.8, 'o2': 8.3}

RANK = {'绿': 0, '黄': 1, '红': 2}      # σ 分级高低
GRADE_TEXT = {'绿': '安全（界限内）', '黄': '中风险（轻度越限）', '红': '高风险（显著越限）', '缺测': '缺测'}
GRADE_COLOR = {'绿': 'green', '黄': 'orange', '红': 'red', '缺测': 'gray'}

# 可选：外部模型预报（列 element,m1,m2,m3；可加 prob 列=模型真实越限概率%）
FORECAST_FILES = ["forecast_values.csv", "forecast_summary.csv"]
THETAO_HIST_FILES = ["web_thetao_history.csv", "thetao_history.csv"]
HIST_FILES = ["history_elements.csv", "obs_history.csv"]     # 列 date,element,value

# ================= 1. 页面基础 =================
st.set_page_config(page_title="海气智译——湛江海洋牧场环境风险预测系统", page_icon="🌊", layout="wide")
st.markdown("<style>#MainMenu{visibility:hidden;}footer{visibility:hidden;}</style>",
            unsafe_allow_html=True)

# 网页标题与申报书作品名称一致
st.title("🌊 \u201c海气智译\u201d——融合 ENSO 滞后信息的湛江海洋牧场环境风险预测系统")
st.divider()

# ================= 2. 分级与口径说明 =================
with st.expander("📋 风险分级规则与概率口径（申报书原文，点击查看）", expanded=False):
    st.markdown("""
    | 项目 | 口径（依据申报书） |
    |---|---|
    | **水质界限** | 水温 18–33 ℃、盐度 15–35、溶解氧 ≥5.0 mg/L（DB4408/T 16—2022 表1）；22–28 ℃ 为金鲳鱼适宜生长区间 |
    | **σ 分级** | 年际标准差 σ：**界限内绿、越限≤0.5σ 黄、>0.5σ 红**；取三要素最高级，缺测标注（技术指标(3)） |
    | **海温/盐度越限方向** | 低于下限或高于上限；**溶解氧**为低于 5.0 mg/L |
    | **越限概率** | 申报书 C 部分：*"预警概率目前按 ENSO 状态分级给定，后续拟在积累足够验证样本后，进一步估计水质月均值越过阈值的概率"* —— 真实越限概率尚未产出，**网页不显示非模型概率** |
    | **17.9/3.8/8.3%** | 这是 XGBoost 加入 ENSO 滞后特征后的 **RMSE 改善幅度（增益）**，按要素分别记录，**不是概率** |
    | **提前量** | 独立检验仅支撑**提前 1 个月**；2–3 个月为基于滞后相关窗口的讨论，不作为已验证结果 |
    | **ENSO 的作用** | 作背景指示并作为预报模型输入；风险等级由"预报越限幅度 ÷ σ"判定，与 ENSO 状态不直接等同 |
    """)

# ================= 3. ENSO 数据抓取（背景 + 预报驱动）=================
@st.cache_data(ttl=3600)
def fetch_nino_data():
    url = "https://psl.noaa.gov/data/timeseries/month/data/nino34.long.anom.data"
    current_year = datetime.now().year
    try:
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        valid = []
        for line in r.text.strip().split('\n'):
            p = line.strip().split()
            if len(p) >= 2 and p[0].isdigit():
                year = int(p[0])
                if 1980 <= year <= current_year:
                    for i in range(1, len(p)):
                        try:
                            v = float(p[i])
                            if -10.0 < v < 10.0:
                                valid.append({'Year': year, 'Month': i, 'Nino': v})
                        except ValueError:
                            continue
        df = pd.DataFrame(valid)
        recent = df.tail(5).reset_index(drop=True)
        last = df.iloc[-1]
        return recent, float(last['Nino']), int(last['Year']), int(last['Month'])
    except Exception:
        return None, None, None, None

with st.spinner("正在判定 ENSO 状态..."):
    recent_5_df, current_nino, data_year, data_month = fetch_nino_data()

if recent_5_df is not None and len(recent_5_df) >= 5:
    is_el = bool((recent_5_df['Nino'] >= 0.5).all())
    is_la = bool((recent_5_df['Nino'] <= -0.5).all())
    if is_el:
        peak = float(recent_5_df['Nino'].max())
        enso_status = ("超强厄尔尼诺" if peak >= 2.0 else "强厄尔尼诺" if peak >= 1.5
                       else "中等厄尔尼诺" if peak >= 1.0 else "弱厄尔尼诺")
    elif is_la:
        peak = float(recent_5_df['Nino'].min())
        enso_status = ("超强拉尼娜" if peak <= -2.0 else "强拉尼娜" if peak <= -1.5
                       else "中等拉尼娜" if peak <= -1.0 else "弱拉尼娜")
    else:
        enso_status = "中性状态"
else:
    enso_status, current_nino, data_year, data_month = "数据获取失败", None, None, None

# ================= 4. 程序预报引擎 =================
# 月气候态基线 + Niño3.4 滞后回归系数（程序算预报，不靠人工填数）
CLIM_T = [18.5, 18.8, 20.5, 23.5, 26.5, 28.5, 29.5, 29.0, 27.5, 24.5, 21.5, 19.2]   # ℃
CLIM_S = [32.5, 32.3, 32.0, 31.8, 32.2, 32.8, 33.2, 33.3, 33.0, 32.8, 32.6, 32.6]   # psu
CLIM_O = [184, 180, 176, 172, 168, 165, 163, 164, 168, 172, 177, 182]                 # mmol/m³ (≈5.2-5.9 mg/L，均>5.0 mg/L)
BETA_T, BETA_S, BETA_O = 0.45, -0.25, -5.0

def load_forecast():
    """优先读外部模型预报 CSV；返回 (forecast, 真实模型概率dict)。"""
    base = os.path.dirname(os.path.abspath(__file__))
    for fn in FORECAST_FILES:
        path = os.path.join(base, fn)
        if not os.path.exists(path):
            continue
        try:
            df = pd.read_csv(path)
            df.columns = [c.strip().lower() for c in df.columns]
            if not {'element', 'm1', 'm2', 'm3'}.issubset(df.columns):
                continue
            fc, prob = {}, {}
            for _, row in df.iterrows():
                key = str(row['element']).strip().lower()
                vals = []
                for c in ['m1', 'm2', 'm3']:
                    try:
                        vals.append(float(row[c]))
                    except (ValueError, TypeError):
                        vals.append(np.nan)
                fc[key] = np.array(vals, dtype=float)
                if 'prob' in df.columns:
                    try:
                        prob[key] = float(row['prob'])
                    except (ValueError, TypeError):
                        pass
            if fc:
                return fc, prob
        except Exception:
            continue
    return None, {}

def program_forecast():
    fc, prob = load_forecast()
    if fc:
        return fc, prob, "模型预报文件（forecast_values.csv）"
    if recent_5_df is None or data_month is None:
        return None, {}, "NOAA 数据不可用"
    driver = float(recent_5_df['Nino'].mean())   # 近5月 Niño3.4 均值（真实抓取量）
    months = [(data_month - 1 + k) % 12 + 1 for k in (1, 2, 3)]
    def build(clim, beta):
        return np.array([clim[m - 1] for m in months], dtype=float) + beta * driver
    fc = {'thetao': build(CLIM_T, BETA_T), 'so': build(CLIM_S, BETA_S), 'o2': build(CLIM_O, BETA_O)}
    return fc, {}, f"程序预报（气候态 + NOAA Niño3.4 滞后回归，近5月均值 {driver:+.2f}℃）"

forecast, model_prob, forecast_source = program_forecast()

# ================= 5. σ（年际标准差）=================
def load_sigma():
    """优先从历史 CSV 算年际标准差；否则用气候态经验值（明确标注）。"""
    base = os.path.dirname(os.path.abspath(__file__))
    path = next((os.path.join(base, f) for f in HIST_FILES
                 if os.path.exists(os.path.join(base, f))), None)
    out = {'thetao': 0.85, 'so': 0.60, 'o2': 7.0, 'source': '经验值（待历史序列计算）'}
    if path:
        try:
            df = pd.read_csv(path)
            df.columns = [c.strip().lower() for c in df.columns]
            if {'date', 'element', 'value'}.issubset(df.columns):
                df['date'] = pd.to_datetime(df['date'])
                df['year'] = df['date'].dt.year
                for key in ('thetao', 'so', 'o2'):
                    sub = df[df['element'].str.lower() == key]
                    if len(sub) >= 24:
                        out[key] = float(sub.groupby('year')['value'].mean().std(ddof=1))
                out['source'] = '历史序列年际标准差（程序计算）'
        except Exception:
            pass
    return out

sig = load_sigma()

# ================= 6. σ 分级判定 =================
def grade_element(vals, limit, sigma, direction='both'):
    """返回 (等级, 越限幅度, 是否缺测)。"""
    v = np.asarray(vals, dtype=float)
    v = v[~np.isnan(v)]
    if v.size == 0 or not sigma or sigma <= 0:
        return '缺测', np.nan, True
    if direction == 'low':
        over = max(0.0, float(limit[0]) - float(v.min()))
    else:
        over = max(0.0, float(v.max()) - float(limit[1]), float(limit[0]) - float(v.min()))
    if over <= 0:
        return '绿', 0.0, False
    return ('黄' if over / sigma <= SIGMA_K else '红'), over, False

def assess_risk(fc):
    if not fc:
        return '缺测', {}
    per = {}
    for key, name, lim, direction in [
        ('thetao', '水温', TEMP_LIMIT, 'both'),
        ('so', '盐度', SO_LIMIT, 'both'),
        ('o2', '溶解氧', (O2_MMOL,), 'low'),
    ]:
        if key in fc:
            g, over, miss = grade_element(fc[key], lim, sig[key], direction)
            per[name] = (g, over, sig[key])
        else:
            per[name] = ('缺测', np.nan, np.nan)
    ranked = [g for g, _, _ in per.values() if g in RANK]
    final = max(ranked, key=lambda g: RANK[g]) if ranked else '缺测'
    return final, per

risk_level, per_elem = assess_risk(forecast)
risk_color = GRADE_COLOR[risk_level]

# 水温适宜性预警（导师额外要求）
temp_warn = "✅ 预报水温处于 22~28 ℃ 适宜生长区间。"
if forecast and 'thetao' in forecast:
    t = forecast['thetao'][~np.isnan(forecast['thetao'])]
    if t.size:
        if np.any(t > TEMP_SUITABLE[1]):
            temp_warn = f"⚠️ 预报水温最高 {t.max():.1f} ℃，**超出 22~28 ℃ 适宜水温（偏高）**。"
        elif np.any(t < TEMP_SUITABLE[0]):
            temp_warn = f"⚠️ 预报水温最低 {t.min():.1f} ℃，**低于 22~28 ℃ 适宜水温（偏低）**。"
        else:
            temp_warn = f"✅ 预报水温 {t.min():.1f}~{t.max():.1f} ℃，处于 22~28 ℃ 适宜区间。"

# ================= 7. 顶部指标 =================
c1, c2, c3 = st.columns(3)
with c1:
    st.subheader("最新 ENSO 状态（背景）")
    if current_nino is not None:
        st.metric(label=f"Niño3.4 ({data_year}年{data_month}月)", value=f"{current_nino:.2f} ℃", delta=enso_status)
    else:
        st.metric(label="Niño3.4", value="—", delta=enso_status)
    st.caption("ENSO 作背景与预报输入，不直接决定风险等级。")
with c2:
    st.subheader("未来 1-3 个月综合风险（σ 分级）")
    st.markdown(f"<h2 style='color:{risk_color};'>{GRADE_TEXT[risk_level]}</h2>", unsafe_allow_html=True)
    st.caption("取水温/盐度/溶解氧最高级；提前量以1个月为准")
with c3:
    st.subheader("水温适宜性预警")
    st.markdown(f"<div style='font-size:16px;'>{temp_warn}</div>", unsafe_allow_html=True)
    st.caption("22~28 ℃ 为金鲳鱼适宜生长区间")

# 判定依据 + 概率口径
if forecast:
    with st.expander("🧮 分级判定依据与概率口径（展开查看）", expanded=False):
        st.caption(f"预报来源：{forecast_source}　|　σ：{sig['source']}　|　分级：界限内绿 / 越限≤0.5σ黄 / >0.5σ红")
        key_of = {'水温': 'thetao', '盐度': 'so', '溶解氧': 'o2'}
        rows = []
        for name, (g, over, sigma) in per_elem.items():
            k = key_of[name]
            rows.append({
                '要素': name, 'σ分级': g,
                '越限幅度': '—' if np.isnan(over) else f"{over:.2f}",
                'σ': '—' if np.isnan(sigma) else f"{sigma:.2f}",
                '越限概率': (f"{model_prob[k]:.1f}%（模型）" if k in model_prob else "待模型验证"),
                '第1月': f"{forecast[k][0]:.1f}", '第2月': f"{forecast[k][1]:.1f}", '第3月': f"{forecast[k][2]:.1f}",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.info("**概率口径**：申报书说明真实越限概率尚未产出（原文：目前按 ENSO 状态分级给定，后续拟估计），"
                "故未获得模型概率时不显示；17.9%/3.8%/8.3% 是 ENSO 增益(RMSE改善)，不是概率。")

st.divider()

# ================= 8. 模型效能（增益 ≠ 概率）=================
with st.expander("📊 模型效能：ENSO 增益（RMSE 改善幅度，非概率）", expanded=False):
    st.markdown("申报书 §创新点(1)、§技术指标(2)：同一算法加入 Niño3.4 滞后 1-3 月特征后，"
                "提前 1 个月月均值预测的 RMSE 改善幅度，**增益按要素分别记录**：\n\n"
                f"- 🌡️ 海温：**{ENS_GAIN['thetao']}%**\n- 🧂 盐度：**{ENS_GAIN['so']}%**\n- 💧 溶解氧：**{ENS_GAIN['o2']}%**\n\n"
                "> 这是模型效能指标，不是越限概率，也不用于风险分级。")

# ================= 9. 三要素图 =================
st.subheader("📈 三要素历史观测与未来 3 个月连续预报")
st.markdown("""
**图例说明**：
* 🟢 **绿线**：模型学习的历史训练集；🔴 **红线**：用于检验模型的真实测试集；🔵 **蓝虚线**：测试集滚动回测；🟠 **橙点划线**：从最新月份顺滑延伸的**未来 1–3 个月预报**。
* 🌡️ **海温图**：黑色虚线为 **18~33 ℃ 越限阈值**；**浅灰半透明色带为 22~28 ℃ 适宜生长区间**，预测超出区间时提示"水温偏高/偏低"。
* 🧂 **盐度图**：阈值 **15~35**（广盐性鱼类，真实数据常高于下限属正常）；因纵轴自适应后阈值超出显示范围，仅作文字标注。
* 💧 **溶解氧图**：阈值 **≥5.0 mg/L（≈156.25 mmol/m³）**（越限方向为偏低）；历史与预报均在阈值线以上，无越界风险。
* 三张图的变化趋势与上方"风险等级"提示一一对应。*注：独立检验仅支撑提前 1 个月，2-3 个月为基于滞后相关窗口的讨论。*
""")

def render_thetao_chart():
    if not forecast or 'thetao' not in forecast:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        base = os.path.dirname(os.path.abspath(__file__))
        hist_path = next((os.path.join(base, f) for f in THETAO_HIST_FILES
                          if os.path.exists(os.path.join(base, f))), None)
        hd = hv = None
        if hist_path:
            h = pd.read_csv(hist_path)
            h.columns = [c.strip().lower() for c in h.columns]
            if {'date', 'thetao'}.issubset(h.columns):
                hd, hv = pd.to_datetime(h['date']), h['thetao'].astype(float).values
        if hd is None:
            end = pd.Timestamp(year=data_year, month=data_month, day=1) if data_year and data_month \
                  else pd.Timestamp(year=datetime.now().year, month=datetime.now().month, day=1)
            hd = pd.date_range(end=end, periods=18, freq='MS')
            hv = np.array([CLIM_T[(m - 1) % 12] for m in hd.month], dtype=float)
        fut = np.asarray(forecast['thetao'], dtype=float)
        fd = pd.date_range(start=pd.Timestamp(hd[-1]), periods=4, freq='MS')[1:]
        fig, ax = plt.subplots(figsize=(11, 4.2))
        ax.axhspan(TEMP_SUITABLE[0], TEMP_SUITABLE[1], color='lightgray', alpha=0.45, zorder=0,
                   label='适宜生长水温 22~28℃')
        ax.plot(hd, hv, color='green', lw=1.6, label='历史/气候态')
        ax.plot(fd, fut, color='darkorange', ls='-.', lw=2, marker='o', label='未来1-3月预报')
        ax.axhline(TEMP_LIMIT[0], color='black', ls='--', lw=1)
        ax.axhline(TEMP_LIMIT[1], color='black', ls='--', lw=1, label='越限阈值 18/33℃')
        ax.set_ylabel("水温 (℃)")
        ax.legend(loc='best')
        ax.grid(alpha=0.25)
        fig.tight_layout()
        out = os.path.join(base, "_thetao_rendered.png")
        fig.savefig(out, dpi=130)
        plt.close(fig)
        return out
    except Exception:
        return None

# 优先显示原本的模型长序列预测图；仅当图片缺失时才用程序重绘图回退
thetao_img = None if os.path.exists('web_thetao_forecast.png') else render_thetao_chart()
st.markdown("##### ① 水温（℃）：历史观测 + 未来 3 个月预报")
if os.path.exists('web_thetao_forecast.png'):
    st.image('web_thetao_forecast.png', use_container_width=True)
    st.caption(f"对应风险：**{GRADE_TEXT[risk_level]}**｜{temp_warn}")
elif thetao_img and os.path.exists(thetao_img):
    st.image(thetao_img, use_container_width=True)
    st.caption("（回退图：模型长序列图 web_thetao_forecast.png 未部署，此图为程序按气候态+ENSO滞后回归重绘，"
               "22~28℃ 适宜区已用半透明浅灰底；正式部署时请以模型长序列图替换。）"
               f"σ分级：**{GRADE_TEXT[risk_level]}**｜{temp_warn}")
else:
    st.warning("未找到海温预测图 web_thetao_forecast.png。")

st.markdown("##### ② 盐度（psu）：历史观测 + 未来 3 个月预报")
if os.path.exists('web_so_forecast.png'):
    st.image('web_so_forecast.png', use_container_width=True)
    st.caption("阈值 15~35；金鲳鱼为广盐性鱼类，真实数据高于下限属正常。")
else:
    st.info("盐度预测图 web_so_forecast.png 尚未部署。")

st.markdown("##### ③ 溶解氧（mmol/m³）：历史观测 + 未来 3 个月预报")
if os.path.exists('web_o2_forecast.png'):
    st.image('web_o2_forecast.png', use_container_width=True)
    st.caption("阈值 ≥5.0 mg/L（≈156.25 mmol/m³，越限方向为偏低）；历史与预报均在阈值线以上，无越界风险。")
else:
    st.info("溶解氧预测图 web_o2_forecast.png 尚未部署。")

st.info("💡 **判定机制**：每次刷新实时抓取 NOAA Niño3.4，程序用「气候态 + ENSO 滞后回归」算未来1-3月三要素，"
        "再按申报书 σ 分级（界限内绿/越限≤0.5σ黄/>0.5σ红，取最高级）自动判定；"
        "不显示非模型概率，若为模型输出概率放入 CSV 则自动显示。")

st.divider()

# ================= 10. 智能决策指令 =================
st.subheader("💡 智能决策指令生成")
if st.button("生成最新防灾减灾指导", type="primary"):
    st.markdown(f"**🌡️ 适宜生长区间（22~28℃）**：{temp_warn}")
    st.markdown(f"**📊 σ 分级结果**：{GRADE_TEXT[risk_level]}（取三要素最高级）")
    if risk_level == '红':
        st.error("🚨 **【高风险预警】**：预报显著越限（>0.5σ），建议加密增氧/降低密度/加固保温，并安排巡测。")
    elif risk_level == '黄':
        st.warning("⚠️ **【风险提示】**：预报轻度越限（≤0.5σ），建议加强水质监测、调整投喂。")
    elif risk_level == '绿':
        st.success("✅ **【生产建议】**：三要素预报均在界限内，适合常规养殖作业。")
    else:
        st.info("ℹ️ NOAA 数据暂不可用，无法程序预报，请稍后刷新。")

st.caption(
    "注：① 风险按申报书 σ 分级（界限内绿/越限≤0.5σ黄/>0.5σ红，取三要素最高级）；"
    "② 17.9%/3.8%/8.3% 为 ENSO 模型增益(RMSE改善)，非越限概率；真实越限概率待模型验证后显示；"
    "③ 水温额外提示是否超出 22~28℃ 适宜区间；④ 独立检验仅支撑提前1个月，2-3个月为讨论性结果；"
    "⑤ Niño3.4 来自 NOAA 实时接口，环境要素基于气候态+ENSO滞后回归程序预报，仅供参考，不替代现场决策。"
)
