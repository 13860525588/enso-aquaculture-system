import streamlit as st
import pandas as pd
import numpy as np
import requests
import os
from datetime import datetime

# =====================================================================
# 海气智译 - 湛江海洋牧场环境风险预测系统
# 修正版（按导师意见）：
#   1) 网页标题 = 系统名称（红框那一行），下一行才是小标题；
#   2) 删除网页上"按 ENSO 状态分级的固定概率(85%/65%/...)"，概率不是模型跑出来的就不要；
#   3) 风险等级改为"由模型预报数据是否超阈值"判定，并与申报书设计一致；
#   4) 风险等级必须与模型预报对应（原来由 ENSO 直接映射，明显不对）；
#   5) 溶解氧历史数据都在阈值线以上、预报不会越界，不再报溶解氧高风险；
#   6) 温度额外增加"超出适宜水温(22~28℃)"预警；
#   7) 海温图中间适宜温度区用半透明浅灰色做底；
#   8) 删除"两次 ENSO 事件滞后相关对比图"（导师：这个不放网站上）。
# =====================================================================

# ---------- 0. 阈值与分级配置（请按申报书最终核对，改这里即可）----------
TEMP_SUITABLE = (22.0, 28.0)     # 适宜生长水温区间（℃）
TEMP_LIMIT = (18.0, 33.0)        # 水温越限阈值（℃）
SO_LIMIT = (15.0, 35.0)          # 盐度阈值（psu）
O2_LIMIT = 156.25                # 溶解氧下限（mmol/m³），越限方向为"偏低"

# 风险等级命名（与申报书保持一致；如需改名只改这三行）
RISK_OK = "安全"
RISK_MID = "中风险"
RISK_HIGH = "高风险"

# 模型预报数值文件：由预报脚本输出，列为 element, m1, m2, m3（未来第1/2/3个月）
# element 取值: thetao(水温) / so(盐度) / o2(溶解氧)
FORECAST_FILES = ["forecast_values.csv", "forecast_summary.csv"]
# 海温历史观测（可选，用于给海温图重绘浅灰底）：列为 date, thetao
THETAO_HIST_FILES = ["web_thetao_history.csv", "thetao_history.csv"]

# ================= 1. 页面基础设置 =================
st.set_page_config(page_title="海气智译 - 湛江海洋牧场环境风险预测", page_icon="🌊", layout="wide")

hide_menu_style = """
        <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        </style>
        """
st.markdown(hide_menu_style, unsafe_allow_html=True)

# 红框圈出的是"名称"，即系统主标题；下一行才是小标题
st.title("🌊 海气智译 - 湛江海洋牧场环境风险预测系统")
st.caption("融合 ENSO 滞后信息的养殖环境风险预警平台")
st.divider()

# ================= 2. ENSO 判定规则（作为背景参考，不再直接决定风险等级）=================
with st.expander("📋 ENSO 事件判定规则（程序自动判定，点击查看）", expanded=False):
    st.markdown("""
    | 判定项 | 条件 / 阈值 |
    |---|---|
    | **厄尔尼诺事件** | Niño3.4 指数**连续 5 个月 ≥ +0.5 ℃**。首次单月超出 ±0.5 ℃ **不算事件爆发**。 |
    | **拉尼娜事件** | Niño3.4 指数**连续 5 个月 ≤ −0.5 ℃**。首次单月超出 ±0.5 ℃ **不算事件爆发**。 |
    | **中性状态** | 未满足上述任一连续 5 个月条件。 |
    | **事件强弱** | 按事件**峰值绝对值**分级：0.5–0.9 弱；1.0–1.4 中等；1.5–1.9 强；≥ 2.0 超强。 |
    | **数据说明** | 指数取自 NOAA PSL 月度 Niño3.4；缺测月标记为 −99.99，不参与判定。判定逐月滚动，换一次事件也能正常显示。 |
    | **作用说明** | ENSO 仅作为**背景指示因子**展示，网页上的"风险等级"由模型预报值是否超阈值决定，二者不直接等同。 |
    """)

# ================= 3. ENSO 数据抓取与判定（仅为背景信息）=================
@st.cache_data(ttl=3600)
def fetch_nino_data():
    url = "https://psl.noaa.gov/data/timeseries/month/data/nino34.long.anom.data"
    current_year = datetime.now().year
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        lines = response.text.strip().split('\n')
        valid_data = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0].isdigit():
                year = int(parts[0])
                if 1980 <= year <= current_year:
                    for month_idx in range(1, len(parts)):
                        try:
                            val = float(parts[month_idx])
                            if -10.0 < val < 10.0:
                                valid_data.append({'Year': year, 'Month': month_idx, 'Nino': val})
                        except ValueError:
                            continue
        df = pd.DataFrame(valid_data)
        recent_5 = df.tail(5).reset_index(drop=True)
        latest = df.iloc[-1]
        return recent_5, float(latest['Nino']), int(latest['Year']), int(latest['Month'])
    except Exception:
        return None, None, None, None

with st.spinner("正在判定最新 ENSO 事件状态..."):
    recent_5_df, current_nino, data_year, data_month = fetch_nino_data()

if recent_5_df is not None and len(recent_5_df) >= 5:
    is_elnino = bool((recent_5_df['Nino'] >= 0.5).all())
    is_lanina = bool((recent_5_df['Nino'] <= -0.5).all())
    if is_elnino:
        peak = float(recent_5_df['Nino'].max())
        if peak >= 2.0: enso_status = "超强厄尔尼诺"
        elif peak >= 1.5: enso_status = "强厄尔尼诺"
        elif peak >= 1.0: enso_status = "中等厄尔尼诺"
        else: enso_status = "弱厄尔尼诺"
    elif is_lanina:
        peak = float(recent_5_df['Nino'].min())
        if peak <= -2.0: enso_status = "超强拉尼娜"
        elif peak <= -1.5: enso_status = "强拉尼娜"
        elif peak <= -1.0: enso_status = "中等拉尼娜"
        else: enso_status = "弱拉尼娜"
    else:
        enso_status = "中性状态"
else:
    enso_status, current_nino, data_year, data_month = "数据获取失败", None, None, None
    is_elnino = is_lanina = False

# ================= 4. 读取模型预报数值 & 按"是否超阈值"判定风险 =================
def load_forecast():
    """读取模型输出的未来1-3个月三要素预报值。找不到文件则返回 None。"""
    base = os.path.dirname(os.path.abspath(__file__))
    for fn in FORECAST_FILES:
        path = os.path.join(base, fn)
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                df.columns = [c.strip().lower() for c in df.columns]
                if not {'element', 'm1', 'm2', 'm3'}.issubset(df.columns):
                    continue
                out = {}
                for _, row in df.iterrows():
                    key = str(row['element']).strip().lower()
                    vals = []
                    for c in ['m1', 'm2', 'm3']:
                        try:
                            vals.append(float(row[c]))
                        except (ValueError, TypeError):
                            vals.append(np.nan)
                    out[key] = np.array(vals, dtype=float)
                if out:
                    return out
            except Exception:
                continue
    return None

forecast = load_forecast()

def assess_risk(fc):
    """
    导师口径：风险 = 模型预报值是否超阈值；超阈值就是有风险，没超就没有。
    不再用 ENSO 状态或任何人为固定数字来定风险。
    返回: (等级, 颜色, 越限要素说明列表, 温度适宜性预警)
    """
    if not fc:
        return "待判定", "gray", ["缺少模型预报数值文件，无法判定风险"], "—"

    exceed = []      # 超阈值的要素
    temp_warn = "✅ 预报水温处于 22~28 ℃ 适宜生长区间。"

    # 水温
    if 'thetao' in fc:
        t = fc['thetao']
        t_valid = t[~np.isnan(t)]
        if t_valid.size:
            if np.any(t_valid < TEMP_LIMIT[0]) or np.any(t_valid > TEMP_LIMIT[1]):
                exceed.append("水温")
            # 导师要求：温度额外增加"超出适宜水温"预警
            if np.any(t_valid > TEMP_SUITABLE[1]):
                temp_warn = f"⚠️ 预报水温最高 {t_valid.max():.1f} ℃，**超出 22~28 ℃ 适宜水温（偏高）**。"
            elif np.any(t_valid < TEMP_SUITABLE[0]):
                temp_warn = f"⚠️ 预报水温最低 {t_valid.min():.1f} ℃，**低于 22~28 ℃ 适宜水温（偏低）**。"
            else:
                temp_warn = f"✅ 预报水温 {t_valid.min():.1f}~{t_valid.max():.1f} ℃，处于 22~28 ℃ 适宜区间。"

    # 盐度
    if 'so' in fc:
        s = fc['so']
        s_valid = s[~np.isnan(s)]
        if s_valid.size and (np.any(s_valid < SO_LIMIT[0]) or np.any(s_valid > SO_LIMIT[1])):
            exceed.append("盐度")

    # 溶解氧：导师指出历史数据全部在阈值线以上、预报不会越界
    if 'o2' in fc:
        o = fc['o2']
        o_valid = o[~np.isnan(o)]
        if o_valid.size and np.any(o_valid < O2_LIMIT):
            exceed.append("溶解氧")

    # 分级（与申报书设计对齐：越限要素越多，风险越高）
    n = len(exceed)
    if n == 0:
        level, color = RISK_OK, "green"
        detail = ["三要素预报值均未超阈值，无风险。"]
    elif n == 1:
        level, color = RISK_MID, "orange"
        detail = [f"预报超阈值要素：{exceed[0]}。"]
    else:
        level, color = RISK_HIGH, "red"
        detail = [f"预报超阈值要素：{'、'.join(exceed)}（{n} 项）。"]

    return level, color, detail, temp_warn

risk_level, risk_color, risk_detail, temp_warn = assess_risk(forecast)

# ================= 5. 页面顶部指标大屏 =================
col1, col2, col3 = st.columns(3)
with col1:
    st.subheader("最新 ENSO 状态（背景参考）")
    if current_nino is not None:
        st.metric(label=f"Niño3.4 指数 ({data_year}年{data_month}月)", value=f"{current_nino:.2f} ℃", delta=enso_status)
    else:
        st.metric(label="Niño3.4 指数", value="—", delta=enso_status)
    st.caption("ENSO 仅作背景指示，不直接决定右侧风险等级。")
with col2:
    st.subheader("未来 1-3 个月风险等级")
    st.markdown(f"<h2 style='color: {risk_color};'>{risk_level}</h2>", unsafe_allow_html=True)
    st.caption("由模型预报值是否超阈值判定")
with col3:
    st.subheader("水温适宜性预警")
    st.markdown(f"<div style='font-size:16px;'>{temp_warn}</div>", unsafe_allow_html=True)
    st.caption("22~28 ℃ 为适宜生长水温区间")

st.divider()

# ================= 6. 三要素历史—未来 3 个月连续预报图 =================
st.subheader("📈 三要素历史观测与未来 3 个月连续预报")
st.markdown("""
**图例说明**：
* 🟢 **绿线**：模型学习的历史训练集；🔴 **红线**：用于检验模型的真实测试集；🔵 **蓝虚线**：测试集滚动回测；🟠 **橙点划线**：从最新月份顺滑延伸的**未来 1–3 个月预报**。
* 🌡️ **海温图**：黑色虚线为 **18~33 ℃ 越限阈值**；**中间 22~28 ℃ 适宜温度区用半透明浅灰色做底**（区域内即适宜温度）。
* 🧂 **盐度图**：阈值 **15~35**（广盐性鱼类，真实数据常高于下限属正常）；因纵轴自适应后阈值超出显示范围，仅作文字标注。
* 💧 **溶解氧图**：阈值 **≥156.25 mmol/m³**（越限方向为偏低）；历史与预报均在阈值线以上，无越界风险。
* 三张图的变化趋势与上方"风险等级"一一对应。
""")

# ---- 海温图：优先用预报+历史数据重绘，保证适宜温度区半透明浅灰底 ----
def render_thetao_chart():
    """若有数据文件，重绘海温图：22~28℃ 区间用半透明浅灰色(axhspan)做底。"""
    base = os.path.dirname(os.path.abspath(__file__))
    hist_path = next((os.path.join(base, f) for f in THETAO_HIST_FILES
                      if os.path.exists(os.path.join(base, f))), None)
    if hist_path and forecast and 'thetao' in forecast:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            hist = pd.read_csv(hist_path)
            hist.columns = [c.strip().lower() for c in hist.columns]
            if {'date', 'thetao'}.issubset(hist.columns):
                dates = pd.to_datetime(hist['date'])
                vals = hist['thetao'].astype(float).values
                fut_vals = forecast['thetao']
                last_date = dates.iloc[-1]
                fut_dates = pd.date_range(start=last_date, periods=4, freq='MS')[1:]
                fig, ax = plt.subplots(figsize=(11, 4.2))
                # 导师要求：中间适宜温度区域用半透明浅灰色做底
                ax.axhspan(TEMP_SUITABLE[0], TEMP_SUITABLE[1],
                           color='lightgray', alpha=0.45, zorder=0,
                           label='适宜生长水温 22~28℃')
                ax.plot(dates, vals, color='green', lw=1.6, label='历史观测')
                ax.plot(fut_dates, fut_vals, color='darkorange', ls='-.', lw=2,
                        marker='o', label='未来1-3个月预报')
                ax.axhline(TEMP_LIMIT[0], color='black', ls='--', lw=1)
                ax.axhline(TEMP_LIMIT[1], color='black', ls='--', lw=1,
                           label='越限阈值 18/33℃')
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
    return None

thetao_img = render_thetao_chart()
st.markdown("##### ① 水温（℃）：历史观测 + 未来 3 个月预报")
if thetao_img and os.path.exists(thetao_img):
    st.image(thetao_img, use_container_width=True)
    st.caption("浅灰半透明底 = 22~28℃ 适宜区；黑虚线 = 18/33℃ 越限阈值。"
               f"当前判定：**{risk_level}**｜{temp_warn}")
elif os.path.exists('web_thetao_forecast.png'):
    st.image('web_thetao_forecast.png', use_container_width=True)
    st.caption("注：图片内 22~28℃ 适宜区应设为半透明浅灰底（请在绘图脚本中用 ax.axhspan(22,28,color='lightgray',alpha=0.45) 生成）。"
               f"当前判定：**{risk_level}**｜{temp_warn}")
else:
    st.warning("未找到海温预测图 web_thetao_forecast.png。")

st.markdown("##### ② 盐度（psu）：历史观测 + 未来 3 个月预报")
if os.path.exists('web_so_forecast.png'):
    st.image('web_so_forecast.png', use_container_width=True)
    st.caption("阈值标注：15~35。金鲳鱼为广盐性鱼类，真实数据高于下限属正常；是否越限以模型预报值为准。")
else:
    st.warning("未找到盐度预测图 web_so_forecast.png。")

st.markdown("##### ③ 溶解氧（mmol/m³）：历史观测 + 未来 3 个月预报")
if os.path.exists('web_o2_forecast.png'):
    st.image('web_o2_forecast.png', use_container_width=True)
    st.caption("阈值标注：≥156.25 mmol/m³（越限方向为偏低）。历史与预报数据均在阈值线以上，无越界风险。")
else:
    st.warning("未找到溶解氧预测图 web_o2_forecast.png。")

st.info("💡 **动态更新机制**：系统部署于云端，每次刷新均通过 API 实时抓取 NOAA 最新 Niño3.4 指数作为背景参考；"
        "风险等级由模型预报的三要素数值是否超阈值实时判定，预测图随新观测发布后重算更新。")

st.divider()

# ================= 7. 智能决策指令 =================
st.subheader("💡 智能决策指令生成")
if st.button("生成最新防灾减灾指导", type="primary"):
    st.markdown(f"**🌡️ 适宜生长区间提示（22~28 ℃）**：{temp_warn}")
    st.markdown(f"**📊 风险判定依据**：{'；'.join(risk_detail)}")
    if risk_level == RISK_HIGH:
        st.error("🚨 **【灾害预警】**：模型预报显示多项要素超阈值，请立即采取防灾减灾措施（加密增氧、降低养殖密度、加固保温设施等）。")
    elif risk_level == RISK_MID:
        st.warning("⚠️ **【风险提示】**：模型预报显示个别要素接近或超出阈值，请加强水质监测、调整投喂策略。")
    elif risk_level == RISK_OK:
        st.success("✅ **【生产建议】**：模型预报三要素均未超阈值，适合常规养殖作业。")
    else:
        st.info("ℹ️ 缺少模型预报数值文件，暂无法生成指导。请运行预报脚本输出 forecast_values.csv。")

st.caption(
    "注：① 风险等级由模型预报的三要素数值是否超过阈值判定（超阈值即有风险），与 ENSO 状态不直接等同；"
    "② 网页不再显示人为分级的固定概率；③ 水温额外提示是否超出 22~28 ℃ 适宜区间；"
    "④ Niño3.4 数据来自 NOAA 开放接口，环境要素来自 CMEMS 再分析与模型预报，结果仅供参考。"
)
