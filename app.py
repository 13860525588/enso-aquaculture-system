import streamlit as st
import pandas as pd
import numpy as np
import requests
import os
from datetime import datetime

# ================= 1. 页面基础设置 =================
st.set_page_config(page_title="海气智译 - 环境风险预测", page_icon="🌊", layout="wide")

hide_menu_style = """
        <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        </style>
        """
st.markdown(hide_menu_style, unsafe_allow_html=True)

st.title("🌊 海气智译 - 湛江海洋牧场环境风险预测系统")
st.markdown("融合 ENSO 滞后信息的养殖环境阈值突破概率预评估平台")
st.divider()

# ================= 2. ENSO 判定规则（老师要求：程序内写明条件与阈值，自行判定和显示） =================
with st.expander("📋 ENSO 事件判定规则（程序自动判定，点击查看）", expanded=False):
    st.markdown("""
    | 判定项 | 条件 / 阈值 |
    |---|---|
    | **厄尔尼诺事件** | Niño3.4 指数**连续 5 个月 ≥ +0.5 ℃**。首次单月超出 ±0.5 ℃ **不算事件爆发**。 |
    | **拉尼娜事件** | Niño3.4 指数**连续 5 个月 ≤ −0.5 ℃**。首次单月超出 ±0.5 ℃ **不算事件爆发**。 |
    | **中性状态** | 未满足上述任一连续 5 个月条件。 |
    | **事件强弱** | 按事件**峰值绝对值**分级：0.5–0.9 弱；1.0–1.4 中等；1.5–1.9 强；≥ 2.0 超强。 |
    | **数据说明** | 指数取自 NOAA PSL 月度 Niño3.4；缺测月标记为 −99.99，不参与判定。判定逐月滚动，换一次事件也能正常显示。 |
    """)

# ================= 3. 严格的 ENSO 数据抓取与判定逻辑 =================
@st.cache_data(ttl=3600)
def fetch_nino_data():
    url = "https://psl.noaa.gov/data/timeseries/month/data/nino34.long.anom.data"
    current_year = datetime.now().year

    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        lines = response.text.strip().split('\n')

        valid_data = []
        # 提取所有合法的历史数据，存入列表
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0].isdigit():
                year = int(parts[0])
                # 过滤未来年份和异常年份
                if 1980 <= year <= current_year:
                    for month_idx in range(1, len(parts)):
                        try:
                            val = float(parts[month_idx])
                            # 过滤缺测标记（如 -99.99）
                            if -10.0 < val < 10.0:
                                valid_data.append({'Year': year, 'Month': month_idx, 'Nino': val})
                        except ValueError:
                            continue

        df = pd.DataFrame(valid_data)
        # NOAA 历史序列本身逐月连续，缺测只在末尾；过滤后 tail(5) 即最近连续 5 个有效月
        recent_5 = df.tail(5).reset_index(drop=True)
        latest = df.iloc[-1]
        return recent_5, float(latest['Nino']), int(latest['Year']), int(latest['Month'])

    except Exception:
        return None, None, None, None

with st.spinner("正在判定最新 ENSO 事件状态..."):
    recent_5_df, current_nino, data_year, data_month = fetch_nino_data()

if recent_5_df is None or len(recent_5_df) < 5:
    st.error("⚠️ 无法获取足够连续月份的 NOAA 数据，无法判定事件状态。请检查网络或稍后重试。")
    st.stop()

# 🚨 核心判定逻辑：连续 5 个月 >= +0.5 或 <= -0.5（首次单月超出不算爆发）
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

# ================= 4. 风险映射（概率保留：按 ENSO 状态分级给定，非统计越限概率） =================
if "强厄尔尼诺" in enso_status:
    risk_level, risk_color, risk_prob = "高危 (高温缺氧)", "red", 85
    temp_warn = "⚠️ 厄尔尼诺背景下，未来 1–3 个月水温易**高于 22~28 ℃ 适宜生长区间**，出现“水温偏高”应激，建议加密水温监测。"
    advice = "受厄尔尼诺滞后影响，未来1-3个月极易发生水温突破 33℃ 或溶解氧跌破致死线。建议提前降低养殖密度，全天候开启增氧设备，并密切关注水温变化。"
elif "厄尔尼诺" in enso_status:
    risk_level, risk_color, risk_prob = "中高 (低氧应激)", "orange", 65
    temp_warn = "⚠️ 水温有高于 22~28 ℃ 适宜生长区间的倾向，注意“水温偏高”带来的摄食与耗氧变化。"
    advice = "受厄尔尼诺滞后影响，未来1-3个月水体溶解氧可能下降。建议加强水质监测，减少夜间投喂量，提前备好增氧剂。"
elif "强拉尼娜" in enso_status:
    risk_level, risk_color, risk_prob = "高危 (寒潮冻害)", "red", 80
    temp_warn = "⚠️ 拉尼娜背景下，未来 1–3 个月水温易**低于 22~28 ℃ 适宜生长区间**，出现“水温偏低”冻害风险。"
    advice = "受拉尼娜影响，未来1-3个月极易受寒潮侵袭（水温逼近 18℃ 警戒线）。建议提前加深水位，搭建防风保温棚，或达到上市规格的鱼适时收捕。"
elif "拉尼娜" in enso_status:
    risk_level, risk_color, risk_prob = "中危 (降温预警)", "blue", 60
    temp_warn = "⚠️ 水温有低于 22~28 ℃ 适宜生长区间的倾向，注意“水温偏低”应激。"
    advice = "受拉尼娜影响，预计未来气温偏低。建议提前检查保温设施，适当调整投喂策略，增强鱼体免疫力。"
else:
    risk_level, risk_color, risk_prob = "安全", "green", 15
    temp_warn = "✅ 水温多数时段处于 22~28 ℃ 适宜生长区间，暂无明显偏高/偏低警示。"
    advice = "当前海区气候状态平稳，未来1-3个月温盐氧处于正常波动范围，适合常规养殖作业。"

# ================= 5. 页面顶部指标大屏 =================
col1, col2, col3 = st.columns(3)
with col1:
    st.subheader("最新 ENSO 状态")
    st.metric(label=f"Niño3.4 指数 ({data_year}年{data_month}月)", value=f"{current_nino:.2f} ℃", delta=enso_status)
    if is_elnino:
        st.caption("判定依据：近 5 个月 Niño3.4 均 ≥ +0.5 ℃")
    elif is_lanina:
        st.caption("判定依据：近 5 个月 Niño3.4 均 ≤ −0.5 ℃")
    else:
        st.caption("判定依据：近 5 个月未连续超出 ±0.5 ℃，为中性")
with col2:
    st.subheader("未来 1-3 个月风险等级")
    st.markdown(f"<h2 style='color: {risk_color};'>{risk_level}</h2>", unsafe_allow_html=True)
with col3:
    st.subheader("未来 1-3 个月阈值突破概率")
    st.metric(label="按 ENSO 状态分级（非统计越限概率）", value=f"{risk_prob} %")

st.divider()

# ================= 6. 三要素历史—未来 3 个月连续预报（老师要求：各一张图，对应上方风险提示） =================
st.subheader("📈 三要素历史观测与未来 3 个月连续预报")
st.markdown("""
**图例说明**：
* 🟢 **绿线**：模型学习的历史训练集；🔴 **红线**：用于检验模型的真实测试集；🔵 **蓝虚线**：测试集滚动回测；🟠 **橙点划线**：从最新月份顺滑延伸的**未来 1–3 个月预报**。
* 🌡️ **海温图**：黑色虚线为 **18~33 ℃ 越限阈值**；浅色带为 **22~28 ℃ 适宜生长区间**，预测超出区间时提示"水温偏高/低"。
* 🧂 **盐度图**：阈值 **15~35**（广盐性鱼类，真实数据常高于下限属正常）；因纵轴自适应后阈值超出显示范围，**仅作文字标注、不在图内画线**，预测点跑到阈值外即越限。
* 💧 **溶解氧图**：阈值 **≥156.25 mmol/m³**；同样**仅标注不画线**，预测点跑到阈值外即越限。
* 三张图的变化趋势与上方"风险等级/概率"提示一一对应。
""")

st.markdown("##### ① 水温（℃）：历史观测 + 未来 3 个月预报")
if os.path.exists('web_thetao_forecast.png'):
    st.image('web_thetao_forecast.png', use_container_width=True)
    st.caption(f"对应风险：**{risk_level}**｜{temp_warn}")
else:
    st.warning("未找到海温预测图 web_thetao_forecast.png。")

st.markdown("##### ② 盐度（psu）：历史观测 + 未来 3 个月预报")
if os.path.exists('web_so_forecast.png'):
    st.image('web_so_forecast.png', use_container_width=True)
    st.caption("阈值标注：15~35。金鲳鱼为广盐性鱼类，真实数据高于下限属正常；预测点超出上下限即对应上方风险等级。")
else:
    st.warning("未找到盐度预测图 web_so_forecast.png。")

st.markdown("##### ③ 溶解氧（mmol/m³）：历史观测 + 未来 3 个月预报")
if os.path.exists('web_o2_forecast.png'):
    st.image('web_o2_forecast.png', use_container_width=True)
    st.caption("阈值标注：≥156.25 mmol/m³（越限方向为偏低）。预测点跌破阈值即对应上方风险等级。")
else:
    st.warning("未找到溶解氧预测图 web_o2_forecast.png。")

# ================= 6.5 两次 ENSO 事件个例滞后相关（老师要求补充） =================
# 说明：全时段序列相关虽显著但 r 值偏小（海温峰值仅 +0.309），
#       补充 1997/98 厄尔尼诺、2010/11 拉尼娜两次强事件的个例结果，
#       事件期相关更强、更有说服力。图片由本地真实 nc 数据计算生成（见生成脚本）。
st.subheader("🔬 两次 ENSO 事件个例：滞后相关分析")
st.caption("全时段序列相关虽显著但系数偏小（海温峰值仅 +0.309）；下面给出 1997/98 厄尔尼诺与 2010/11 拉尼娜"
           "两次强事件的个例滞后相关（滞后 0—6 月，0—10m 垂向平均）。海温列（红框）在滞后 2—3 月相关系数升至 0.8 以上，"
           "盐度、溶解氧亦呈现清晰的滞后响应，说明强事件年份 ENSO 的前置指示作用更突出。"
           "数据来自 NOAA Niño3.4 与 CMEMS 再分析，真实计算，无模拟。")
_event_img = '两次ENSO事件_滞后相关对比图.png'
if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), _event_img)):
    st.image(_event_img, use_container_width=True)
else:
    st.info("事件个例对比图尚未部署。请在本地运行《两次ENSO事件滞后相关对比图_生成脚本.py》，"
            "将生成的 PNG 放入本目录后刷新即可显示。")

st.info("💡 **动态更新机制**：系统部署于云端，每次刷新均通过 API 实时抓取 NOAA 最新 Niño3.4 指数，自动滚动判定事件并延伸时间轴；预测图随新观测发布后重算更新。")

st.divider()

# ================= 7. 智能决策指令 =================
st.subheader("💡 智能决策指令生成")
if st.button("生成最新防灾减灾指导", type="primary"):
    st.markdown(f"**🌡️ 适宜生长区间提示（22~28 ℃）**：{temp_warn}")
    if "高危" in risk_level:
        st.error(f"🚨 **【灾害预警】**：\n\n{advice}")
    elif "中高" in risk_level or "中危" in risk_level:
        st.warning(f"⚠️ **【风险提示】**：\n\n{advice}")
    else:
        st.success(f"✅ **【生产建议】**：\n\n{advice}")

st.caption("注：ENSO 事件严格按连续 5 个月 Niño3.4 ≥ +0.5 ℃ / ≤ −0.5 ℃ 判定，首次单月超出不计；强弱按峰值分级。风险概率按 ENSO 状态分级给定，非统计越限概率。数据来源于 NOAA 实时开放接口及 CMEMS 历史再分析数据，预测结果基于历史统计规律与官方标准阈值，仅供参考。")
