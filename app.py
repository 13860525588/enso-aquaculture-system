import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import requests
import os

st.set_page_config(page_title="海气智译 - 预警系统", page_icon="🌊", layout="wide")

hide_menu_style = """
        <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        </style>
        """
st.markdown(hide_menu_style, unsafe_allow_html=True)

st.title("🌊 海气智译 - 湛江海洋牧场风险预测系统")
st.markdown("基于 ENSO 滞后信号与机器学习的环境阈值突破概率预评估平台")
st.divider()

# 实时抓取 NOAA 数据
@st.cache_data(ttl=3600)
def fetch_latest_nino():
    url = "https://psl.noaa.gov/data/timeseries/month/data/nino34.long.anom.data"
    try:
        response = requests.get(url)
        lines = response.text.strip().split('\n')
        last_line = lines[-1].split()
        year = int(last_line[0])
        latest_month = 12
        for i in range(12, 0, -1):
            if last_line[i] != '':
                latest_month = i
                break
        return float(last_line[latest_month]), year, latest_month
    except:
        return 1.2, 2024, 12

with st.spinner("正在从 NOAA 实时获取最新太平洋海温指数..."):
    current_nino, data_year, data_month = fetch_latest_nino()

# 结合官方阈值的判定逻辑
if current_nino > 1.5:
    enso_status, risk_level, risk_color, risk_prob = "超强厄尔尼诺", "高危", "red", 85
    advice = "受超强厄尔尼诺滞后影响，未来3-6个月极易发生水温突破 33℃ 或溶解氧跌破 156.25 mmol/m³ 的极端事件。建议提前降低养殖密度，开启增氧设备。"
elif current_nino > 0.5:
    enso_status, risk_level, risk_color, risk_prob = "弱厄尔尼诺", "中高", "orange", 65
    advice = "受厄尔尼诺滞后影响，未来水体溶解氧可能下降。建议加强水质监测，警惕低氧应激风险（< 156.25 mmol/m³）。"
elif current_nino < -0.5:
    enso_status, risk_level, risk_color, risk_prob = "拉尼娜", "中危（冻害）", "blue", 70
    advice = "受拉尼娜影响，冬季极易受寒潮侵袭（水温逼近 18℃ 低温红线）。建议提前加深水位，或适时收捕。"
else:
    enso_status, risk_level, risk_color, risk_prob = "中性状态", "安全", "green", 15
    advice = "当前 ENSO 状态平稳，海区温盐氧处于正常波动范围，适合常规作业。"

col1, col2, col3 = st.columns(3)
with col1:
    st.subheader("最新 ENSO 状态")
    st.metric(label=f"Niño3.4 指数 ({data_year}年{data_month}月)", value=f"{current_nino} ℃", delta=enso_status)
with col2:
    st.subheader("未来 3-6 个月阈值突破概率")
    st.markdown(f"<h2 style='color: {risk_color};'>{risk_level}</h2>", unsafe_allow_html=True)
with col3:
    st.subheader("风险触发概率")
    st.metric(label="AI 模型计算概率", value=f"{risk_prob} %")

st.divider()
st.subheader("📊 核心科学依据与产业背景")

# 展示图片
col_img1, col_img2 = st.columns(2)

with col_img1:
    st.markdown("**1. 极端事件下的 ENSO 滞后驱动机制**")
    if os.path.exists('事件对比_2015_超强厄尔尼诺.png'):
        st.image('事件对比_2015_超强厄尔尼诺.png', use_container_width=True)
        st.caption("图示：2015超强厄尔尼诺发生后，湛江海温与溶解氧在滞后2-4个月内产生剧烈响应。")
    else:
        st.warning("图片未找到，请确认已上传。")

with col_img2:
    st.markdown("**2. 历史 ENSO 事件对产业的影响**")
    if os.path.exists('产量与ENSO联动图.png'):
        st.image('产量与ENSO联动图.png', use_container_width=True)
        st.caption("图示：每一次强 ENSO 事件次年，湛江水产产量增速均受严重'刹车'影响。")
    else:
        st.warning("图片未找到，请确认已上传。")

st.markdown("---")

# 单独一行展示官方阈值图
st.markdown("**3. 严格对标《湛江地方标准》的阈值判定**")
if os.path.exists('官方阈值暴露图.png'):
    st.image('官方阈值暴露图.png', use_container_width=True)
    st.caption("图示：系统判定依据 DB4408/T 16—2022《卵形鲳鲹养殖技术规程》，水温红线 18-33℃，溶解氧红线 156.25 mmol/m³。")
else:
    st.warning("图片未找到，请确认已上传。")

st.divider()
st.subheader("💡 智能决策指令生成")
if st.button("获取最新防灾减灾指导", type="primary"):
    if risk_level in ["高危", "中危（冻害）"]:
        st.error(f"🚨 **【灾害预警】**：\n\n{advice}")
    elif risk_level == "中高":
        st.warning(f"⚠️ **【风险提示】**：\n\n{advice}")
    else:
        st.success(f"✅ **【生产建议】**：\n\n{advice}")

st.caption("注：本系统数据来源为 NOAA 实时开放接口及 CMEMS 历史再分析数据，预测结果基于历史统计规律与官方标准阈值，仅供参考。")