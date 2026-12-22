from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from src.preprocessing import load_spare_parts, engineer_features, inventory_validation
from src.models import train_demand_model, train_stockout_model
from src.prioritization import build_priority
from src.recommendations import calculate_recommendations, REFERENCE_DATE
from src.vendor_logic import rank_vendors
from src.database import PlannerDatabase
from src.explainability import priority_explanation, reorder_explanation

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "data" / "spare_parts.csv"
VENDOR_PATH = BASE / "data" / "vendors.csv"

st.set_page_config(page_title="AeroSpare Planner", page_icon="✈", layout="wide")

st.markdown("""
<style>
:root { --navy:#101d2f; --blue:#2563eb; --amber:#f59e0b; --orange:#ea580c; --red:#dc2626; --green:#16a34a; }
.block-container {padding-top:1.2rem; padding-bottom:2rem; max-width:1450px;}
[data-testid="stSidebar"] {background:#101d2f;}
[data-testid="stSidebar"] * {color:#f8fafc;}
div[data-testid="stMetric"] {background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:14px 16px;box-shadow:0 1px 3px rgba(15,23,42,.06);}
section[data-testid="stHeader"] {background:transparent;}
.risk-critical {color:#dc2626;font-weight:700}.risk-high {color:#ea580c;font-weight:700}.risk-medium{color:#d97706;font-weight:700}.risk-low{color:#16a34a;font-weight:700}
.panel-title {font-size:1.05rem;font-weight:700;color:#172033;margin:.4rem 0 .8rem}
.subtle {color:#64748b;font-size:.86rem}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_data():
    raw = load_spare_parts(DATA_PATH)
    featured = engineer_features(raw)
    vendors = pd.read_csv(VENDOR_PATH)
    validation = inventory_validation(raw)
    return raw, featured, vendors, validation


@st.cache_resource(show_spinner=False)
def train_models(featured):
    demand_model, demand_metrics, demand_test = train_demand_model(featured)
    stockout_model, stockout_metrics, stockout_test = train_stockout_model(featured)
    return demand_model, demand_metrics, demand_test, stockout_model, stockout_metrics, stockout_test


raw, featured, vendors, validation = load_data()
db = PlannerDatabase(BASE / "data" / "planner.db")

if "trained" not in st.session_state:
    st.session_state.trained = False

with st.sidebar:
    st.markdown("## AERO / SPARE")
    st.caption("Maintenance & Inventory Intelligence")
    role = st.radio(
        "ROLE",
        ["Manager / Plant Head", "Maintenance Planner",
         "Stores / Inventory Manager", "Procurement / Purchase Officer"],
        label_visibility="collapsed",
    )
    st.divider()
    page_options = {
        "Manager / Plant Head": ["Overview", "Purchase Order History", "Data Explorer", "AI Model Performance"],
        "Maintenance Planner": ["Maintenance Planner", "Overview", "Data Explorer"],
        "Stores / Inventory Manager": ["Inventory Management", "Overview", "Purchase Order History", "Data Explorer"],
        "Procurement / Purchase Officer": ["Procurement & Vendors", "Purchase Order History", "Overview", "Data Explorer"],
    }
    page = st.radio("NAVIGATION", page_options[role])
    st.divider()
    train_clicked = st.button("Train Models", use_container_width=True)
    if train_clicked:
        st.session_state.trained = True

    st.markdown("**SYSTEM STATUS**")
    st.success("Data loaded")
    st.success("Preprocessing completed")
    st.success("Demand model trained" if st.session_state.trained else "Ready to train")
    st.success("Stockout model trained" if st.session_state.trained else "Ready to train")
    st.info("Simulation date: 14 Dec 2026")

if not st.session_state.trained:
    demand_model, demand_metrics, demand_test, stockout_model, stockout_metrics, stockout_test = train_models(featured)
    st.session_state.trained = True
else:
    demand_model, demand_metrics, demand_test, stockout_model, stockout_metrics, stockout_test = train_models(featured)

priority = build_priority(featured, demand_model, stockout_model)
recommendations = calculate_recommendations(priority, vendors)
orders = db.get_orders()


def kpi(label, value, delta=None, help_text=None):
    st.metric(label, value, delta, help=help_text)


def merge_order_status(recs):
    result = recs.copy()
    if orders.empty:
        result["status"] = result["status"]
        result["eta"] = pd.NaT
    else:
        lookup = orders[["part_id", "location_id", "po_id", "status", "expected_arrival"]].drop_duplicates(
            ["part_id", "location_id"], keep="first"
        )
        result = result.merge(lookup, on=["part_id", "location_id"], how="left", suffixes=("", "_db"))
        mask = result["status_db"].notna()
        result.loc[mask, "status"] = result.loc[mask, "status_db"]
        result["eta"] = result["expected_arrival"].where(mask)
    return result


recommendations = merge_order_status(recommendations)


def executive_overview():
    critical = int((recommendations["priority_category"] == "Critical").sum())
    high_assets = int((recommendations["stockout_probability"] >= 0.75).sum())
    shortages = int((recommendations["stockout_probability"] >= 0.50).sum())
    pending = int(orders[orders["status"] != "RECEIVED"].shape[0]) if not orders.empty else 0
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: kpi("Monitored combinations", len(recommendations))
    with c2: kpi("Critical spare parts", critical)
    with c3: kpi("High-risk assets", high_assets)
    with c4: kpi("Predicted shortages", shortages)
    with c5: kpi("Pending purchase orders", pending)

    st.markdown('<div class="panel-title">Executive Action Center</div>', unsafe_allow_html=True)
    left, right = st.columns([2, 1])
    with left:
        fig = px.histogram(recommendations, x="priority_category", category_orders={"priority_category": ["Low", "Medium", "High", "Critical"]},
                           color="priority_category",
                           color_discrete_map={"Low":"#16a34a","Medium":"#d97706","High":"#ea580c","Critical":"#dc2626"})
        fig.update_layout(height=280, margin=dict(l=10,r=10,t=30,b=10), showlegend=False, title="Inventory risk distribution")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        top = recommendations.head(5)
        st.markdown("**Top operational risks**")
        for _, r in top.iterrows():
            st.markdown(f"**{r['part_id']} · {r['location_id']}** — {r['priority_category']}  \n"
                        f"<span class='subtle'>Stockout {r['stockout_probability']:.1%} · Score {r['priority_score']:.1f}</span>",
                        unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        loc = recommendations.groupby("location_id").agg(
            avg_risk=("stockout_probability", "mean"),
            critical=("priority_category", lambda s: (s == "Critical").sum())
        ).reset_index()
        fig = px.bar(loc, x="location_id", y="avg_risk", color="avg_risk", color_continuous_scale=["#60a5fa","#f59e0b","#dc2626"],
                     title="Location-wise average stockout risk")
        fig.update_layout(height=300, yaxis_tickformat=".0%", margin=dict(l=10,r=10,t=40,b=10))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        recent = recommendations.head(10).copy()
        fig = px.bar(recent, x="priority_score", y="part_id", orientation="h",
                     color="priority_score", color_continuous_scale=["#60a5fa","#ea580c","#dc2626"],
                     title="Critical parts by priority")
        fig.update_layout(height=300, yaxis={"categoryorder":"total ascending"}, margin=dict(l=10,r=10,t=40,b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="panel-title">Recommended management actions</div>', unsafe_allow_html=True)
    actions = recommendations.head(5)[["part_id","location_id","priority_category","priority_score","status","shortage_date","recommended_vendor"]].copy()
    actions["shortage_date"] = actions["shortage_date"].dt.strftime("%Y-%m-%d")
    st.dataframe(actions, use_container_width=True, hide_index=True)


def maintenance_page():
    st.markdown("# Maintenance Planner")
    st.caption("Illustrative synthetic work queue — maintenance events are not present in the spare-parts source data.")
    locations = ["All"] + sorted(recommendations["location_id"].unique().tolist())
    priorities = ["All", "Critical", "High", "Medium", "Low"]
    c1, c2, c3 = st.columns(3)
    location = c1.selectbox("Location", locations)
    priority_filter = c2.selectbox("Priority", priorities)
    statuses = db.get_maintenance_statuses()
    status_filter = c3.selectbox("Maintenance status", ["All", "Planned", "Scheduled", "Under Review", "Deferred"])

    top = recommendations.head(30).copy()
    top["asset_id"] = "Asset-" + (top["ata_chapter"].astype(str).str.zfill(2) + "-" + top["location_id"].str.replace("Loc-", ""))
    top["urgency"] = top["priority_category"]
    top["maintenance_status"] = "Under Review"
    if location != "All":
        top = top[top["location_id"] == location]
    if priority_filter != "All":
        top = top[top["priority_category"] == priority_filter]
    if not statuses.empty:
        for _, s in statuses.iterrows():
            mask = (top["asset_id"] == s["asset_id"]) & (top["part_id"] == s["part_id"])
            top.loc[mask, "maintenance_status"] = s["status"]
    if status_filter != "All":
        top = top[top["maintenance_status"] == status_filter]

    st.markdown(f"### Priority work queue · {len(top)} activities")
    for _, r in top.head(15).iterrows():
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([2,1.5,1.5,2])
            c1.markdown(f"**{r['asset_id']}**  \n{r['part_id']} · {r['location_id']}")
            c2.markdown(f"**{r['priority_category']} urgency**  \nScore: {r['priority_score']:.1f}")
            c3.markdown(f"**Stock: {int(r['available_inventory'])}**  \nRisk: {r['stockout_probability']:.1%}")
            new_status = c4.selectbox("Status", ["Under Review","Planned","Scheduled","Deferred"],
                                      index=["Under Review","Planned","Scheduled","Deferred"].index(r["maintenance_status"]),
                                      key=f"status-{r['asset_id']}-{r['part_id']}")
            if new_status != r["maintenance_status"]:
                db.set_maintenance_status(r["asset_id"], r["part_id"], r["location_id"], new_status)
                st.rerun()
            with st.expander("Why is this maintenance activity prioritized?"):
                st.write(priority_explanation(r))
                stock_action = "Expedite spare part" if r["stockout_probability"] >= 0.5 else "Plan preventive maintenance"
                st.write(f"**Evidence:** forecast {r['forecast_demand']:.1f}, lead time {int(r['lead_time_days'])} days.")
                st.write(f"**Recommended action:** {stock_action}.")


def inventory_page():
    st.markdown("# Inventory Management")
    c1, c2 = st.columns([1,1])
    location = c1.selectbox("Location", ["All"] + sorted(recommendations["location_id"].unique().tolist()))
    part_class = c2.selectbox("Part class", ["All"] + sorted(recommendations["part_class"].unique().tolist()))
    table = recommendations.copy()
    if location != "All": table = table[table["location_id"] == location]
    if part_class != "All": table = table[table["part_class"] == part_class]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Replenishment alerts", int((table["status"] == "REORDER REQUIRED").sum()))
    c2.metric("On order", int((table["status"] == "ON ORDER").sum()))
    c3.metric("Average forecast", f"{table['forecast_demand'].mean():.1f}")
    c4.metric("Low stock combinations", int((table["available_inventory"] < table["forecast_demand"]).sum()))

    table["Risk"] = table["risk_level"].astype(str)
    table["Suggested Reorder Quantity"] = table["reorder_quantity"]
    table["Forecast Demand"] = table["forecast_demand"].round(1)
    table["Available Stock"] = table["available_inventory"].round(0).astype(int)
    table["ETA"] = table["eta"].fillna("")
    display = table[["part_id","location_id","part_class","Available Stock","Forecast Demand",
                     "Risk","Suggested Reorder Quantity","status","ETA"]].rename(
        columns={"part_id":"Part ID","location_id":"Location","part_class":"Part Class","status":"Status"}
    )
    st.dataframe(display, use_container_width=True, hide_index=True, height=520)
    selected = st.selectbox("Explain reorder quantity", display["Part ID"].drop_duplicates().tolist())
    row = table[table["part_id"] == selected].iloc[0]
    st.info(reorder_explanation(row))


def procurement_page():
    st.markdown("# Procurement & Vendors")
    st.caption("Mock procurement only. No real purchase order or payment is created.")
    candidates = recommendations[
        (recommendations["status"] != "ON ORDER") &
        (recommendations["reorder_quantity"] > 0)
    ].sort_values("priority_score", ascending=False)
    if candidates.empty:
        st.success("No outstanding replenishment recommendation is available.")
        return
    ids = candidates["part_id"].tolist()
    selected_id = st.selectbox("Part ID", ids)
    row = candidates[candidates["part_id"] == selected_id].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current stock", int(row["available_inventory"]))
    c2.metric("Forecast demand", f"{row['forecast_demand']:.1f}")
    c3.metric("Stockout probability", f"{row['stockout_probability']:.1%}")
    c4.metric("Priority score", f"{row['priority_score']:.1f}")

    left, right = st.columns([1.05, 1])
    with left:
        st.markdown('<div class="panel-title">Replenishment requirement</div>', unsafe_allow_html=True)
        st.write(f"**Part:** {row['part_id']} · **Location:** {row['location_id']}")
        st.write(f"**Expected shortage:** {row['shortage_date'].strftime('%Y-%m-%d')}")
        st.write(f"**Recommended order date:** {row['recommended_order_date'].strftime('%Y-%m-%d')}")
        st.write(f"**Suggested quantity:** {int(row['reorder_quantity'])}")
        if row["recommended_order_date"] < pd.Timestamp.now().normalize():
            st.warning("The recommended order date has passed. Immediate review or expedited procurement is suggested.")
        st.info(reorder_explanation(row))
    with right:
        region = {"Loc-1":"Western","Loc-2":"Eastern","Loc-3":"Central"}[row["location_id"]]
        ranked = rank_vendors(vendors, region, row["part_class"])
        ranked["Rank"] = np.arange(1, len(ranked)+1)
        ranked_display = ranked[["Rank","vendor_name","reliability_pct","on_time_pct","avg_lead_time_days","cost_index","regional_fit","vendor_score"]].rename(
            columns={"vendor_name":"Vendor","reliability_pct":"Reliability %","on_time_pct":"On-time %",
                     "avg_lead_time_days":"Lead days","cost_index":"Cost index","regional_fit":"Regional fit","vendor_score":"Score"}
        )
        st.markdown('<div class="panel-title">Regional vendor comparison</div>', unsafe_allow_html=True)
        st.dataframe(ranked_display, use_container_width=True, hide_index=True)

    vendor_choice = st.selectbox("Selected vendor", ranked["vendor_name"].tolist())
    vendor_row = ranked[ranked["vendor_name"] == vendor_choice].iloc[0]
    confirm = st.checkbox("I confirm this is a simulated approval; no real PO or payment will be created.")
    if st.button("APPROVE MOCK REORDER", type="primary", disabled=not confirm):
        order_date = max(pd.Timestamp.now().normalize(), row["recommended_order_date"])
        expected_arrival = order_date + pd.Timedelta(days=int(vendor_row["avg_lead_time_days"]))
        result = db.approve_reorder(
            row["part_id"], row["location_id"], vendor_row["vendor_id"], vendor_row["vendor_name"],
            int(row["reorder_quantity"]), order_date.strftime("%Y-%m-%d"),
            expected_arrival.strftime("%Y-%m-%d"),
        )
        if result["duplicate"]:
            st.warning(f"This part already has active PO {result['po_id']}. Duplicate prevented.")
        else:
            st.success(f"{result['po_id']} approved — ON ORDER")
        st.write(f"Vendor: **{vendor_row['vendor_name']}**")
        st.write(f"Quantity: **{int(row['reorder_quantity'])}**")
        st.write(f"ETA: **{result['expected_arrival']}**")
        st.rerun()


def order_history_page():
    st.markdown("# Purchase Order History")
    st.caption("Persisted in local SQLite. This is a mock procurement workflow.")
    current = db.get_orders()
    if current.empty:
        st.info("No purchase orders have been approved.")
    else:
        st.dataframe(current, use_container_width=True, hide_index=True)
        po_ids = current["po_id"].tolist()
        po_id = st.selectbox("Select purchase order", po_ids)
        status = st.selectbox("Update status", ["APPROVED","ON ORDER","RECEIVED"],
                              index=1)
        if st.button("Update order status"):
            db.update_order_status(po_id, status)
            st.rerun()
    st.markdown("### Audit trail")
    audit = db.get_audit_log()
    if audit.empty:
        st.caption("No recorded actions.")
    else:
        st.dataframe(audit, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### Reset demonstration")
    confirm_reset = st.checkbox("Confirm reset of purchase orders, maintenance statuses, and audit trail.")
    if st.button("Reset Demo Data", disabled=not confirm_reset):
        db.reset_demo()
        st.success("Demonstration data reset.")
        st.rerun()


def model_performance_page():
    st.markdown("# AI Model Performance")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="panel-title">Demand forecasting — RandomForestRegressor</div>', unsafe_allow_html=True)
        st.write("Chronological split: 2018–2022 training, 2023 testing.")
        st.dataframe(pd.DataFrame([demand_metrics]).T.rename(columns={0:"Value"}), use_container_width=True)
        sample = demand_test.sort_values("period_start_date").head(500)
        fig = px.scatter(sample, x="demand_next_month", y="forecast", labels={"demand_next_month":"Actual","forecast":"Predicted"},
                         title="Actual vs. predicted monthly demand")
        fig.add_trace(go.Scatter(x=[0,sample["demand_next_month"].max()], y=[0,sample["demand_next_month"].max()],
                                 mode="lines", name="Ideal"))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.markdown('<div class="panel-title">Stockout classifier — RandomForestClassifier</div>', unsafe_allow_html=True)
        st.write("Risk thresholds: Low <25%, Medium 25–49.9%, High 50–74.9%, Critical ≥75%.")
        metrics_display = {k:v for k,v in stockout_metrics.items() if k != "Confusion Matrix"}
        st.dataframe(pd.DataFrame([metrics_display]).T.rename(columns={0:"Value"}), use_container_width=True)
        cm = np.array(stockout_metrics["Confusion Matrix"])
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                        labels={"x":"Predicted","y":"Actual"}, title="Confusion matrix")
        st.plotly_chart(fig, use_container_width=True)


def data_explorer_page():
    st.markdown("# Data Explorer")
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Records", f"{raw.shape[0]:,}")
    c2.metric("Spare parts", raw["part_id"].nunique())
    c3.metric("Locations", raw["location_id"].nunique())
    c4.metric(f"From", raw["period_start_date"].min().strftime("%b %Y"))
    c5.metric("To", raw["period_start_date"].max().strftime("%b %Y"))
    c1,c2 = st.columns(2)
    c1.write("**Missing values**")
    c1.dataframe(raw.isna().sum().rename("count").to_frame(), use_container_width=True)
    c2.write("**Duplicate keys**")
    c2.metric("Duplicate records", int(raw.duplicated(["part_id","location_id","period_start_date"]).sum()))
    st.markdown("**Inventory validation limitation**")
    st.warning("Closing inventory = opening inventory + received quantity - issued quantity. The source has no received-quantity column, so receipts cannot be validated precisely. A demand/issue proxy residual is shown below.")
    st.dataframe(validation.head(500), use_container_width=True, height=350)
    st.markdown("**Data types**")
    st.dataframe(raw.dtypes.rename("dtype").to_frame(), use_container_width=True)


if page == "Overview":
    st.markdown("# Plant Operations Overview")
    executive_overview()
elif page == "Maintenance Planner":
    maintenance_page()
elif page == "Inventory Management":
    st.markdown("# Inventory Management")
    inventory_page()
elif page == "Procurement & Vendors":
    procurement_page()
elif page == "AI Model Performance":
    model_performance_page()
elif page == "Data Explorer":
    data_explorer_page()
elif page == "Purchase Order History":
    order_history_page()
