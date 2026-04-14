import math
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(page_title="GPR Reinforcement Layout Builder", layout="wide")


# =========================
# File parsing
# =========================
def decode_text(file_bytes: bytes) -> str:
    for enc in ["utf-16", "utf-8-sig", "utf-8", "cp1252", "latin1"]:
        try:
            return file_bytes.decode(enc)
        except Exception:
            continue
    raise ValueError("Unable to decode file. Expected UTF-16 / UTF-8 / CP1252 style export.")


def parse_gpr_export_from_bytes(file_bytes: bytes, file_name: str):
    text = decode_text(file_bytes)
    lines = text.splitlines()

    scan_distance_m = None
    for i, line in enumerate(lines):
        if line.strip().upper() == "SCAN DISTANCE [M]":
            if i + 1 < len(lines):
                tokens = lines[i + 1].split("\t")
                for tok in reversed(tokens):
                    tok = tok.strip()
                    try:
                        scan_distance_m = float(tok)
                        break
                    except Exception:
                        pass
            break

    if scan_distance_m is None:
        raise ValueError(f"SCAN DISTANCE not found in {file_name}")

    obj_start = None
    for i, line in enumerate(lines):
        if line.strip().upper() == "OBJECTS":
            obj_start = i
            break

    if obj_start is None:
        raise ValueError(f"OBJECTS block not found in {file_name}")

    headers = [h.strip() for h in lines[obj_start + 1].split("\t")]
    rows = []

    for line in lines[obj_start + 2:]:
        if not line.strip():
            if rows:
                break
            continue
        if line.strip().upper() == "MARKERS":
            break

        parts = [p.strip() for p in line.split("\t")]
        if len(parts) < len(headers):
            parts += [""] * (len(headers) - len(parts))
        rows.append(parts[:len(headers)])

    df = pd.DataFrame(rows, columns=headers)

    def to_num(v):
        try:
            return float(str(v).strip())
        except Exception:
            return np.nan

    out = pd.DataFrame({
        "position_m": df["Distance X [m]"].map(to_num),
        "cover_mm": df["Calculated Depth [mm]"].map(to_num),
        "tag_type": df["Tag Type"].astype(str).str.strip() if "Tag Type" in df.columns else "",
    }).dropna(subset=["position_m", "cover_mm"]).copy()

    out = out.sort_values("position_m").reset_index(drop=True)
    out["spacing_mm"] = out["position_m"].diff() * 1000.0
    return out, scan_distance_m


# =========================
# Display depth transform
# =========================
def build_cover_transform(depth_mm: float, band_top_cover: float, band_bottom_cover: float, band_factor: float):
    def magnify_cover(c_from_top_mm: float) -> float:
        d = float(c_from_top_mm)
        if d <= band_top_cover:
            d_disp = d
        elif d <= band_bottom_cover:
            d_disp = band_top_cover + (d - band_top_cover) * band_factor
        else:
            d_disp = band_top_cover + (band_bottom_cover - band_top_cover) * band_factor + (d - band_bottom_cover)
        return d_disp

    display_band_bottom = band_top_cover + (band_bottom_cover - band_top_cover) * band_factor
    display_depth_mm = max(depth_mm, display_band_bottom + max(0, depth_mm - band_bottom_cover))
    display_depth_m = display_depth_mm / 1000.0

    def top_cover_to_display_z(top_cover_mm: float) -> float:
        d_disp = magnify_cover(top_cover_mm)
        return (depth_mm - d_disp) / 1000.0

    return top_cover_to_display_z, display_depth_m


# =========================
# Cylinder helpers
# =========================
def cylinder_x(y0, z0, x_start, x_end, r=0.01, n_theta=28):
    theta = np.linspace(0, 2 * np.pi, n_theta)
    X = np.array([[x_start] * n_theta, [x_end] * n_theta], dtype=float)
    Y = np.array([y0 + r * np.cos(theta), y0 + r * np.cos(theta)], dtype=float)
    Z = np.array([z0 + r * np.sin(theta), z0 + r * np.sin(theta)], dtype=float)
    return X, Y, Z


def cylinder_y(x0, z0, y_start, y_end, r=0.01, n_theta=28):
    theta = np.linspace(0, 2 * np.pi, n_theta)
    X = np.array([x0 + r * np.cos(theta), x0 + r * np.cos(theta)], dtype=float)
    Y = np.array([[y_start] * n_theta, [y_end] * n_theta], dtype=float)
    Z = np.array([z0 + r * np.sin(theta), z0 + r * np.sin(theta)], dtype=float)
    return X, Y, Z


# =========================
# Plotting
# =========================
def build_location_figure(
    location_id: str,
    ew_bars: pd.DataFrame,
    ns_bars: pd.DataFrame,
    x_len_m: float,
    y_len_m: float,
    depth_mm: float,
    band_top_cover: float,
    band_bottom_cover: float,
    band_factor: float,
    block_opacity: float,
    bar_radius_m: float,
    color_ew: str,
    color_ns: str,
):
    top_cover_to_display_z, display_depth_m = build_cover_transform(
        depth_mm, band_top_cover, band_bottom_cover, band_factor
    )

    fig = go.Figure()

    verts = np.array([
        [0, 0, 0],
        [x_len_m, 0, 0],
        [x_len_m, y_len_m, 0],
        [0, y_len_m, 0],
        [0, 0, display_depth_m],
        [x_len_m, 0, display_depth_m],
        [x_len_m, y_len_m, display_depth_m],
        [0, y_len_m, display_depth_m],
    ], dtype=float)

    i = [0, 0, 0, 1, 2, 4, 4, 5, 6, 0, 1, 2]
    j = [1, 2, 4, 2, 3, 5, 6, 6, 7, 4, 5, 6]
    k = [2, 3, 5, 5, 7, 6, 7, 1, 2, 5, 6, 7]

    fig.add_trace(go.Mesh3d(
        x=verts[:, 0],
        y=verts[:, 1],
        z=verts[:, 2],
        i=i,
        j=j,
        k=k,
        color="lightgrey",
        opacity=block_opacity,
        flatshading=True,
        showscale=False,
        name="Concrete block",
        hoverinfo="skip"
    ))

    edge_pairs = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for a, b in edge_pairs:
        fig.add_trace(go.Scatter3d(
            x=[verts[a, 0], verts[b, 0]],
            y=[verts[a, 1], verts[b, 1]],
            z=[verts[a, 2], verts[b, 2]],
            mode="lines",
            line=dict(color="rgba(100,100,100,0.35)", width=4),
            hoverinfo="skip",
            showlegend=False
        ))

    # E-W bars
    for _, row in ew_bars.iterrows():
        y = float(row["position_m"])
        z = top_cover_to_display_z(float(row["top_cover_mm"]))
        X, Y, Z = cylinder_x(y, z, 0, x_len_m, r=bar_radius_m, n_theta=28)

        hover = (
            f"{row['bar_id']}<br>"
            f"E-W bar<br>"
            f"Position = {y:.3f} m<br>"
            f"Input cover = {row['cover_mm']:.1f} mm<br>"
            f"Scan face = {row['scan_face']}<br>"
            f"Top cover used = {row['top_cover_mm']:.1f} mm<br>"
            f"Source = {row.get('source_scan', '')}<br>"
            f"Line offset = {row.get('line_offset_m', np.nan)}<br>"
            f"Comment = {row.get('comment', '')}"
        )

        fig.add_trace(go.Surface(
            x=X, y=Y, z=Z,
            showscale=False,
            opacity=1.0,
            colorscale=[[0, color_ew], [1, color_ew]],
            hovertemplate=hover + "<extra></extra>",
            showlegend=False
        ))

    fig.add_trace(go.Scatter3d(
        x=[None], y=[None], z=[None],
        mode="lines",
        line=dict(color=color_ew, width=10),
        name=f"E-W bars ({len(ew_bars)})",
        showlegend=True
    ))

    # N-S bars
    for _, row in ns_bars.iterrows():
        x = float(row["position_m"])
        z = top_cover_to_display_z(float(row["top_cover_mm"]))
        X, Y, Z = cylinder_y(x, z, 0, y_len_m, r=bar_radius_m, n_theta=28)

        hover = (
            f"{row['bar_id']}<br>"
            f"N-S bar<br>"
            f"Position = {x:.3f} m<br>"
            f"Input cover = {row['cover_mm']:.1f} mm<br>"
            f"Scan face = {row['scan_face']}<br>"
            f"Top cover used = {row['top_cover_mm']:.1f} mm<br>"
            f"Source = {row.get('source_scan', '')}<br>"
            f"Line offset = {row.get('line_offset_m', np.nan)}<br>"
            f"Comment = {row.get('comment', '')}"
        )

        fig.add_trace(go.Surface(
            x=X, y=Y, z=Z,
            showscale=False,
            opacity=1.0,
            colorscale=[[0, color_ns], [1, color_ns]],
            hovertemplate=hover + "<extra></extra>",
            showlegend=False
        ))

    fig.add_trace(go.Scatter3d(
        x=[None], y=[None], z=[None],
        mode="lines",
        line=dict(color=color_ns, width=10),
        name=f"N-S bars ({len(ns_bars)})",
        showlegend=True
    ))

    camera_iso = dict(eye=dict(x=1.55, y=-1.65, z=0.95))
    camera_top = dict(eye=dict(x=0.01, y=0.01, z=2.7))
    camera_side_x = dict(eye=dict(x=0.01, y=-2.5, z=0.35))
    camera_side_y = dict(eye=dict(x=2.5, y=0.01, z=0.35))

    fig.update_layout(
        title=f"{location_id} – 3D Reinforcement Layout",
        margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor="white",
        legend=dict(x=0.02, y=0.98),
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode="manual",
            aspectratio=dict(x=x_len_m, y=y_len_m, z=display_depth_m),
            camera=camera_iso,
            bgcolor="white",
        ),
        updatemenus=[dict(
            type="buttons",
            direction="right",
            x=0.02, y=1.08,
            buttons=[
                dict(label="Iso", method="relayout", args=[{"scene.camera": camera_iso}]),
                dict(label="Top", method="relayout", args=[{"scene.camera": camera_top}]),
                dict(label="Side X", method="relayout", args=[{"scene.camera": camera_side_x}]),
                dict(label="Side Y", method="relayout", args=[{"scene.camera": camera_side_y}]),
            ]
        )]
    )

    return fig, display_depth_m


# =========================
# Sample mapping
# =========================
def sample_mapping():
    return pd.DataFrame([
        {
            "file_name": "loc1_ns_top.csv",
            "location_id": "Location 1",
            "scan_axis": "NS",
            "scan_face": "top",
            "depth_mm": 250,
            "line_offset_m": "",
            "x_length_m": "",
            "y_length_m": "",
            "notes": "NS scan from top face; detects E-W bars"
        },
        {
            "file_name": "loc1_ew_bottom.csv",
            "location_id": "Location 1",
            "scan_axis": "EW",
            "scan_face": "bottom",
            "depth_mm": 250,
            "line_offset_m": "",
            "x_length_m": "",
            "y_length_m": "",
            "notes": "EW scan from bottom face; detects N-S bars"
        },
        {
            "file_name": "loc1_ns_top_line2.csv",
            "location_id": "Location 1",
            "scan_axis": "NS",
            "scan_face": "top",
            "depth_mm": 250,
            "line_offset_m": "",
            "x_length_m": "",
            "y_length_m": "",
            "notes": "Second NS scan at same location"
        },
    ])


# =========================
# UI
# =========================
st.title("GPR Reinforcement Layout Builder")
st.caption("Multi-location workflow with manual editing, top/bottom scan face support, and multiple scans in the same direction.")

with st.expander("How the app interprets your data", expanded=False):
    st.markdown("""
- `Calculated Depth [mm]` is treated as **cover measured from the scan face**
- `scan_face = top` means the input cover is already measured from the top face
- `scan_face = bottom` means the app converts it to **top cover** using  
  `top cover = element depth - bottom cover`
- `NS` scan detects **E-W bars**
- `EW` scan detects **N-S bars**
- You can upload **multiple NS scans** and **multiple EW scans** for the same location
- `line_offset_m` is kept in the table so you can distinguish multiple lines
- Bar spacing is recalculated **within each source scan**
""")

left, right = st.columns([1, 1])

with left:
    uploaded_files = st.file_uploader(
        "Upload GPR export files",
        type=["csv", "txt"],
        accept_multiple_files=True
    )

with right:
    mapping_file = st.file_uploader(
        "Upload mapping CSV",
        type=["csv"],
        accept_multiple_files=False
    )

st.download_button(
    "Download mapping template CSV",
    data=sample_mapping().to_csv(index=False).encode("utf-8"),
    file_name="gpr_mapping_template.csv",
    mime="text/csv"
)

with st.sidebar:
    st.header("Display settings")
    band_top_cover = st.number_input("Display magnification band top cover (mm)", 0.0, 2000.0, 40.0, 1.0)
    band_bottom_cover = st.number_input("Display magnification band bottom cover (mm)", 0.0, 2000.0, 170.0, 1.0)
    band_factor = st.number_input("Display magnification factor", 1.0, 20.0, 4.5, 0.1)
    block_opacity = st.slider("Concrete block opacity", 0.0, 1.0, 0.16, 0.01)
    bar_radius_m = st.number_input("Visual bar radius (m)", 0.001, 0.100, 0.012, 0.001)
    color_ew = st.color_picker("E-W bar color", "#6B5B95")
    color_ns = st.color_picker("N-S bar color", "#E5C96B")

if not uploaded_files:
    st.info("Upload your GPR export files to begin.")
    st.stop()

file_map = {f.name: f for f in uploaded_files}

if mapping_file is None:
    st.warning("Upload a mapping CSV so the app knows which file belongs to which location and scan axis.")
    st.stop()

mapping = pd.read_csv(mapping_file)

required_cols = {"file_name", "location_id", "scan_axis", "scan_face", "depth_mm"}
missing = required_cols - set(mapping.columns)
if missing:
    st.error(f"Mapping CSV is missing required columns: {sorted(missing)}")
    st.stop()

mapping["scan_axis"] = mapping["scan_axis"].astype(str).str.upper().str.strip()
mapping["scan_face"] = mapping["scan_face"].astype(str).str.lower().str.strip()

bad_faces = mapping.loc[~mapping["scan_face"].isin(["top", "bottom"]), "scan_face"].unique().tolist()
if bad_faces:
    st.error(f"scan_face must be 'top' or 'bottom'. Invalid values: {bad_faces}")
    st.stop()

parsed_rows = []
errors = []

for _, mrow in mapping.iterrows():
    fname = str(mrow["file_name"]).strip()

    if fname not in file_map:
        errors.append(f"File in mapping not uploaded: {fname}")
        continue

    try:
        bars_df, scan_distance_m = parse_gpr_export_from_bytes(file_map[fname].getvalue(), fname)
        bars_df["file_name"] = fname
        bars_df["location_id"] = mrow["location_id"]
        bars_df["scan_axis"] = mrow["scan_axis"]
        bars_df["scan_face"] = mrow["scan_face"]
        bars_df["depth_mm"] = float(mrow["depth_mm"])
        bars_df["scan_distance_m"] = scan_distance_m
        bars_df["line_offset_m"] = pd.to_numeric(mrow.get("line_offset_m", np.nan), errors="coerce")
        bars_df["notes"] = mrow.get("notes", "")
        parsed_rows.append(bars_df)
    except Exception as e:
        errors.append(f"{fname}: {e}")

if errors:
    st.error("Some files could not be processed:")
    for err in errors:
        st.write("-", err)

if not parsed_rows:
    st.stop()

all_bars = pd.concat(parsed_rows, ignore_index=True)

location_ids = sorted(all_bars["location_id"].dropna().unique().tolist())
selected_location = st.selectbox("Location", location_ids)

loc_df = all_bars[all_bars["location_id"] == selected_location].copy()
loc_map = mapping[mapping["location_id"] == selected_location].copy()

ns_scan = loc_df[loc_df["scan_axis"] == "NS"].copy()
ew_scan = loc_df[loc_df["scan_axis"] == "EW"].copy()

if ns_scan.empty and ew_scan.empty:
    st.warning("No scans found for this location.")
    st.stop()

x_override_series = pd.to_numeric(loc_map["x_length_m"], errors="coerce").dropna() if "x_length_m" in loc_map.columns else pd.Series(dtype=float)
y_override_series = pd.to_numeric(loc_map["y_length_m"], errors="coerce").dropna() if "y_length_m" in loc_map.columns else pd.Series(dtype=float)

x_len_m = float(x_override_series.iloc[0]) if not x_override_series.empty else (float(ew_scan["scan_distance_m"].max()) if not ew_scan.empty else 1.0)
y_len_m = float(y_override_series.iloc[0]) if not y_override_series.empty else (float(ns_scan["scan_distance_m"].max()) if not ns_scan.empty else 1.0)

depth_vals = pd.to_numeric(loc_map["depth_mm"], errors="coerce").dropna()
depth_mm = float(depth_vals.iloc[0]) if not depth_vals.empty else 250.0

bars = loc_df.copy()

# Convert scan-face cover to top cover
bars["top_cover_mm"] = np.where(
    bars["scan_face"] == "top",
    bars["cover_mm"],
    depth_mm - bars["cover_mm"]
)

# NS scan -> E-W bars
ew_bars = bars[bars["scan_axis"] == "NS"].sort_values(["file_name", "position_m"]).reset_index(drop=True).copy()
ew_bars["bar_id"] = [f"E-W{i+1}" for i in range(len(ew_bars))]
ew_bars["bar_direction"] = "E-W"
ew_bars["source_scan"] = ew_bars["file_name"]

# EW scan -> N-S bars
ns_bars = bars[bars["scan_axis"] == "EW"].sort_values(["file_name", "position_m"]).reset_index(drop=True).copy()
ns_bars["bar_id"] = [f"N-S{i+1}" for i in range(len(ns_bars))]
ns_bars["bar_direction"] = "N-S"
ns_bars["source_scan"] = ns_bars["file_name"]

bars = pd.concat([ew_bars, ns_bars], ignore_index=True)
bars["keep"] = True
bars["position_override_m"] = bars["position_m"]
bars["cover_override_mm"] = bars["cover_mm"]
bars["comment"] = ""
bars["status"] = "kept"

st.subheader("Manual bar editing")
st.caption("Untick bars to delete them. Edit position and cover. Bottom-face cover will automatically be converted to top cover.")

edited = st.data_editor(
    bars[[
        "keep", "bar_id", "bar_direction", "source_scan", "scan_face",
        "position_m", "position_override_m",
        "cover_mm", "cover_override_mm",
        "top_cover_mm", "line_offset_m", "comment"
    ]],
    use_container_width=True,
    hide_index=True,
    num_rows="fixed",
    column_config={
        "keep": st.column_config.CheckboxColumn("Keep"),
        "bar_id": st.column_config.TextColumn("Bar ID", disabled=True),
        "bar_direction": st.column_config.TextColumn("Direction", disabled=True),
        "source_scan": st.column_config.TextColumn("Source scan", disabled=True),
        "scan_face": st.column_config.TextColumn("Scan face", disabled=True),
        "position_m": st.column_config.NumberColumn("Original position (m)", disabled=True, format="%.3f"),
        "position_override_m": st.column_config.NumberColumn("Edited position (m)", format="%.3f"),
        "cover_mm": st.column_config.NumberColumn("Original cover from scan face (mm)", disabled=True, format="%.1f"),
        "cover_override_mm": st.column_config.NumberColumn("Edited cover from scan face (mm)", format="%.1f"),
        "top_cover_mm": st.column_config.NumberColumn("Top cover used (mm)", disabled=True, format="%.1f"),
        "line_offset_m": st.column_config.NumberColumn("Line offset (m)", disabled=True, format="%.3f"),
        "comment": st.column_config.TextColumn("Comment"),
    },
    key=f"editor_{selected_location}"
)

edited = edited.copy()
edited["status"] = np.where(edited["keep"], "kept", "deleted")
edited["position_m"] = edited["position_override_m"]
edited["cover_mm"] = edited["cover_override_mm"]

edited["top_cover_mm"] = np.where(
    edited["scan_face"] == "top",
    edited["cover_mm"],
    depth_mm - edited["cover_mm"]
)

kept = edited[edited["keep"]].copy()

def recalc_spacing(df):
    if df.empty:
        df["spacing_mm"] = np.nan
        return df

    parts = []
    for _, g in df.groupby("source_scan", sort=False):
        g = g.sort_values("position_m").reset_index(drop=True).copy()
        g["spacing_mm"] = g["position_m"].diff() * 1000.0
        parts.append(g)

    return pd.concat(parts, ignore_index=True)

ew_kept = recalc_spacing(kept[kept["bar_direction"] == "E-W"].copy())
ns_kept = recalc_spacing(kept[kept["bar_direction"] == "N-S"].copy())

plotted = pd.concat([ew_kept, ns_kept], ignore_index=True)

min_cover = float(plotted["top_cover_mm"].min()) if not plotted.empty else math.nan
min_cover_rows = plotted.loc[plotted["top_cover_mm"] == min_cover, "bar_id"].tolist() if not plotted.empty else []

summary_cols = st.columns(6)
summary_cols[0].metric("Location", selected_location)
summary_cols[1].metric("E-W bars kept", len(ew_kept))
summary_cols[2].metric("N-S bars kept", len(ns_kept))
summary_cols[3].metric("Min top cover (mm)", f"{min_cover:.0f}" if not math.isnan(min_cover) else "-")
summary_cols[4].metric("Min cover bar(s)", ", ".join(min_cover_rows) if min_cover_rows else "-")
summary_cols[5].metric("Scans at this location", len(loc_map))

fig, display_depth_m = build_location_figure(
    selected_location,
    ew_kept,
    ns_kept,
    x_len_m,
    y_len_m,
    depth_mm,
    band_top_cover,
    band_bottom_cover,
    band_factor,
    block_opacity,
    bar_radius_m,
    color_ew,
    color_ns
)

plot_col, info_col = st.columns([2.1, 1.2])

with plot_col:
    st.plotly_chart(fig, use_container_width=True)

with info_col:
    st.subheader("Location info")
    st.write(f"**X length:** {x_len_m:.2f} m")
    st.write(f"**Y length:** {y_len_m:.2f} m")
    st.write(f"**Element depth:** {depth_mm:.0f} mm")
    st.write(f"**Display depth:** {display_depth_m:.3f} m")
    st.write(f"**Minimum top cover:** {min_cover:.1f} mm" if not math.isnan(min_cover) else "**Minimum top cover:** -")
    st.write(f"**Min cover bar(s):** {', '.join(min_cover_rows) if min_cover_rows else '-'}")
    st.write(f"**Deleted bars:** {(~edited['keep']).sum()}")

st.subheader("Final plotted bar table")
display_table = plotted[[
    "bar_id", "bar_direction", "position_m", "cover_mm", "scan_face",
    "top_cover_mm", "spacing_mm", "source_scan", "line_offset_m", "comment"
]].copy()

display_table = display_table.sort_values(["bar_direction", "source_scan", "position_m"]).reset_index(drop=True)
st.dataframe(display_table, use_container_width=True, hide_index=True)

st.subheader("Full edit log")
log_table = edited[[
    "keep", "bar_id", "bar_direction", "source_scan", "scan_face",
    "position_override_m", "cover_override_mm", "top_cover_mm",
    "line_offset_m", "status", "comment"
]].copy()

st.dataframe(log_table, use_container_width=True, hide_index=True)

st.download_button(
    "Download final plotted bar table CSV",
    data=display_table.to_csv(index=False).encode("utf-8"),
    file_name=f"{selected_location}_bar_table_final.csv",
    mime="text/csv"
)

st.download_button(
    "Download edit log CSV",
    data=log_table.to_csv(index=False).encode("utf-8"),
    file_name=f"{selected_location}_edit_log.csv",
    mime="text/csv"
)

html_str = fig.to_html(include_plotlyjs=True, full_html=True)
st.download_button(
    "Download current 3D HTML",
    data=html_str.encode("utf-8"),
    file_name=f"{selected_location}_3d_layout.html",
    mime="text/html"
)
"""

mapping = """file_name,location_id,scan_axis,scan_face,depth_mm,line_offset_m,x_length_m,y_length_m,notes
loc1_ns_top.csv,Location 1,NS,top,250,,,,NS scan from top face; detects E-W bars
loc1_ew_bottom.csv,Location 1,EW,bottom,250,,,,EW scan from bottom face; detects N-S bars
loc1_ns_top_line2.csv,Location 1,NS,top,250,,,,Second NS scan at same location
"""

requirements = "streamlit\npandas\nnumpy\nplotly\n"
readme = "# GPR Reinforcement Layout Builder\n\nRun with:\nstreamlit run gpr_multi_location_app_clean.py\n"

(base / "gpr_multi_location_app_clean.py").write_text(code, encoding="utf-8")
(base / "gpr_mapping_template_clean.csv").write_text(mapping, encoding="utf-8")
(base / "requirements_clean.txt").write_text(requirements, encoding="utf-8")
(base / "README_gpr_multi_location_app_clean.md").write_text(readme, encoding="utf-8")

print("Created clean files")