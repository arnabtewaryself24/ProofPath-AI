
import streamlit as st
import plotly.graph_objects as go


def render_capability_visuals(assessment):

    items = assessment.get("assessments", [])

    if not items:
        st.info("No capability data is available.")
        return

    names = [
        item.get("capability", "Unknown")
        for item in items
    ]

    signal_counts = [
        item.get("total_signals_found", 0)
        for item in items
    ]

    stronger_counts = [
        item.get("stronger_signals_found", 0)
        for item in items
    ]

    # ----------------------------------------------------
    # SECTION HEADING
    # ----------------------------------------------------

    st.markdown(
        '<div class="ri-section">'
        'Capability Intelligence Overview'
        '</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "Visual representation of implementation evidence "
        "identified in the inspected repository. These values "
        "measure detected evidence, not professional proficiency."
    )

    # ----------------------------------------------------
    # SUMMARY METRICS
    # ----------------------------------------------------

    total_signals = sum(signal_counts)

    capabilities_with_evidence = sum(
        1 for count in signal_counts if count > 0
    )

    total_stronger_signals = sum(stronger_counts)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Implementation Signals",
        total_signals,
    )

    col2.metric(
        "Capabilities With Evidence",
        f"{capabilities_with_evidence}/{len(items)}",
    )

    col3.metric(
        "Stronger Evidence Signals",
        total_stronger_signals,
    )

    st.markdown("---")

    # ----------------------------------------------------
    # RADAR CHART
    # ----------------------------------------------------

    chart_names = names + [names[0]]
    chart_values = signal_counts + [signal_counts[0]]

    maximum = max(max(signal_counts, default=0), 1)

    figure = go.Figure()

    figure.add_trace(
        go.Scatterpolar(
            r=chart_values,
            theta=chart_names,
            fill="toself",
            name="Detected evidence",
            line=dict(
                color="#60A5FA",
                width=3,
            ),
            fillcolor="rgba(96, 165, 250, 0.20)",
            marker=dict(
                size=8,
                color="#93C5FD",
            ),
            hovertemplate=(
                "<b>%{theta}</b><br>"
                "Detected signals: %{r}"
                "<extra></extra>"
            ),
        )
    )

    figure.update_layout(
        template="plotly_dark",
        title={
            "text": "Repository Evidence Distribution",
            "x": 0.5,
            "xanchor": "center",
            "font": {
                "size": 20,
                "color": "#F1F5F9",
            },
        },
        polar=dict(
            bgcolor="#111C30",
            radialaxis=dict(
                visible=True,
                range=[0, maximum + 1],
                tickfont=dict(color="#94A3B8"),
                gridcolor="#334155",
                tickmode="linear",
                dtick=1,
            ),
            angularaxis=dict(
                tickfont=dict(
                    size=11,
                    color="#E2E8F0",
                ),
                gridcolor="#334155",
            ),
        ),
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        font=dict(color="#F1F5F9"),
        height=470,
        margin=dict(
            l=60,
            r=60,
            t=75,
            b=45,
        ),
        showlegend=False,
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
    )

    # ----------------------------------------------------
    # CAPABILITY BREAKDOWN
    # ----------------------------------------------------

    st.markdown("### Capability Evidence Breakdown")

    for item in items:

        name = item.get("capability", "Unknown")

        signals = item.get("total_signals_found", 0)

        stronger = item.get("stronger_signals_found", 0)

        status = item.get("status", "Unknown")

        with st.container(border=True):

            col1, col2, col3 = st.columns([3, 1, 1])

            with col1:

                st.markdown(f"**{name}**")

                if status == "Evidence found":
                    st.success(status)

                elif status == "Partial evidence":
                    st.warning(status)

                else:
                    st.info(status)

            with col2:
                st.metric("Signals", signals)

            with col3:
                st.metric("Stronger", stronger)
