import os
import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="Agentic RAG with RBAC", layout="wide")
st.title("Agentic RAG Knowledge Console (Hierarchical RBAC)")

with st.sidebar:
    st.header("Session Identity & RBAC")
    user_id = st.text_input("User ID", value="ashvini.kumar")
    role = st.selectbox("Clearance Role", options=["junior", "executive", "director"], index=0)
    department = st.selectbox("Department", options=["general", "engineering", "finance", "executive"])

    st.divider()
    st.subheader("Secure PDF Ingestion")
    uploaded_pdf = st.file_uploader("Upload Knowledge PDF", type=["pdf"])
    doc_tier = st.selectbox("Required Clearance Tier", options=["junior", "executive", "director"])
    if st.button("Ingest PDF", use_container_width=True) and uploaded_pdf is not None:
        headers = {
            "X-User-Id": user_id,
            "X-User-Role": role,
            "X-User-Department": department,
        }
        files = {"file": (uploaded_pdf.name, uploaded_pdf.getvalue(), "application/pdf")}
        data = {"required_role": doc_tier, "department": department}
        resp = httpx.post(f"{API_BASE_URL}/api/v1/ingest", headers=headers, files=files, data=data, timeout=120.0)
        if resp.status_code == 200:
            st.success(f"Indexed {resp.json()['indexed_chunks']} chunks from {uploaded_pdf.name}")
        else:
            st.error(resp.text)

tab_query, tab_audit = st.tabs(["Ask Knowledge Engine", "Director Audit Trail"])

with tab_query:
    query = st.text_area("Ask an enterprise or technical question:", height=100)
    if st.button("Run Agentic RAG", type="primary") and query.strip():
        headers = {
            "X-User-Id": user_id,
            "X-User-Role": role,
            "X-User-Department": department,
        }
        with st.spinner("Expanding query, filtering ChromaDB by RBAC tier, and synthesizing..."):
            resp = httpx.post(
                f"{API_BASE_URL}/api/v1/query",
                headers=headers,
                json={"query": query},
                timeout=120.0,
            )
        if resp.status_code == 200:
            payload = resp.json()
            st.markdown("### Answer")
            st.write(payload["answer"])

            col1, col2, col3 = st.columns(3)
            col1.metric("Execution Mode", payload["mode"])
            col2.metric("Top Similarity", f"{payload['best_similarity']:.3f}")
            col3.metric("Latency", f"{payload['latency_ms']} ms")

            with st.expander("Agentic Query Expansion & Authorized Evidence"):
                st.write("**Expanded Sub-Queries:**", payload["expanded_queries"])
                st.json(payload["sources"])
        else:
            st.error(resp.text)

with tab_audit:
    if role != "director":
        st.info("Switch role to 'director' in the sidebar to inspect RBAC audit telemetry.")
    elif st.button("Refresh Audit Events"):
        headers = {"X-User-Id": user_id, "X-User-Role": role}
        resp = httpx.get(f"{API_BASE_URL}/api/v1/audit", headers=headers, timeout=30.0)
        if resp.status_code == 200:
            st.dataframe(resp.json()["events"], use_container_width=True)
        else:
            st.error(resp.text)
