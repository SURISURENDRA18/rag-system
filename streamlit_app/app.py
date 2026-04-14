import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="RAG Assistant", layout="centered")

st.title("RAG Chat Assistant")

#Upload Section
st.subheader("Upload Document")

uploaded_file = st.file_uploader(
    "Upload PDF or TXT",
    type=["pdf", "txt"]
)

if uploaded_file:
    if st.button("Process Document"):
        with st.spinner("Processing document..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}
                res = requests.post(f"{API_URL}/upload", files=files)

                if res.status_code == 200:
                    st.success("Document processed successfully")
                else:
                    st.error("Upload failed")

            except Exception as e:
                st.error(f"Error: {e}")

st.divider()

#Chat 
st.subheader("Chat")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


query = st.chat_input("Ask something about your document...")

if query:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.markdown(query)

    
    with st.chat_message("assistant"):
        response_box = st.empty()
        full_response = ""

        try:
            with requests.get(
                f"{API_URL}/stream",
                params={"q": query},
                stream=True
            ) as r:
                for chunk in r.iter_content(chunk_size=20):
                    if chunk:
                        text = chunk.decode("utf-8")
                        full_response += text
                        response_box.markdown(full_response)

        except Exception as e:
            full_response = f"Error: {e}"
            response_box.markdown(full_response)

    #Saveresponse
    st.session_state.messages.append(
        {"role": "assistant", "content": full_response}
    )