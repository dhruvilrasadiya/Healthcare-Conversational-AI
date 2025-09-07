import streamlit as st
import requests
import json     
import os

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []
if "api_base_url" not in st.session_state:
    st.session_state.api_base_url = "http://localhost:8000"


def upload_file(file, api_url):
    """Upload file to backend"""
    try:
        files = {"file": (file.name, file.getvalue(), file.type)}
        response = requests.post(f"{api_url}/upload", files=files)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Error uploading file: {str(e)}")
        if hasattr(e, 'response') and e.response is not None:
            try:
                error_detail = e.response.json()
                st.error(f"Error details: {json.dumps(error_detail, indent=2)}")
            except:
                st.error(f"Response text: {e.response.text}")
        return None


def query_docs(query, top_k=3, api_url=""):
    """Send query to backend"""
    try:
     
        formatted_chat_history = []
        for msg in st.session_state.chat_history:
            if isinstance(msg, list) and len(msg) == 2:
                formatted_chat_history.append(msg)
            elif isinstance(msg, dict) and "role" in msg and "content" in msg:
                formatted_chat_history.append([msg["role"], msg["content"]])
            elif isinstance(msg, str):
                # try to parse string format like "user: message" or "assistant: message"
                if ":" in msg:
                    role, content = msg.split(":", 1)
                    formatted_chat_history.append([role.strip(), content.strip()])
                else:
                    # default to user role if no prefix
                    formatted_chat_history.append(["user", msg])
        
        payload = {
            "query": query,
            "top_k": top_k,
            "chat_history": formatted_chat_history
        }
        
        headers = {"Content-Type": "application/json"}
        response = requests.post(
            f"{api_url}/query", 
            json=payload, 
            headers=headers
        )
        
        if response.status_code == 422:
            error_data = response.json()
            st.error(f"Validation error: {json.dumps(error_data, indent=2)}")
            return None
            
        response.raise_for_status()
        return response.json()
        
    except requests.exceptions.RequestException as e:
        st.error(f"Error querying documents: {str(e)}")
        if hasattr(e, 'response') and e.response is not None:
            try:
                error_detail = e.response.json()
                st.error(f"Error details: {json.dumps(error_detail, indent=2)}")
            except:
                st.error(f"Response text: {e.response.text}")
        return None

def check_api_health(api_url):
    """Check if backend API is available"""
    try:
        response = requests.get(f"{api_url}/health")
        return response.status_code == 200
    except:
        return False

# Streamlit app layout
st.set_page_config(
    page_title="Healthcare Conversational AI",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Healthcare Conversational AI")
st.markdown("Upload medical documents and ask questions about their content")

# sidebar 
with st.sidebar:
   
    st.header("📁 Document Management")
    
    # file upload
    uploaded_file = st.file_uploader(
        "Upload a healthcare document",
        type=["pdf", "txt", "docx", "doc", "md"],
        help="Supported formats: PDF, TXT, DOCX, DOC, MD"
    )
    
    if uploaded_file and uploaded_file.name not in st.session_state.uploaded_files:
        if st.button("Process Document"):
            with st.spinner("Processing document..."):
                result = upload_file(uploaded_file, st.session_state.api_base_url)
                if result and result.get("success"):
                    st.session_state.uploaded_files.append(uploaded_file.name)
                    st.success(f"✅ {uploaded_file.name} processed successfully!")
                else:
                    st.error("Failed to process document")
    
    # display uploaded files
    if st.session_state.uploaded_files:
        st.subheader("Processed Documents")
        for file_name in st.session_state.uploaded_files:
            st.write(f"📄 {file_name}")
    
    # settings
    st.header("⚙️ Settings")
    top_k = st.slider("Number of relevant passages to retrieve", 1, 10, 3)
    
    if st.button("🔄 Clear Chat History"):
        st.session_state.chat_history = []
        st.success("Chat history cleared!")
        st.rerun()

# main chat interface
st.header("💬 Chat with your documents")

# display chat history
for message in st.session_state.chat_history:
    if isinstance(message, list) and len(message) == 2:
        role, content = message
        with st.chat_message(role):
            st.write(content)
    else:
        # handle other formats for display
        with st.chat_message("user"):
            st.write(str(message))

# chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    user_message = ["user", prompt]
    st.session_state.chat_history.append(user_message)
    
    with st.chat_message("user"):
        st.write(prompt)
    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = query_docs(prompt, top_k, st.session_state.api_base_url)
            
            if response:
                # display answer
                answer = response.get("answer", "No answer provided")
                st.write(answer)
                
                # display sources if available
                sources = response.get("sources", [])
                if sources:
                    with st.expander("📚 Source Documents"):
                        for i, source in enumerate(sources):
                            st.markdown(f"**Source {i+1}** (Score: {source.get('score', 0):.3f})")
                            st.caption(f"File: {source.get('filename', 'Unknown')}")
                            excerpt = source.get('text_excerpt', 'No text available')
                            if len(excerpt) > 500:
                                excerpt = excerpt[:500] + "..."
                            st.info(excerpt)
                            st.divider()
                
                assistant_message = ["assistant", answer]
                st.session_state.chat_history.append(assistant_message)
            else:
                st.error("Failed to get response from the AI")
