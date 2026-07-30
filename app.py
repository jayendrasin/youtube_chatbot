import streamlit as st
import re
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --- Page Configuration ---
st.set_page_config(
    page_title="YouTube Video Q&A Assistant",
    page_icon="🎥",
    layout="wide"
)

# --- Helper Functions ---
def extract_video_id(url: str) -> str:
    """Extract 11-character YouTube video ID from various URL formats."""
    pattern = r"(?:v=|\/([0-9A-Za-z_-]{11}).*|list=|\/embed\/|\/v\/|https:\/\/youtu\.be\/)([^#\&\?]*)"
    match = re.search(pattern, url)
    if match:
        group2 = match.group(2)
        if group2 and len(group2) == 11:
            return group2
        return match.group(1)
    return url.strip()

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# --- Sidebar: Configuration & API Key ---
with st.sidebar:
    st.title("⚙️ Settings")
    api_key = st.text_input("enter the key-AQ.Ab8RN6JwRDFnuR3OIJqQgXI7zz3NOdMsmteRhSRWh1RPlOxHqQ", type="password")
    st.markdown("[Get a free Gemini API Key](https://aistudio.google.com/)")
    
    st.markdown("---")
    st.markdown("### About")
    st.write("This tool indexes YouTube transcripts using FAISS vector search and answers questions using Google Gemini.")

# --- Main App Interface ---
st.title("🎥 YouTube Video AI Assistant (RAG)")
st.caption("Paste a YouTube link, extract its knowledge, and ask anything about the video content.")

# Initialize session states
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "current_url" not in st.session_state:
    st.session_state.current_url = ""

# Input fields
video_url = st.text_input("Paste YouTube Video URL:", placeholder="https://www.youtube.com/watch?v=...")
process_btn = st.button("Process Video", type="primary")

# --- Transcript Processing Logic ---
if process_btn:
    if not api_key:
        st.error("Please enter your Gemini API Key in the sidebar first!")
    elif not video_url:
        st.warning("Please enter a YouTube video URL.")
    else:
        video_id = extract_video_id(video_url)
        
        with st.spinner("Fetching transcript and creating vector store..."):
            try:
                # 1. Fetch Transcript
                yt_api = YouTubeTranscriptApi()
                transcript_list = yt_api.fetch(video_id, languages=["en"]).to_raw_data()
                transcript = " ".join(chunk["text"] for chunk in transcript_list)

                # 2. Split Transcript into Chunks
                splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                chunks = splitter.create_documents([transcript])

                # 3. Create Vector Store with Gemini Embeddings
                # 3. Create Vector Store with Gemini Embeddings
                embeddings = GoogleGenerativeAIEmbeddings(
                    model="models/gemini-embedding-001",
                    google_api_key=api_key
                )
                vector_store = FAISS.from_documents(chunks, embeddings)

                # Save to Session State
                st.session_state.vector_store = vector_store
                st.session_state.chat_history = []  # Reset chat history for new video
                st.session_state.current_url = video_url

                st.success("Video processed successfully! Ask your questions below.")

            except TranscriptsDisabled:
                st.error("Captions/Transcripts are disabled for this video.")
            except NoTranscriptFound:
                st.error("No English transcript found for this video.")
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")

# --- Question & Answer Chat Interface ---
if st.session_state.vector_store is not None:
    st.markdown("---")
    st.subheader("💬 Ask Questions About the Video")

    # Display Chat Messages
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # User Input Field
    user_query = st.chat_input("What would you like to know about this video?")

    if user_query:
        # Append User Message
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # Generate Answer using LangChain RAG
        with st.chat_message("assistant"):
            with st.spinner("Searching transcript..."):
                try:
                    # Setup Retriever
                    retriever = st.session_state.vector_store.as_retriever(
                        search_type="similarity", 
                        search_kwargs={"k": 4}
                    )

                    # Setup Gemini LLM
                    llm = ChatGoogleGenerativeAI(
                        model="gemini-3.5-flash-lite", 
                        temperature=0.2, 
                        max_retries=3,
                        google_api_key=api_key
                    )

                    # Prompt Template
                    prompt = ChatPromptTemplate.from_template("""
                    You are a helpful AI assistant.
                    Answer the question ONLY using the provided transcript context from the video.
                    If the context does not contain enough information to answer, state clearly that you don't know based on the video context.

                    Context:
                    {context}

                    Question: {question}
                    """)

                    # Build LCEL Chain
                    retrieved_docs = retriever.invoke(user_query)
                    context_text = format_docs(retrieved_docs)
                    
                    chain = prompt | llm | StrOutputParser()
                    response = chain.invoke({"context": context_text, "question": user_query})

                    st.markdown(response)

                    # Append Assistant Response
                    st.session_state.chat_history.append({"role": "assistant", "content": response})

                except Exception as e:
                    st.error(f"Failed to generate answer: {str(e)}")