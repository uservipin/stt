import os
import time
import queue
from typing import Dict
import streamlit as st
from dotenv import load_dotenv
import azure.cognitiveservices.speech as speechsdk

import re

import pandas as pd
from openai import OpenAI

# --------------- Page ---------------
st.set_page_config(page_title="Azure STT — Start/Stop", page_icon="🎤", layout="centered")
st.subheader("🎤  Azure Speech-to-Text (Start/Stop)")

load_dotenv()
SPEECH_KEY = os.getenv("SPEECH_KEY")
ENDPOINT   = os.getenv("ENDPOINT")

import pandas as pd
from openai import OpenAI


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set.")

# Models
client = OpenAI(api_key=OPENAI_API_KEY)
# client = ChatOpenAI(model="gpt-4o", temperature=0, openai_api_key=OPENAI_API_KEY)
# embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

# client: LangChain chat model (reads OPENAI_API_KEY from env if set)
# client = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# --------------- Session State ---------------
if "recognizer" not in st.session_state:
    st.session_state.recognizer = None
if "is_listening" not in st.session_state:
    st.session_state.is_listening = False
if "partial_text" not in st.session_state:
    st.session_state.partial_text = ""
if "final_text" not in st.session_state:
    st.session_state.final_text = ""
if "status" not in st.session_state:
    st.session_state.status = "Idle"
if "error_msg" not in st.session_state:
    st.session_state.error_msg = ""
if "event_q" not in st.session_state:
    st.session_state.event_q = queue.Queue()   # thread-safe bridge

# --------------- Drain queue on main thread ---------------
def drain_events():
    try:
        while True:
            evt: Dict = st.session_state.event_q.get_nowait()
            etype = evt.get("type")
            if etype == "partial":
                st.session_state.partial_text = evt.get("text", "")
            elif etype == "final":
                chunk = evt.get("text", "")
                if chunk:
                    st.session_state.final_text = (st.session_state.final_text + " " + chunk).strip()
                st.session_state.partial_text = ""  # clear partial once finalized
            elif etype == "status":
                st.session_state.status = evt.get("text", "")
            elif etype == "error":
                st.session_state.error_msg = evt.get("text", "")
    except queue.Empty:
        pass

# --------------- Controls ---------------
def recognize_from_microphone():
    """Start continuous recognition and route events into a local queue reference (no Streamlit calls)."""
    st.session_state.error_msg = ""
    st.session_state.partial_text = ""
    st.session_state.final_text = ""

    if not SPEECH_KEY or not ENDPOINT:
        st.session_state.error_msg = "Please set SPEECH_KEY and ENDPOINT in your .env file."
        return

    try:
        speech_config = speechsdk.SpeechConfig(subscription=SPEECH_KEY, endpoint=ENDPOINT)
        speech_config.speech_recognition_language = "en-US"
        audio_config = speechsdk.audio.AudioConfig(use_default_microphone=True)
        rec = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_config)

        # IMPORTANT: capture a plain reference to the queue so callbacks never touch st.session_state
        event_q = st.session_state.event_q

        # Define callbacks LOCALLY so they close over event_q (no Streamlit access in background thread)
        def _on_recognizing(evt: speechsdk.SpeechRecognitionEventArgs):
            if evt and evt.result and evt.result.reason == speechsdk.ResultReason.RecognizingSpeech:
                txt = (evt.result.text or "").strip()
                if txt:
                    event_q.put({"type": "partial", "text": txt})

        def _on_recognized(evt: speechsdk.SpeechRecognitionEventArgs):
            if not evt or not evt.result:
                return
            if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
                txt = (evt.result.text or "").strip()
                if txt:
                    event_q.put({"type": "final", "text": txt})
            # ignore NoMatch silently

        def _on_canceled(evt: speechsdk.SpeechRecognitionCanceledEventArgs):
            reason  = getattr(evt, "reason", "Unknown")
            details = getattr(evt, "error_details", "")
            event_q.put({"type": "status", "text": f"Canceled: {reason}{' | ' + details if details else ''}"})

        def _on_session_started(_evt):
            event_q.put({"type": "status", "text": "Session started"})

        def _on_session_stopped(_evt):
            event_q.put({"type": "status", "text": "Session stopped"})

        # Hook events
        rec.recognizing.connect(_on_recognizing)
        rec.recognized.connect(_on_recognized)
        rec.canceled.connect(_on_canceled)
        rec.session_started.connect(_on_session_started)
        rec.session_stopped.connect(_on_session_stopped)

        # Start
        rec.start_continuous_recognition()
        st.session_state.recognizer = rec
        st.session_state.is_listening = True
        st.session_state.status = "Listening… Speak into your microphone."
    except Exception as e:
        st.session_state.error_msg = f"Error starting recognition: {e}"
        st.session_state.recognizer = None
        st.session_state.is_listening = False

def stop_recognition():
    """Stop safely, then drain any final events so the transcript shows up."""
    try:
        rec = st.session_state.recognizer
        if rec is not None:
            rec.stop_continuous_recognition_async().get()
            st.session_state.recognizer = None

        # Drain any final events that arrive during shutdown (~0.8s total)
        deadline = time.time() + 0.8
        while time.time() < deadline:
            drain_events()
            time.sleep(0.05)

        st.session_state.is_listening = False
        st.session_state.status = "Stopped. Final transcript below."
    except Exception as e:
        st.session_state.error_msg = f"Error stopping recognition: {e}"

def clear_state():
    try:
        rec = st.session_state.recognizer
        if rec is not None:
            rec.stop_continuous_recognition_async().get()
    except Exception:
        pass
    st.session_state.recognizer = None
    st.session_state.is_listening = False
    st.session_state.partial_text = ""
    st.session_state.final_text = ""
    st.session_state.status = "Idle"
    st.session_state.error_msg = ""
    while not st.session_state.event_q.empty():
        try:
            st.session_state.event_q.get_nowait()
        except queue.Empty:
            break

# --------------- UI ---------------
# with st.container():
    # st.subheader("🧹 Clear")
    # st.caption("Reset the app state (transcripts, status, and any active session).")
    # st.button("Clear State", on_click=clear_state)


st.title("CSV → DataFrame (simple)")

uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

def get_df():
    if uploaded is None:
        return None
    df = pd.read_csv(uploaded)
    st.write(df.head(5))
    st.session_state["df"] = df
    return df

df = get_df()


def _strip_code_fences(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text.strip()

def filter_cond(df, client, user_query):
    # Create a specialized prompt for code generation
    prompt = f"""
    You are given a pandas DataFrame named df with columns: {list(df.columns)}.
    and {df.head(2)} head of data, apply filter condition according to given data eg, small letter, capital, or title

    Write Python code to filter this DataFrame based on the following condition:
    '{user_query}'.

    Only return valid Python code that outputs the filtered DataFrame and put it into filtered_df variable
    """

    # Ask OpenAI to generate code
    response = client.chat.completions.create(
        model="gpt-4.1",   # or "gpt-4o-mini" for faster/cheaper
        messages=[
            {"role": "system", "content": "You are a Python assistant that converts text into pandas dataframe filters. do not give any additional test string "},
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    # Extract generated code
    generated_code = response.choices[0].message.content
    print("Generated Code:\n", generated_code)

    return generated_code

def filter_df(df,filter_cond):
    lhs, _, rhs = filter_cond.partition("=")   # splits only at the first '='
    # lhs = lhs.strip()
    rhs = rhs.strip()

    # minimal, restricted environment
    safe_globals = {"__builtins__": {}, "pd": pd}
    safe_locals = {"df": df}
    return eval(rhs, safe_globals, safe_locals)


# Optional: small hint showing it's stored
# if df is not None:
#     st.caption("✅ DataFrame stored in st.session_state['df']")


if df is not None:

    st.divider()
    c1, c2= st.columns([1,1])
    with c1:
        st.button("🎤 Start", type="primary", disabled=st.session_state.is_listening, on_click=recognize_from_microphone)
    with c2:
        st.button("⏹ Stop", disabled=not st.session_state.is_listening, on_click=stop_recognition)

    # Process any events that arrived since last run (before rendering)
    drain_events()

    st.caption(st.session_state.status)

    # Final transcript (prefer final; fall back to last partial)
    if not st.session_state.is_listening:
        final_or_partial = st.session_state.final_text or st.session_state.partial_text
        if final_or_partial:
            st.markdown("##### 📝 Transcription")
            st.write(final_or_partial)

    # # Debug / State panel
    # with st.expander("🔎 State (debug)"):
    #     st.json({
    #         "is_listening": st.session_state.is_listening,
    #         "status": st.session_state.status,
    #         "partial_text": st.session_state.partial_text,
    #         "final_text_len": len(st.session_state.final_text),
    #         "error_msg": st.session_state.error_msg,
    #         "queue_size": st.session_state.event_q.qsize(),
    #         "recognizer_active": st.session_state.recognizer is not None,
    #     })
    
        if final_or_partial:
            st.divider()
            st.subheader("Filtered DataFrame")
            filtered_cond = filter_cond(df, client, final_or_partial)
            st.write(filtered_cond)

            if filtered_cond:
                result = filter_df(df, filtered_cond)
                st.write(result)



