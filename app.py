
import streamlit as st
import wave
import pyaudio
from transformers import pipeline
import pandas as pd 
from datetime import datetime
import time

import os
import io
import mimetypes
import time
from typing import Union, Optional
from azure.storage.blob import BlobServiceClient, ContentSettings
from azure.identity import ClientSecretCredential
from dotenv import load_dotenv


VOICE_FILE = "recorded_audio.wav"
TEXT_FILE_NAME = 'transcribed_text'
VOICE_RECORDING_FOLDER = 'data/AudioRecording'
VOICETOTEXTFILE = 'data/AudioToText'
# Get voice data


load_dotenv()  # loads .env in working dir
client_id = os.getenv("CLIENT_ID")
client_secret = os.getenv("CLIENT_SECRET")
tenant_id = os.getenv("TENANT_ID") 
storage_account = os.getenv("STORAGE_ACCOUNT")
container_name= os.getenv("CONTAINER_NAME")
azure_storage_accout = os.getenv("AZURE_blob")



# Convert voice into text
# Extract key points from text for analysis
# Load csv data using padas dataframe
# Apply filter on df using gen ai 
# Display data 

def save_audio_as_wave(audio_file, filename):
    """
    Save the recorded audio input (UploadedFile) into a .wav file.
    """
    # Read file content
    audio_bytes = audio_file.getvalue()

    # Write bytes directly as .wav
    with open(filename, "wb") as f:
        f.write(audio_bytes)

def record_audio(voice_file_folder, voice_file_name):
    st.write("🎤 Press and hold to record your voice")

    # Record audio (hold button to record, release to stop)
    audio_value = st.audio_input("Record a voice message")

    if audio_value:
        st.audio(audio_value)
        save_audio_as_wave(audio_value,voice_file_folder+'/'+voice_file_name)
        st.write("Audio Saved as recorded_audio")

def speechToText(text_file,voice_file):

    pipe = pipeline("automatic-speech-recognition", model="openai/whisper-small")
    print("Voice Path: ------------------",voice_file)
    result = pipe(voice_file)

    # print(result["text"])
    with open (text_file , "w") as f:
        f.write(result["text"])
    
    return result['text']


# Azure Files

def login_auth(tenant_id,client_id,client_secret):
    # Build credential
    credential = ClientSecretCredential(
    tenant_id=tenant_id,
    client_id= client_id,
    client_secret=client_secret
    )

    # Optional quick validation of AAD token (helps debug auth issues)
    try:
        token = credential.get_token("https://storage.azure.com/.default")
        print("Got AAD token; expires on", token.expires_on)
        return credential
    except Exception as e:
        print("Failed to acquire AAD token:", e)
        raise 
        return False



def upload_to_azure_blob(
    data: Union[str, bytes, bytearray, io.IOBase],
    container_name: str,
    blob_name: str,
    *,
    # Option 1 (connection string)
    connection_string: Optional[str] = None,
    # Option 2 (Azure AD Client Secret)
    account_url: Optional[str] = None,  # e.g. "https://<account>.blob.core.windows.net"
    tenant_id: Optional[str] = None,
    client_id: Optional[str] = None,
    client_secret: Optional[str] = None,
    # Optional generic credential object (if you have a pre-built credential)
    credential: Optional[object] = None,
    overwrite: bool = False,
    content_type: Optional[str] = None,
    max_retries: int = 3,
    retry_delay_seconds: float = 1.0
) -> str:
    """
    Upload 'data' to Azure Blob Storage using either a connection string OR
    Azure AD ClientSecretCredential (tenant_id, client_id, client_secret) OR
    an existing credential + account_url.

    Authentication precedence:
      1) If client_secret is provided, ClientSecretCredential will be used (account_url must be provided).
      2) Else if connection_string provided, use it.
      3) Else if account_url and credential provided, use them.
      4) Otherwise ValueError.

    Returns:
      - Blob URL (str) on success.

    Raises:
      - ValueError for missing authentication info or invalid data
      - Exception for upload failures after retries
    """

    # Build the BlobServiceClient based on provided auth info
    service_client = None

    if client_secret:
        # Use ClientSecretCredential
        if not (tenant_id and client_id and account_url):
            raise ValueError("tenant_id, client_id and account_url are required when using client_secret authentication.")
        aad_cred = ClientSecretCredential(tenant_id=tenant_id, client_id=client_id, client_secret=client_secret)
        service_client = BlobServiceClient(account_url=account_url, credential=aad_cred)
    elif connection_string:
        service_client = BlobServiceClient.from_connection_string(connection_string)
    elif account_url and credential:
        service_client = BlobServiceClient(account_url=account_url, credential=credential)
    else:
        raise ValueError("Provide either client_secret (with tenant_id/client_id/account_url), or connection_string, or account_url with credential.")

    # Ensure container exists (idempotent)
    container_client = service_client.get_container_client(container_name)
    try:
        container_client.create_container()
    except Exception:
        # if it already exists or creation fails for other benign reasons, ignore
        pass

    # Resolve the input data into a readable stream and decide content type if not provided
    stream = None
    should_close_stream = False
    resolved_content_type = content_type

    # If data is a string and path exists -> upload file content
    if isinstance(data, str) and os.path.exists(data):
        file_path = data
        stream = open(file_path, "rb")
        should_close_stream = True
        if not resolved_content_type:
            resolved_content_type, _ = mimetypes.guess_type(file_path)
    elif isinstance(data, (bytes, bytearray)):
        stream = io.BytesIO(bytes(data))
        should_close_stream = True
    elif hasattr(data, "read"):
        # file-like object
        stream = data
    elif isinstance(data, str):
        # plain string but not a path -> treat as text
        stream = io.BytesIO(data.encode("utf-8"))
        should_close_stream = True
        if not resolved_content_type:
            resolved_content_type = "text/plain; charset=utf-8"
    else:
        raise ValueError("Unsupported data type for upload_to_azure_blob")

    if not resolved_content_type:
        resolved_content_type = "application/octet-stream"

    blob_client = container_client.get_blob_client(blob_name)
    content_settings = ContentSettings(content_type=resolved_content_type)

    last_exc = None
    for attempt in range(1, max_retries + 1):
        try:
            try:
                stream.seek(0)
            except Exception:
                pass

            blob_client.upload_blob(
                stream,
                overwrite=overwrite,
                content_settings=content_settings
            )

            return blob_client.url

        except Exception as e:
            last_exc = e
            if attempt == max_retries:
                if should_close_stream:
                    try:
                        stream.close()
                    except Exception:
                        pass
                raise Exception(f"Failed to upload blob after {max_retries} attempts. Last error: {e}") from e
            time.sleep(retry_delay_seconds * attempt)

    if should_close_stream:
        try:
            stream.close()
        except Exception:
            pass
    raise last_exc or RuntimeError("Unknown failure in upload_to_azure_blob")


def load_data():
    df = pd.read_csv("deposit_data_50k.csv")

    return df

# Create filter condition 

# Create Visualization

# --- Streamlit app ---
def main():
    st.title("🎙️ Streamlit Audio Recorder Demo")

    text_file_folder = VOICETOTEXTFILE
    voice_file_folder = VOICE_RECORDING_FOLDER

    now = datetime.now()
    ts = now.strftime("%Y%m%d_%H%M%S")

    voice_file_name = f'voice_{ts}.wav'
    text_file_name = f'voice_{ts}.txt'
    audio_data = record_audio(voice_file_folder,voice_file_name)
    # time.sleep(5)

    text_file = text_file_folder +'/'+text_file_name
    voice_file = voice_file_folder +'/'+ voice_file_name
    print("Voice File: ", voice_file)
    text = speechToText(text_file,voice_file)

    # Store text file in Azure Blob
    upload_to_azure_blob(
    data=text_file,
    container_name="voiceanalytics",
    blob_name=f"VoiceToTextRecords/{text_file_name}",
    account_url=azure_storage_accout,
    tenant_id= tenant_id,
    client_id= client_id,
    client_secret= client_secret,
    overwrite=True
    )

    # Store Voice data on Azure
    upload_to_azure_blob(
    data= voice_file,
    container_name="voiceanalytics",
    blob_name= f"VoiceRecords/{voice_file_name}",
    account_url=azure_storage_accout,
    tenant_id= tenant_id,
    client_id= client_id,
    client_secret= client_secret,
    overwrite=True
    )


    st.write(text)

if __name__ == "__main__":
    main()